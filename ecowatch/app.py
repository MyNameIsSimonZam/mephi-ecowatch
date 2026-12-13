"""HTTP API и локальный интерфейс EcoWatch."""

import base64
import io
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from .analysis import filename, normalize, summarize
from .demo import demo_document
from .inference import InferenceError, run_speciesnet

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="EcoWatch", version="1.0.0")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
run_lock = Lock()
MAX_BYTES = 10 * 1024 * 1024
MAX_IMAGES = 100
Image.MAX_IMAGE_PIXELS = 30_000_000


Probability = Annotated[float, Field(ge=0, le=1)]


class Taxon(BaseModel):
    label: str
    scientific: str
    species: bool
    raw: str


class DetectedObject(BaseModel):
    category: Literal["animal", "human", "vehicle"]
    score: Probability
    taxon: Taxon
    class_score: Probability
    bbox: tuple[Probability, Probability, Probability, Probability] | None


class Observation(BaseModel):
    """Тот же формат, который возвращают загрузка снимков и импорт JSON."""

    model_config = ConfigDict(strict=True)
    id: str
    file: str
    date: str | None
    camera: str
    preview: str | None
    objects: list[DetectedObject]
    failed: bool
    model: str


class SummaryRequest(BaseModel):
    # Клиент меняет только пороги. Структуру записей проверяем повторно,
    # потому что API можно вызвать и без интерфейса.
    rows: Annotated[list[Observation], Field(max_length=10000)]
    threshold: Probability = 0.5
    class_threshold: Probability = 0.5


@app.exception_handler(RequestValidationError)
def invalid_request(_, exc):
    # Не возвращаем исходные значения: там может быть большой снимок
    # или число вне диапазона JSON, например 1e999.
    errors = [
        {key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/demo")
def demo():
    return {"source": "demo", "rows": normalize(demo_document())}


@app.post("/api/import")
def import_results(file: UploadFile = File(...)):
    """Импортируем только JSON, никогда не читаем пути с диска из JSON."""
    raw = file.file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "JSON превышает 20 МБ.")
    try:
        document = json.loads(raw)
        rows = normalize(document)
        if len(rows) > 10000:
            raise ValueError("Импорт ограничен 10 000 кадрами.")
        synthetic = isinstance(document.get("info"), dict) and document["info"].get(
            "synthetic"
        )
        return {"source": "demo" if synthetic else "import", "rows": rows}
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f"Некорректный JSON: {exc}") from exc


@app.post("/api/summary")
def summary(payload: SummaryRequest):
    return summarize(
        [row.model_dump() for row in payload.rows],
        payload.threshold,
        payload.class_threshold,
    )


def prepare_image(upload, directory, i, camera, date):
    """Декодируем изображение до запуска ML; удаляем EXIF из копии.
    Время съёмки читается из EXIF или задаётся пользователем, не угадывается.
    """
    raw = upload.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"{upload.filename}: файл превышает 10 МБ.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if (
                im.format not in ("JPEG", "PNG", "WEBP")
                or im.width * im.height > 30_000_000
            ):
                raise ValueError("Поддерживаются JPEG, PNG и WebP до 30 Мп.")
            exif = im.getexif()
            shot_date = None
            try:
                exif_sub = exif.get_ifd(34665)
                original = exif_sub.get(36867) or exif.get(36867) or exif.get(306)
                if original:
                    shot_date = (
                        datetime.strptime(str(original), "%Y:%m:%d %H:%M:%S")
                        .date()
                        .isoformat()
                    )
            except (TypeError, ValueError, AttributeError):
                pass
            image = ImageOps.exif_transpose(im).convert("RGB")
            key = f"frame_{i:04d}.jpg"
            image.save(directory / key, quality=95)
            image.thumbnail((560, 420))
            preview = io.BytesIO()
            image.save(preview, format="JPEG", quality=75)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(
            f"{upload.filename}: изображение повреждено или слишком велико."
        ) from exc
    return key, {
        "name": filename(upload.filename or key),
        "camera": camera,
        "date": shot_date or date or None,
        "preview": "data:image/jpeg;base64,"
        + base64.b64encode(preview.getvalue()).decode("ascii"),
    }


@app.post("/api/analyze")
def analyze(
    files: list[UploadFile] = File(...),
    country: str = Form(""),
    camera: str = Form("Не указана"),
    date: str = Form(""),
):
    if not 1 <= len(files) <= MAX_IMAGES:
        raise HTTPException(400, f"Выберите от 1 до {MAX_IMAGES} изображений.")
    country = country.strip().upper()
    if country and not re.fullmatch(r"[A-Z]{3}", country):
        raise HTTPException(400, "Укажите трёхбуквенный код страны (например, RUS).")
    if date:
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError as exc:
            raise HTTPException(400, "Некорректная дата.") from exc
    if not run_lock.acquire(blocking=False):
        raise HTTPException(409, "Уже идёт обработка другой пачки.")
    try:
        with tempfile.TemporaryDirectory(prefix="ecowatch_") as folder:
            root = Path(folder)
            images = root / "images"
            images.mkdir()
            metadata = dict(
                prepare_image(
                    upload, images, i, camera.strip()[:80] or "Не указана", date
                )
                for i, upload in enumerate(files)
            )
            raw = run_speciesnet(images, root / "predictions.json", country)
            if not isinstance(raw, dict) or not isinstance(
                raw.get("predictions"), list
            ):
                raise InferenceError("SpeciesNet вернул неожиданный формат.")
            known = set()
            for prediction in raw["predictions"]:
                if not isinstance(prediction, dict) or not isinstance(
                    prediction.get("filepath"), str
                ):
                    raise InferenceError("SpeciesNet вернул запись без имени файла.")
                key = filename(prediction["filepath"])
                if key not in metadata or key in known:
                    raise InferenceError("SpeciesNet вернул лишний или повторный кадр.")
                known.add(key)
            # Пропущенный моделью файл считается ошибкой, а не пустым кадром.
            for key in metadata.keys() - known:
                raw["predictions"].append(
                    {"filepath": key, "failures": ["MISSING_OUTPUT"]}
                )
            return {"source": "model", "rows": normalize(raw, metadata)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except InferenceError as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        run_lock.release()
