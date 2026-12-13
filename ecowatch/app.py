"""HTTP API и локальный интерфейс EcoWatch."""
import base64
import io
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from .analysis import filename, normalize, summarize
from .demo import demo_document
from .inference import InferenceError, run_speciesnet

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title='EcoWatch', version='1.0.0')
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')
run_lock = Lock()
MAX_BYTES = 10 * 1024 * 1024
MAX_IMAGES = 100
Image.MAX_IMAGE_PIXELS = 30_000_000


@app.get('/')
def home():
    return FileResponse(ROOT / 'static' / 'index.html')


@app.get('/api/demo')
def demo():
    return {'source': 'demo', 'rows': normalize(demo_document())}


@app.post('/api/import')
def import_results(file: UploadFile = File(...)):
    """Импортируем только JSON, никогда не читаем пути с диска из JSON."""
    raw = file.file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, 'JSON превышает 20 МБ.')
    try:
        document = json.loads(raw)
        rows = normalize(document)
        if len(rows) > 10000:
            raise ValueError('Импорт ограничен 10 000 кадрами.')
        synthetic = isinstance(document.get('info'), dict) and document['info'].get('synthetic')
        return {'source': 'demo' if synthetic else 'import', 'rows': rows}
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f'Некорректный JSON: {exc}') from exc


@app.post('/api/summary')
def summary(payload: dict):
    try:
        return summarize(payload['rows'], float(payload.get('threshold', .5)),
                         float(payload.get('class_threshold', .5)))
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(400, 'Не удалось рассчитать показатели.') from exc


def prepare_image(upload, directory, i, camera, date):
    """Декодируем изображение до запуска ML; удаляем EXIF из копии.
    Время съёмки читается из EXIF или задаётся пользователем, не угадывается.
    """
    raw = upload.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f'{upload.filename}: файл превышает 10 МБ.')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('JPEG', 'PNG', 'WEBP') or im.width * im.height > 30_000_000:
                raise ValueError('Поддерживаются JPEG, PNG и WebP до 30 Мп.')
            exif = im.getexif()
            shot_date = None
            try:
                exif_sub = exif.get_ifd(34665)
                original = exif_sub.get(36867) or exif.get(36867) or exif.get(306)
                if original:
                    shot_date = datetime.strptime(str(original), '%Y:%m:%d %H:%M:%S').date().isoformat()
            except (TypeError, ValueError, AttributeError):
                pass
            image = ImageOps.exif_transpose(im).convert('RGB')
            key = f'frame_{i:04d}.jpg'
            image.save(directory / key, quality=95)
            image.thumbnail((560, 420))
            preview = io.BytesIO()
            image.save(preview, format='JPEG', quality=75)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f'{upload.filename}: изображение повреждено или слишком велико.') from exc
    return key, {'name': filename(upload.filename or key), 'camera': camera,
                 'date': shot_date or date or None,
                 'preview': 'data:image/jpeg;base64,' + base64.b64encode(preview.getvalue()).decode('ascii')}


@app.post('/api/analyze')
def analyze(files: list[UploadFile] = File(...), country: str = Form(''),
            camera: str = Form('Не указана'), date: str = Form('')):
    if not 1 <= len(files) <= MAX_IMAGES:
        raise HTTPException(400, f'Выберите от 1 до {MAX_IMAGES} изображений.')
    country = country.strip().upper()
    if country and not re.fullmatch(r'[A-Z]{3}', country):
        raise HTTPException(400, 'Укажите трёхбуквенный код страны (например, RUS).')
    if date:
        try:
            datetime.strptime(date, '%Y-%m-%d')
        except ValueError as exc:
            raise HTTPException(400, 'Некорректная дата.') from exc
    if not run_lock.acquire(blocking=False):
        raise HTTPException(409, 'Уже идёт обработка другой пачки.')
    try:
        with tempfile.TemporaryDirectory(prefix='ecowatch_') as folder:
            root = Path(folder)
            images = root / 'images'
            images.mkdir()
            metadata = dict(prepare_image(upload, images, i, camera.strip()[:80] or 'Не указана', date)
                            for i, upload in enumerate(files))
            raw = run_speciesnet(images, root / 'predictions.json', country)
            if not isinstance(raw, dict) or not isinstance(raw.get('predictions'), list):
                raise InferenceError('SpeciesNet вернул неожиданный формат.')
            # Пропущенный моделью файл считается ошибкой, а не пустым кадром.
            known = {filename(p.get('filepath', '')) for p in raw['predictions'] if isinstance(p, dict)}
            for key in metadata.keys() - known:
                raw['predictions'].append({'filepath': key, 'failures': ['MISSING_OUTPUT']})
            return {'source': 'model', 'rows': normalize(raw, metadata)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except InferenceError as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        run_lock.release()
