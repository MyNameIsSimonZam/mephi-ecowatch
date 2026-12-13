"""Запуск SpeciesNet через официальный CLI."""

import json
import subprocess
import sys
from pathlib import Path


class InferenceError(RuntimeError):
    pass


def run_speciesnet(images: Path, output: Path, country: str = "") -> dict:
    """Пакет сам загружает веса MegaDetector и SpeciesNet при первом запуске.
    Запускаем отдельный процесс без shell, с таймаутом и контролем exit code.
    """
    command = [
        sys.executable,
        "-m",
        "speciesnet.scripts.run_model",
        "--folders",
        str(images.resolve()),
        "--predictions_json",
        str(output.resolve()),
    ]
    if country:
        command.extend(["--country", country])
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=1800, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise InferenceError(
            "Превышено время обработки (30 минут). Попробуйте меньшую пачку."
        ) from exc
    except OSError as exc:
        raise InferenceError("Не удалось запустить Python-процесс.") from exc
    if result.returncode or not output.is_file():
        log = (result.stderr or result.stdout)[-1500:]
        raise InferenceError(
            "SpeciesNet не завершил обработку. Проверьте установку requirements-ml.txt и доступ к весам.\n"
            + log
        )
    try:
        return json.loads(output.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise InferenceError("Не удалось прочитать результат SpeciesNet.") from exc
