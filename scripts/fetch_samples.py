"""Загрузить небольшую выборку реальных фото из тестовых данных SpeciesNet.

Снимки не публикуются вместе с EcoWatch: список URL и SHA-256 сохраняется
локально, чтобы можно было проверить происхождение тестовой выборки.
"""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image

# Фиксируем версию набора: изменения чужого репозитория не меняют наш пример.
SOURCE_COMMIT = "a4794d19bdebc80b0bee47bfe0adae01438e7347"
SOURCE = f"https://github.com/google/cameratrapai/blob/{SOURCE_COMMIT}/test_data"
ROOT = (
    f"https://raw.githubusercontent.com/google/cameratrapai/{SOURCE_COMMIT}/test_data"
)
SAMPLES = (
    "african_elephants.jpg",
    "human.jpg",
    "blank.jpg",
    "american_black_bear.jpg",
    "vehicle.jpg",
    "domestic_cattle.jpg",
    "domestic_dog.jpg",
    "gazelles_and_zebra.jpg",
    "human_and_dog.jpg",
    "ocelot.jpg",
    "blank2.jpg",
    "blank3.jpg",
)


def get(url):
    """Ограничиваем ожидание, чтобы недоступный источник не подвесил загрузку."""
    with urlopen(
        Request(url, headers={"User-Agent": "EcoWatch-educational-prototype"}),
        timeout=30,
    ) as response:
        return response.read()


def fetch_samples(output, count):
    """Сохраняем ровно count фото и индекс с источниками и контрольными суммами."""
    if not 1 <= count <= len(SAMPLES):
        raise ValueError(f"Число снимков должно быть от 1 до {len(SAMPLES)}.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(
            "Выберите пустой каталог через --out, чтобы не смешать выборки."
        )

    manifest = []
    # Поврежденные изображения и варианты одного фото из upstream сюда не входят.
    for i, original in enumerate(SAMPLES[:count], start=1):
        data = get(f"{ROOT}/{original}")
        with Image.open(BytesIO(data)) as photo:
            photo.verify()
        name = f"{i:02d}_{original}"
        (output / name).write_bytes(data)
        manifest.append(
            {
                "file": name,
                "repository_path": f"test_data/{original}",
                "source": f"{SOURCE}/{original}",
                "source_commit": SOURCE_COMMIT,
                "attribution": f"{SOURCE}/README.md",
                "license": "CDLA-Permissive-1.0",
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--count",
        type=int,
        default=8,
        choices=range(1, len(SAMPLES) + 1),
        metavar="1-12",
    )
    parser.add_argument("--out", type=Path, default=Path("input/samples"))
    args = parser.parse_args()
    try:
        manifest = fetch_samples(args.out, args.count)
    except (OSError, URLError, ValueError) as error:
        raise SystemExit(f"Не удалось загрузить тестовые фото: {error}") from error
    print(f"Загружено {len(manifest)} снимков в {args.out}.")


if __name__ == "__main__":
    main()
