"""Загрузить небольшую выборку реальных фотоловушек из тестовых данных MegaDetector.

Снимки не публикуются вместе с EcoWatch: список URL и SHA-256 сохраняется
локально, чтобы можно было проверить происхождение тестовой выборки.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = 'https://api.github.com/repos/agentmorris/MegaDetector/contents/test_images'


def get(url):
    with urlopen(Request(url, headers={'User-Agent': 'EcoWatch-educational-prototype'}), timeout=30) as response:
        return response.read()


def discover(url):
    for item in json.loads(get(url)):
        if item['type'] == 'dir':
            yield from discover(item['url'])
        elif item['type'] == 'file' and Path(item['name']).suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            if item.get('download_url'):
                yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=8, choices=range(1, 21), metavar='1–20')
    parser.add_argument('--out', type=Path, default=Path('input/samples'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, item in enumerate(discover(ROOT)):
        if i >= args.count:
            break
        data = get(item['download_url'])
        name = f'{i+1:02d}_{Path(item["name"]).name}'
        (args.out / name).write_bytes(data)
        manifest.append({'file': name, 'repository_path': item['path'],
                         'source': item['html_url'], 'sha256': hashlib.sha256(data).hexdigest()})
    if not manifest:
        raise SystemExit('Не удалось найти изображения; загрузите снимки вручную из LILA BC.')
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Загружено {len(manifest)} снимков в {args.out}.')


if __name__ == '__main__':
    main()
