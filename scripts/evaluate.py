"""Проверка детектора на вручную размеченной независимой выборке.

CSV: file,animal (0/1). JSON: реальные predictions SpeciesNet.
Не вычисляет метрики по демонстрационным данным.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecowatch.analysis import normalize, summarize


def evaluate(document, truth, threshold=.5):
    if document.get('info', {}).get('synthetic'):
        raise ValueError('Нельзя оценивать качество модели на синтетическом демо.')
    rows = summarize(normalize(document), threshold)['frames']
    predicted = {r['file']: r for r in rows}
    if len(predicted) != len(rows):
        raise ValueError('Имена файлов должны быть уникальными.')
    tp = fp = fn = tn = skipped = 0
    for name, actual in truth.items():
        row = predicted.get(name)
        if row is None or row['failed']:
            skipped += 1
            continue
        positive = row['status'] == 'animal'
        if positive and actual: tp += 1
        elif positive: fp += 1
        elif actual: fn += 1
        else: tn += 1
    def ratio(a, b):
        return round(a/b, 4) if b else None
    return {'annotated': len(truth), 'evaluated': tp+tn+fp+fn, 'skipped': skipped,
            'threshold': threshold, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': ratio(tp,tp+fp), 'recall': ratio(tp,tp+fn),
            'f1': ratio(2*tp,2*tp+fp+fn), 'accuracy': ratio(tp+tn,tp+tn+fp+fn)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions', type=Path)
    p.add_argument('ground_truth', type=Path)
    p.add_argument('--threshold', type=float, default=.5)
    args = p.parse_args()
    truth = {}
    with args.ground_truth.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['animal'] not in {'0', '1'} or row['file'] in truth:
                raise ValueError('Ожидаются уникальные file и animal=0/1.')
            truth[row['file']] = row['animal'] == '1'
    doc = json.loads(args.predictions.read_text(encoding='utf-8'))
    print(json.dumps(evaluate(doc, truth, args.threshold), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
