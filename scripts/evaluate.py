"""Проверка детектора на вручную размеченной независимой выборке.

CSV: file,animal (0/1). В file указывается имя снимка без пути.
JSON: результат SpeciesNet. Синтетическое демо для оценки не подходит.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecowatch.analysis import normalize, summarize


def evaluate(document: dict, truth: dict[str, bool], threshold: float = 0.5) -> dict:
    """Сравниваем наличие животного в кадре с ручной разметкой."""
    if not isinstance(document, dict):
        raise ValueError("Ожидается JSON-объект с результатами SpeciesNet.")
    info = document.get("info")
    if isinstance(info, dict) and info.get("synthetic"):
        raise ValueError("Нельзя оценивать качество модели на синтетическом демо.")
    if any(type(actual) is not bool for actual in truth.values()):
        raise ValueError("Разметка должна содержать логические значения.")

    rows = summarize(normalize(document), threshold)["frames"]
    predicted = {row["file"]: row for row in rows}
    if len(predicted) != len(rows):
        raise ValueError("Имена файлов должны быть уникальными.")

    tp = fp = fn = tn = skipped = 0
    for name, actual in truth.items():
        row = predicted.get(name)
        # Сбой обработки не считается ни правильным, ни ошибочным распознаванием.
        # Такие кадры считаем отдельно, чтобы не скрыть неполную обработку набора.
        if row is None or row["failed"]:
            skipped += 1
            continue
        positive = row["status"] == "animal"
        if positive and actual:
            tp += 1
        elif positive:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1

    def ratio(numerator, denominator):
        # При нулевом знаменателе показатель не определён.
        return round(numerator / denominator, 4) if denominator else None

    return {
        "annotated": len(truth),
        "evaluated": tp + tn + fp + fn,
        "skipped": skipped,
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    truth = {}
    try:
        with args.ground_truth.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not {"file", "animal"}.issubset(reader.fieldnames or []):
                raise ValueError("В CSV нужны столбцы file и animal.")
            for row in reader:
                name = (row["file"] or "").strip()
                if not name or row["animal"] not in {"0", "1"} or name in truth:
                    raise ValueError("Ожидаются уникальные непустые file и animal=0/1.")
                truth[name] = row["animal"] == "1"
        if not truth:
            raise ValueError("CSV с разметкой пуст.")
        document = json.loads(args.predictions.read_text(encoding="utf-8"))
        metrics = evaluate(document, truth, args.threshold)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
