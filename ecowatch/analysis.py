"""Нормализация результатов SpeciesNet и экологические показатели.

Модуль не зависит от ML-библиотек: расчёты можно тестировать на малых
контролируемых примерах отдельно от дорогого запуска моделей.
"""

from collections import Counter, defaultdict
from datetime import datetime
from math import isfinite
from pathlib import PurePosixPath

CATEGORIES = {"1": "animal", "2": "human", "3": "vehicle"}


def confidence(value):
    """Некорректные значения не должны превращаться в уверенные предсказания."""
    try:
        value = float(value)
        return value if isfinite(value) and 0 <= value <= 1 else 0.0
    except (TypeError, ValueError):
        return 0.0


def taxon(label):
    """SpeciesNet хранит таксономию через ';': ID, класс, отряд, семейство,
    род, видовой эпитет, английское название. Сохраняем исходную строку.
    Не называем род или семейство видом.
    """
    parts = str(label or "").split(";")
    if len(parts) >= 7:
        genus, species = parts[4].strip().capitalize(), parts[5].strip().lower()
        scientific = " ".join(x for x in (genus, species) if x)
        common = parts[-1].strip()
        return {
            "label": common or scientific or "Не определено",
            "scientific": scientific,
            "species": bool(
                genus and species and scientific.casefold() != "homo sapiens"
            ),
            "raw": str(label),
        }
    return {
        "label": str(label or "Не определено"),
        "scientific": "",
        "species": False,
        "raw": str(label or ""),
    }


def filename(path):
    return PurePosixPath(str(path).replace("\\", "/")).name


def parse_date(value):
    if not value:
        return None
    try:
        return (
            datetime.fromisoformat(str(value).replace("Z", "+00:00")).date().isoformat()
        )
    except ValueError:
        return None


def normalize(document, metadata=None):
    """Поддерживаем новый формат с классификацией каждого объекта и старый
    формат 4.x (одна классификация на кадр). Старую классификацию нельзя
    присваивать нескольким животным одновременно.
    """
    if not isinstance(document, dict) or not isinstance(
        document.get("predictions"), list
    ):
        raise ValueError("Ожидается JSON SpeciesNet с массивом predictions.")
    metadata = metadata or {}
    rows = []
    for i, pred in enumerate(document["predictions"]):
        if not isinstance(pred, dict) or not isinstance(pred.get("filepath"), str):
            raise ValueError(f"Некорректный элемент predictions[{i}].")
        key = filename(pred["filepath"])
        meta = metadata.get(key, {})
        objects = []
        raw_detections = pred.get("detections")
        failed = bool(pred.get("failures")) or not isinstance(raw_detections, list)
        for det in raw_detections if isinstance(raw_detections, list) else []:
            if not isinstance(det, dict):
                continue
            category = CATEGORIES.get(str(det.get("category")))
            if category is None:
                continue
            classification = det.get("processed_classification") or {}
            if not isinstance(classification, dict):
                classification = {}
            box = det.get("bbox")
            # Координаты [x, y, w, h] нормированы относительно размера кадра.
            if not isinstance(box, list) or len(box) != 4:
                box = None
            else:
                box = [confidence(v) for v in box]
                box[2] = min(box[2], 1 - box[0])
                box[3] = min(box[3], 1 - box[1])
            objects.append(
                {
                    "category": category,
                    "score": confidence(det.get("conf")),
                    "taxon": taxon(classification.get("class")),
                    "class_score": confidence(classification.get("score")),
                    "bbox": box,
                }
            )
        # В старом формате есть только итоговое предсказание для кадра.
        animals = [obj for obj in objects if obj["category"] == "animal"]
        if (
            len(animals) == 1
            and not animals[0]["taxon"]["raw"]
            and pred.get("prediction")
        ):
            animals[0]["taxon"] = taxon(pred["prediction"])
            animals[0]["class_score"] = confidence(pred.get("prediction_score"))
        rows.append(
            {
                "id": str(i + 1),
                "file": meta.get("name", key),
                "date": parse_date(meta.get("date", pred.get("date"))),
                "camera": str(meta.get("camera", pred.get("camera")) or "Не указана"),
                "preview": meta.get("preview"),
                "objects": objects,
                "failed": failed,
                "model": str(pred.get("model_version") or "не указан"),
            }
        )
    return rows


def summarize(rows, threshold=0.5, class_threshold=0.5):
    """Считаем кадры с животными, детекции и подтверждённые моделью таксоны.
    Один кадр может содержать и животных, и человека. Пороги независимы.
    """
    if not (0 <= threshold <= 1 and 0 <= class_threshold <= 1):
        raise ValueError("Порог должен быть от 0 до 1.")
    frames = []
    taxa = Counter()
    species = set()
    activity = defaultdict(lambda: {"images": 0, "animal_frames": 0})
    alerts = []
    counts = Counter()
    for row in rows:
        dets = [o for o in row["objects"] if o["score"] >= threshold]
        cats = {d["category"] for d in dets}
        animal = "animal" in cats
        if row["failed"]:
            status = "error"
            counts["errors"] += 1
        elif animal:
            status = "animal"
        elif cats:
            status = "human_activity"
        else:
            status = "no_detection"
        # Ошибочные кадры исключаем из знаменателя, а не считаем пустыми.
        review = row["failed"] or any(
            o["category"] == "animal"
            and (not o["taxon"]["species"] or o["class_score"] < class_threshold)
            for o in dets
        )
        counts["review"] += int(review)
        labels = []
        if not row["failed"]:
            counts["valid"] += 1
            counts["animal_frames"] += int(animal)
            counts["human_frames"] += int(bool(cats & {"human", "vehicle"}))
            counts["no_detection"] += int(not cats)
            for d in dets:
                if d["category"] == "animal":
                    counts["animal_detections"] += 1
                    t = d["taxon"]
                    if t["species"] and d["class_score"] >= class_threshold:
                        # Объединяем по научному названию, не по переводу.
                        species.add(t["scientific"])
                        labels.append(t["scientific"])
                        taxa[t["scientific"]] += 1
            if row["date"]:
                a = activity[row["date"]]
                a["images"] += 1
                a["animal_frames"] += int(animal)
            if cats & {"human", "vehicle"}:
                alerts.append(
                    {
                        "file": row["file"],
                        "camera": row["camera"],
                        "date": row["date"],
                        "kind": "human_activity",
                        "message": "Человек или транспорт: проверить контекст наблюдения.",
                    }
                )
        if review:
            alerts.append(
                {
                    "file": row["file"],
                    "camera": row["camera"],
                    "date": row["date"],
                    "kind": "review",
                    "message": "Ошибка обработки или таксон требует ручной проверки.",
                }
            )
        frames.append(
            {
                **row,
                "visible_objects": dets,
                "status": status,
                "review": review,
                "species_labels": sorted(set(labels)),
            }
        )
    trend = [
        {"date": date, **v, "rate": round(v["animal_frames"] / v["images"] * 100, 1)}
        for date, v in sorted(activity.items())
    ]
    return {
        "metrics": {
            "images": len(rows),
            "valid": counts["valid"],
            "animal_frames": counts["animal_frames"],
            "animal_detections": counts["animal_detections"],
            "species": len(species),
            "human_frames": counts["human_frames"],
            "no_detection": counts["no_detection"],
            "errors": counts["errors"],
            "review": counts["review"],
            "alerts": len(alerts),
        },
        "taxa": [{"name": k, "detections": n} for k, n in taxa.most_common()],
        "trend": trend,
        "alerts": alerts,
        "frames": frames,
    }
