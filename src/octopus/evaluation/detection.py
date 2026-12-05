from collections.abc import Callable

import numpy as np

from octopus.types import Box, Detection, iou


def detection_metrics(
    rows: list[dict], predictions: list[list[Detection]], visible_confidence: float = 0.5
) -> dict:
    positives = sum(len(row["boxes"]) for row in rows)
    detections = sorted(
        (
            (idx, d)
            for idx, items in enumerate(predictions)
            for d in sorted(items, key=lambda x: -x.confidence)[:100]
        ),
        key=lambda index_detection: -index_detection[1].confidence,
    )
    errors: dict[str, list] = {"false_positives": [], "false_negatives": []}

    def evaluate(threshold: float, record_failures: bool = False) -> dict:
        used: set[tuple[int, int]] = set()
        tp: list[bool] = []
        counts = {"tp": 0, "fp": 0, "fn": 0}

        def reference(idx: int, box: Box | list, **extra) -> dict:
            row = rows[idx]
            return {
                key: row.get(key) for key in ("asset_id", "source_id", "frame_index", "timestamp_s")
            } | {
                "bbox_xyxy": box,
                **extra,
            }

        for idx, detection in detections:
            candidates = [
                (iou(detection.bbox_xyxy, tuple(box)), j)
                for j, box in enumerate(rows[idx]["boxes"])
                if (idx, j) not in used
            ]
            overlap, match = max(candidates, default=(0.0, -1), key=lambda x: x[0])
            hit = overlap >= threshold
            tp.append(hit)
            if hit:
                used.add((idx, match))
            if record_failures and detection.confidence >= visible_confidence:
                if hit:
                    counts["tp"] += 1
                else:
                    counts["fp"] += 1
                    errors["false_positives"].append(
                        reference(idx, detection.bbox_xyxy, confidence=detection.confidence)
                    )
        if record_failures:
            visible_matches = evaluate_visible(rows, detections, visible_confidence, threshold)
            for idx, row in enumerate(rows):
                for j, box in enumerate(row["boxes"]):
                    if (idx, j) not in visible_matches:
                        errors["false_negatives"].append(reference(idx, box))
            counts["fn"] = len(errors["false_negatives"])
        cumulative = np.cumsum(tp, dtype=float)
        precision = cumulative / np.arange(1, len(tp) + 1)
        recall = cumulative / positives if positives else np.zeros(len(tp))
        interpolated = [
            float(precision[recall >= r].max(initial=0)) for r in np.linspace(0, 1, 101)
        ]
        return {
            "ap": float(np.mean(interpolated)) if positives else None,
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "confidence": [d.confidence for _, d in detections],
            **counts,
        }

    results = [evaluate(round(0.5 + 0.05 * i, 2), i == 0) for i in range(10)]
    first = results[0]
    tp, fp, fn = (first[field] for field in ("tp", "fp", "fn"))
    return {
        "frames": len(rows),
        "positive_frames": sum(bool(r["boxes"]) for r in rows),
        "negative_frames": sum(not r["boxes"] for r in rows),
        "ground_truth_boxes": positives,
        "map50": first["ap"],
        "map50_95": float(np.mean([r["ap"] for r in results])) if positives else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision_recall_curve": {
            key: first[key] for key in ("precision", "recall", "confidence")
        },
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "failure_examples": errors,
    }


def evaluate_visible(
    rows: list[dict], detections: list[tuple[int, Detection]], confidence: float, threshold: float
) -> set[tuple[int, int]]:
    used = set()
    for idx, detection in detections:
        if detection.confidence < confidence:
            continue
        overlap, match = max(
            (
                (iou(detection.bbox_xyxy, tuple(box)), j)
                for j, box in enumerate(rows[idx]["boxes"])
                if (idx, j) not in used
            ),
            default=(0.0, -1),
            key=lambda pair: pair[0],
        )
        if overlap >= threshold:
            used.add((idx, match))
    return used


def sliced(
    rows: list[dict],
    predictions: list[list[Detection]],
    predicate: Callable[[dict], bool],
    threshold: float,
) -> dict:
    cohort = [
        (row, detection) for row, detection in zip(rows, predictions, strict=True) if predicate(row)
    ]
    if not cohort:
        return {"frames": 0, "map50": None}
    selected_rows, selected_predictions = zip(*cohort)
    result = detection_metrics(list(selected_rows), list(selected_predictions), threshold)
    return {
        key: value
        for key, value in result.items()
        if key not in {"precision_recall_curve", "failure_examples"}
    }
