from pathlib import Path

import cv2

from octopus.config import PipelineConfig
from octopus.datasets.manifest import load_manifest
from octopus.datasets.split import prepared_path
from octopus.datasets.trajectories import collect
from octopus.datasets.validate import require_ready
from octopus.detection.family import build_detector
from octopus.evaluation.detection import detection_metrics, sliced
from octopus.evaluation.forecasting import forecast_metrics
from octopus.evaluation.tracking import mot_metrics
from octopus.forecasting.baselines import Baseline
from octopus.forecasting.calibration import load_calibration, load_selection
from octopus.forecasting.interface import Forecaster
from octopus.forecasting.train import BASELINES, check_detector_data
from octopus.io import checksum, dataset_path, fingerprint, provenance, read_json, write_json


def evaluate(
    root: Path,
    split: str,
    checkpoint: Path,
    forecaster: Path,
    calibration: Path | None,
    output: Path,
    config: PipelineConfig,
) -> dict:
    data_hash = require_ready(root, ("train", "val", split))
    check_detector_data(checkpoint, data_hash)
    model, config, selection = load_selection(forecaster, config, checksum(checkpoint))
    if (
        selection["data_fingerprint"] != data_hash
        or config.camera.model_dump(mode="json") != selection["camera"]
    ):
        raise ValueError("evaluation needs the selected data fingerprint and camera policy")
    radii = load_calibration(calibration, selection, config) if calibration else None
    detector = build_detector(checkpoint, config.detector)
    _, assets = load_manifest(root)
    cohort_assets = [asset for asset in assets if asset.split == split]
    prepared = prepared_path(root)
    rows = [r for r in read_json(prepared / "detection.json")["samples"] if r["split"] == split]
    if not rows:
        raise ValueError(f"{split} has no prepared detection samples")
    predictions = []
    for row in rows:
        image = cv2.imread(str(dataset_path(prepared, row["path"])))
        if image is None:
            raise ValueError(f"cannot decode prepared image {row['path']}")
        predictions.append(detector.detect_image(image))
    threshold = config.render.visible_confidence
    detection = detection_metrics(rows, predictions, threshold)
    sources = sorted({row["source_id"] for row in rows})
    challenges = sorted({tag for row in rows for tag in row["challenges"]})
    detection["per_source"] = {
        key: sliced(rows, predictions, lambda row: row["source_id"] == key, threshold)
        for key in sources
    }
    detection["challenges"] = {
        key: sliced(rows, predictions, lambda row: key in row["challenges"], threshold)
        for key in challenges
    }
    for key in ("occluded", "truncated"):
        detection["challenges"][key] = sliced(rows, predictions, lambda row: row[key], threshold)
    failures = detection.pop("failure_examples")
    detector_passed = detection["map50"] >= 0.75 if detection["map50"] is not None else None
    oracle = collect(root, cohort_assets, config)
    deployed = collect(root, cohort_assets, config, detector)
    tracking = mot_metrics(deployed.mot)
    batch = (
        "eval-"
        + fingerprint(
            [
                split,
                data_hash,
                selection["selection_id"],
                checksum(checkpoint),
                config.model_dump(mode="json"),
                radii,
            ]
        )[:16]
    )
    run = output / batch
    for name, sequence in deployed.mot.items():
        sequence.export(run / "mot" / name)
    candidates: dict[str, Forecaster] = {
        name: Baseline(name, config.forecast) for name in BASELINES
    }
    candidates[model.model_id] = model
    forecast = {
        name: {
            "oracle": forecast_metrics(candidate, oracle, config.forecast),
            "deployed": forecast_metrics(
                candidate,
                deployed,
                config.forecast,
                radii["radii_normalized"] if radii and name == model.model_id else None,
            ),
        }
        for name, candidate in candidates.items()
    }
    report = {
        "schema_version": 1,
        "split": split,
        "run_id": batch,
        "independent_groups": len({a.recording_group_id for a in cohort_assets}),
        "data_fingerprint": data_hash,
        "detector_sha256": checksum(checkpoint),
        "selection_id": selection["selection_id"],
        "calibration_id": radii["calibration_id"] if radii else None,
        "detection": detection,
        "tracking": tracking,
        "forecast": forecast,
        "gates": {
            "map50_at_least_0_75": detector_passed,
            "idf1_at_least_0_8": tracking["idf1"] >= 0.8 if tracking["available"] else None,
        },
        "configuration": config.model_dump(mode="json"),
        **provenance(),
    }
    write_json(run / "failure-examples.json", {"schema_version": 1, **failures})
    write_json(run / "metrics.json", report)
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots()
    curve = detection["precision_recall_curve"]
    axis.plot(curve["recall"], curve["precision"])
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title=f"Octopus detection · {split} · IoU 0.50",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    fig.savefig(run / "precision-recall.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"run": str(run), "gates": report["gates"]}
