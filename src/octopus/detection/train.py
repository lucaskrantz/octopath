import shutil
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

import yaml

from octopus.config import DetectorConfig
from octopus.datasets.split import prepared_path
from octopus.datasets.validate import require_ready
from octopus.detection.yolo import PRETRAINED_SHA256, PRETRAINED_URL, resolve_detector_device
from octopus.io import (
    atomic_text,
    checksum,
    fingerprint,
    provenance,
    read_json,
    write_json,
)


def upstream_checkpoint(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            path = Path(temp) / target.name
            urlretrieve(PRETRAINED_URL, path)
            if checksum(path) != PRETRAINED_SHA256:
                raise ValueError("downloaded upstream YOLOX checkpoint checksum mismatch")
            path.replace(target)
    if checksum(target) != PRETRAINED_SHA256:
        raise ValueError(f"unverified upstream YOLOX checkpoint: {target}")
    return target


def train_detector(
    root: Path, output: Path, config: DetectorConfig, checkpoint: Path | None, resume: bool = False
) -> dict:
    data_hash = require_ready(root, ("train", "val", "test"))
    dataset = prepared_path(root)
    split = read_json(root / "manifests" / "split.json")
    samples = read_json(dataset / "detection.json")["samples"]
    for name in ("train", "val"):
        if not any(row["split"] == name and row["boxes"] for row in samples):
            raise ValueError(f"detector requires positive reviewed examples in {name}")
    device = resolve_detector_device(config.device)
    from libreyolo import LibreYOLOX

    batch = (8 if device == "cuda" else 4) if config.batch_size == "auto" else config.batch_size
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    resolved = {
        **config.model_dump(mode="json"),
        "device": device,
        "batch_size": batch,
        "augmentations": {
            "mosaic_prob": 0.0,
            "mixup_prob": 0.0,
            "hsv_prob": 0.65,
            "flip_prob": 0.5,
            "workers": 0,
        },
    }
    if checkpoint is None and config.pretrained:
        checkpoint = upstream_checkpoint(output.parent / "pretrained" / "yolox_nano.pth")
    checkpoint_hash = checksum(checkpoint) if checkpoint else None
    run_id = "detector-" + fingerprint([data_hash, resolved, checkpoint_hash])[:16]
    run = output / run_id
    backend_checkpoint = run / "training" / "weights" / "last.pt"
    run.mkdir(exist_ok=True)
    if (run / "training").exists() and not resume:
        raise ValueError(f"run exists: {run}; use --resume to continue its saved checkpoint")
    if resume and not backend_checkpoint.is_file():
        raise ValueError(f"no last checkpoint to resume at {backend_checkpoint}")
    model_path = backend_checkpoint if resume else checkpoint
    model = LibreYOLOX(
        str(model_path.resolve()) if model_path else None,
        size="n",
        nb_classes=80 if model_path else 1,
        device=device,
    )
    info = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "training",
        "data_fingerprint": data_hash,
        "split_fingerprint": split["fingerprint"],
        "initial_checkpoint_sha256": checkpoint_hash,
        "resolved": resolved,
        **provenance(),
    }
    write_json(run / "run.json", info)
    atomic_text(run / "resolved-config.yaml", yaml.safe_dump(resolved))
    # Resolve absolute split directories for the installed loader. The export can be moved.
    detector_yaml = run / "dataset.yaml"
    atomic_text(
        detector_yaml,
        yaml.safe_dump(
            {
                "path": str(dataset),
                **{name: f"images/{name}" for name in ("train", "val", "test")},
                "nc": 1,
                "names": {0: "octopus"},
            }
        ),
    )
    try:
        results = model.train(
            data=str(detector_yaml),
            epochs=config.max_epochs,
            patience=config.patience,
            batch=batch,
            imgsz=config.input_size,
            seed=config.seed,
            device=device,
            optimizer=config.optimizer,
            lr0=config.learning_rate,
            project=str(run),
            name="training",
            exist_ok=True,
            resume=resume,
            pretrained=bool(checkpoint),
            amp=device == "cuda",
            save_plots=True,
            **resolved["augmentations"],
        )
        for name in ("best.pt", "last.pt"):
            path = backend_checkpoint.parent / name
            if not path.is_file():
                raise ValueError(f"detector backend did not save {name}")
            with tempfile.TemporaryDirectory(dir=output) as temp:
                staging = Path(temp) / name
                shutil.copyfile(path, staging)
                staging.replace(output / name)
        info["status"] = "finished"
        info["checkpoints"] = {name: checksum(output / name) for name in ("best.pt", "last.pt")}
        info["metrics"] = {
            k: v for k, v in results.items() if isinstance(v, (int, float, str, bool))
        }
        write_json(output / "selection.json", info)
    except BaseException as error:
        info["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        info["error"] = str(error)
        raise
    finally:
        write_json(run / "run.json", info)
    return info
