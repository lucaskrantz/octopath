from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import NamedTuple

from octopus.config import DetectorConfig
from octopus.detection.rfdetr import RFDETRDetector
from octopus.detection.yolo import YoloDetector

MODEL_FAMILIES = {"yolox-nano": "yolox", "rfdetr-nano": "rfdetr"}
FAMILY_MODELS = {family: model for model, family in MODEL_FAMILIES.items()}


class CheckpointRecord(NamedTuple):
    """The training metadata a checkpoint writes beside its weights."""

    family: str | None
    input_size: int | None


def _lookup(holder: object, key: str) -> object | None:
    if isinstance(holder, dict):
        return holder.get(key)
    return getattr(holder, key, None)


def checkpoint_record(path: Path) -> CheckpointRecord:
    """Return the model family and image size a checkpoint records, if it records them."""
    try:
        import torch
    except ImportError as error:
        raise ValueError(
            "PyTorch unavailable; install the ml extra with uv sync --extra ml"
        ) from error
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Upstream and older checkpoints pickle optimizer or argument state that weights_only
        # rejects; libreyolo loads the same files with full metadata.
        payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        return CheckpointRecord(None, None)
    family = payload.get("model_family")
    # libreyolo stores the trained image size as `imgsz`; the upstream RF-DETR trainer stores
    # it as `args.resolution` in its argparse record.
    input_size = None
    for holder in (payload, _lookup(payload, "args"), _lookup(payload, "hyper_parameters")):
        for key in ("imgsz", "resolution"):
            value = _lookup(holder, key)
            if isinstance(value, int) and not isinstance(value, bool):
                input_size = value
                break
        if input_size is not None:
            break
    return CheckpointRecord(family if isinstance(family, str) and family else None, input_size)


def family_mismatch(checkpoint: Path, trained: str, configured: str) -> str:
    target = FAMILY_MODELS.get(trained)
    advice = (
        f"set detector.model to '{target}' in the pipeline config "
        f"(process and benchmark also accept --detector-model {target})"
        if target
        else "Octopath loads only model_family 'yolox' and 'rfdetr' checkpoints"
    )
    return (
        f"checkpoint {checkpoint} was trained with model_family='{trained}' "
        f"but detector.model is '{configured}'; {advice}"
    )


def input_size_mismatch(checkpoint: Path, recorded: int, configured: int) -> str:
    return (
        f"checkpoint {checkpoint} records {recorded}-pixel training inputs but "
        f"detector.input_size is {configured}; set detector.input_size: {recorded} to infer at "
        "the resolution the checkpoint was trained at"
    )


def _reported_family(error: RuntimeError) -> str | None:
    match = re.search(r"model_family='([^']+)'", str(error))
    return match.group(1) if match else None


def build_detector(path: Path, config: DetectorConfig) -> YoloDetector | RFDETRDetector:
    """Load a checkpoint with the detector class its recorded model family requires."""
    checkpoint = path.resolve(strict=True)
    configured = config.model
    family = MODEL_FAMILIES[configured]
    record = checkpoint_record(checkpoint)
    if record.family is not None and record.family != family:
        raise ValueError(family_mismatch(checkpoint, record.family, configured))
    detector = RFDETRDetector if family == "rfdetr" else YoloDetector
    try:
        built = detector(checkpoint, config)
    except RuntimeError as error:
        trained = _reported_family(error)
        if trained is None or trained == family:
            raise
        raise ValueError(family_mismatch(checkpoint, trained, configured)) from error
    built.checkpoint_input_size = record.input_size
    if record.input_size is not None and record.input_size != config.input_size:
        warnings.warn(
            input_size_mismatch(checkpoint, record.input_size, config.input_size), stacklevel=2
        )
    return built
