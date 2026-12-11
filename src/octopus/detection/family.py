from __future__ import annotations

import re
from pathlib import Path

from octopus.config import DetectorConfig
from octopus.detection.rfdetr import RFDETRDetector
from octopus.detection.yolo import YoloDetector

MODEL_FAMILIES = {"yolox-nano": "yolox", "rfdetr-nano": "rfdetr"}
FAMILY_MODELS = {family: model for model, family in MODEL_FAMILIES.items()}


def checkpoint_family(path: Path) -> str | None:
    """Return the libreyolo model family a checkpoint records, if it records one."""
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
    family = payload.get("model_family") if isinstance(payload, dict) else None
    return family if isinstance(family, str) and family else None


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


def _reported_family(error: RuntimeError) -> str | None:
    match = re.search(r"model_family='([^']+)'", str(error))
    return match.group(1) if match else None


def build_detector(path: Path, config: DetectorConfig) -> YoloDetector | RFDETRDetector:
    """Load a checkpoint with the detector class its recorded model family requires."""
    checkpoint = path.resolve(strict=True)
    configured = config.model
    family = MODEL_FAMILIES[configured]
    trained = checkpoint_family(checkpoint)
    if trained is not None and trained != family:
        raise ValueError(family_mismatch(checkpoint, trained, configured))
    detector = RFDETRDetector if family == "rfdetr" else YoloDetector
    try:
        return detector(checkpoint, config)
    except RuntimeError as error:
        trained = _reported_family(error)
        if trained is None or trained == family:
            raise
        raise ValueError(family_mismatch(checkpoint, trained, configured)) from error
