from pathlib import Path
from typing import cast

from octopus.config import DetectorConfig
from octopus.io import checksum
from octopus.types import Box, Detection, VideoFrame, clip_box

PRETRAINED_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth"
)
PRETRAINED_SHA256 = "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b"


def resolve_device(requested: str) -> str:
    try:
        import torch
    except ImportError as error:
        raise ValueError(
            "PyTorch unavailable; install the ml extra with uv sync --extra ml"
        ) from error
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable")
    return requested


def resolve_detector_device(requested: str) -> str:
    device = resolve_device(requested)
    if device == "mps":
        raise ValueError("YOLOX is supported on CPU or CUDA in Octopath; choose --device cpu")
    return device


class YoloDetector:
    # Filled by octopus.detection.family.build_detector from the checkpoint's own record; None
    # when the checkpoint records no trained image size.
    checkpoint_input_size: int | None = None

    def __init__(self, path: Path, config: DetectorConfig):
        checkpoint = path.resolve(strict=True)
        self.device = resolve_detector_device(config.device)
        from libreyolo import LibreYOLOX

        self.config = config
        self.model = LibreYOLOX(str(checkpoint), size="n", device=self.device)
        if self.model.nb_classes != 1 or self.model.names != {0: "octopus"}:
            raise ValueError("checkpoint must be a single-class YOLOX-Nano trained for octopus")
        self.checkpoint_sha256 = checksum(checkpoint)

    def detect(self, frame: VideoFrame) -> list[Detection]:
        return self.detect_image(frame.image)

    def detect_image(self, image) -> list[Detection]:
        height, width = image.shape[:2]
        result = self.model(
            image,
            conf=self.config.confidence,
            iou=self.config.nms_iou,
            imgsz=self.config.input_size,
            color_format="bgr",
        )
        detections = []
        for raw, confidence, class_id in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
            strict=True,
        ):
            box = clip_box(cast(Box, tuple(raw)), width, height)
            if class_id == 0 and box is not None:
                detections.append(
                    Detection(detection_id=len(detections), confidence=confidence, bbox_xyxy=box)
                )
        return detections
