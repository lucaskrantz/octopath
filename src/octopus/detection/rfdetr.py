from pathlib import Path
from typing import cast

from octopus.config import DetectorConfig
from octopus.detection.yolo import resolve_device
from octopus.io import checksum
from octopus.types import Box, Detection, VideoFrame, clip_box


def resolve_rfdetr_device(requested: str) -> str:
    device = resolve_device(requested)
    if device == "mps":
        raise ValueError("RF-DETR runs on CPU or CUDA in Octopath; choose --device cpu")
    return device


class RFDETRDetector:
    # Filled by octopus.detection.family.build_detector from the checkpoint's own record; None
    # when the checkpoint records no trained image size.
    checkpoint_input_size: int | None = None

    def __init__(self, path: Path, config: DetectorConfig):
        checkpoint = path.resolve(strict=True)
        self.device = resolve_rfdetr_device(config.device)
        try:
            from libreyolo import LibreRFDETR
        except ImportError as error:
            raise ValueError(
                "RF-DETR checkpoints need libreyolo's optional RF-DETR dependencies, which the "
                "locked Octopath install omits; install transformers==5.4.0 in this environment "
                "(uv pip install 'transformers==5.4.0') and retry"
            ) from error
        self.config = config
        self.model = LibreRFDETR(str(checkpoint), size="n", device=self.device)
        if self.model.nb_classes != 1 or self.model.names != {0: "octopus"}:
            raise ValueError("checkpoint must be a single-class RF-DETR Nano trained for octopus")
        self.checkpoint_sha256 = checksum(checkpoint)

    def detect(self, frame: VideoFrame) -> list[Detection]:
        return self.detect_image(frame.image)

    def detect_image(self, image) -> list[Detection]:
        height, width = image.shape[:2]
        result = self.model(
            image,
            conf=self.config.confidence,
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
