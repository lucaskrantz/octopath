"""Portable, image-bound annotation responses and conservative agreement rules."""

import hashlib
from pathlib import Path
from typing import Literal

import cv2
from pydantic import BaseModel, ConfigDict, Field

from octopus.io import read_json

PROMPT = """Review key.png at native resolution. grid.png has source pixel coordinates.
context.jpg shows this interval in chronological order. Label only the keyframe.
Inspect a rendered preview of proposed boxes and refine if needed. Use one tight
[x1,y1,x2,y2] integer box per confidently distinct octopus, covering visible pixels
only. Origin top left, right and bottom exclusive. Use local track IDs starting at
1 in left-to-right order. Mark occlusion and image-edge truncation. Estimate the
visible fraction (0,1]. Do not shrink boxes to avoid graphics. If presence, identity
or extent is uncertain, abstain with no boxes. Negative requires positive evidence
of clear empty habitat. Darkness and unresolved detail require abstention.
Return only JSON matching the schema. Copy pixels_sha256 exactly. Explain visual cues."""
Rect = tuple[int, int, int, int]


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )


class Instance(Strict):
    track_id: int = Field(ge=1)
    bbox_xyxy: Rect
    visibility: float = Field(gt=0, le=1)
    occluded: bool
    truncated: bool


class Answer(Strict):
    pixels_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    verdict: Literal["positive", "negative", "abstain"]
    reason: str = Field(min_length=1, max_length=2000)
    objects: list[Instance]


def check_rect(rect: Rect, width: int, height: int) -> None:
    x, y, a, b = rect
    if not (0 <= x < a <= width and 0 <= y < b <= height):
        raise ValueError(f"invalid native rectangle {rect}")


def validate(raw: str, request: dict) -> Answer:
    answer = Answer.model_validate_json(raw)
    if answer.pixels_sha256 != request["pixels_sha256"]:
        raise ValueError("answer refers to another keyframe")
    if bool(answer.objects) != (answer.verdict == "positive"):
        raise ValueError("only positives require boxes")
    if sorted(o.track_id for o in answer.objects) != list(range(1, len(answer.objects) + 1)):
        raise ValueError("expected unique local IDs starting at one")
    for obj in answer.objects:
        check_rect(obj.bbox_xyxy, request["width"], request["height"])
    return answer


def preview(packet: Path, raw: str, output: Path, crop: Rect | None = None) -> None:
    request = read_json(packet / "request.json")
    answer = validate(raw, request)
    image = cv2.imread(str(packet / "key.png"))
    if image is None or hashlib.sha256(image.tobytes()).hexdigest() != answer.pixels_sha256:
        raise ValueError("keyframe pixels changed")
    for obj in answer.objects:
        x, y, a, b = obj.bbox_xyxy
        cv2.rectangle(image, (x, y), (a - 1, b - 1), (0, 255, 255), 3)
        cv2.putText(
            image,
            str(obj.track_id),
            (x + 3, y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
    if crop:
        check_rect(crop, request["width"], request["height"])
        x, y, a, b = crop
        image = image[y:b, x:a]
    if not cv2.imwrite(str(output), image):
        raise OSError("preview write failed")
