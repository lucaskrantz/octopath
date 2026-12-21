"""Streaming fade-through-black guard shared by sampling and draft tracking."""

import cv2
import numpy as np

from octopus.types import Image

BLACK = 1
VISIBLE = 8


def thumbnail(image: Image) -> Image:
    return np.asarray(cv2.resize(image, (96, 54)), dtype=np.uint8)


class FadeDetector:
    def __init__(self) -> None:
        self.reference: Image | None = None
        self.pending = False
        self.previous = 0.0
        self.descents = 0

    def update(self, thumb: Image) -> bool:
        """Compare views only when both have enough signal, even across a slow rise."""
        level = float(thumb.mean())
        drop = self.previous - level
        self.previous = level

        if self.pending:
            if level < VISIBLE:
                return False
            self.pending = False
            self.descents = 0
            before, self.reference = self.reference, thumb
            return before is not None and _different(before, thumb)

        if level >= VISIBLE:
            self.reference = thumb
        if drop >= 0.5:
            self.descents += 1
        elif drop <= -0.5:
            self.descents = 0
        if level <= BLACK and self.descents >= 2 and self.reference is not None:
            self.pending = True
        return False


def _different(before: Image, after: Image) -> bool:
    # Normalize exposure and limit the influence of persistent bright graphics.
    def normalized(image: Image) -> np.ndarray:
        return np.minimum(image.astype(np.float32) / image.mean(), 4)

    return float(cv2.absdiff(normalized(before), normalized(after)).mean()) > 0.4
