"""Streaming fade-through-black guard shared by sampling and draft tracking."""

import cv2
import numpy as np

from octopus.types import Image


def thumbnail(image: Image) -> Image:
    return np.asarray(cv2.resize(image, (96, 54)), dtype=np.uint8)


class FadeDetector:
    def __init__(self) -> None:
        self.reference: Image | None = None
        self.previous = 0.0
        self.descents = 0

    def update(self, thumb: Image) -> bool:
        """Return True on the first frame emerging from black into a different view."""
        level = float(thumb.mean())
        previous = self.previous
        self.previous = level
        emerging = previous <= 1 < level
        fade = (
            emerging
            and self.descents >= 2
            and self.reference is not None
            and _different(self.reference, thumb)
        )
        if emerging:
            self.reference = None
            self.descents = 0
        if level >= 8:
            self.reference = thumb
        if previous - level >= 0.5:
            self.descents += 1
        elif level - previous >= 0.5:
            self.descents = 0
        return fade


def _different(before: Image, after: Image) -> bool:
    # Normalize exposure and limit the influence of persistent bright graphics.
    def normalized(image: Image) -> np.ndarray:
        return np.minimum(image.astype(np.float32) / image.mean(), 4)

    return float(cv2.absdiff(normalized(before), normalized(after)).mean()) > 0.4
