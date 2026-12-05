"""Shared synthetic media. These fixtures are never training or evaluation evidence."""

from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from octopus.types import VideoFrame
from octopus.video.encode import Encoder


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.mp4"
    positions = np.cumsum([0] + [4, 5, 6, 5] * 11)
    with Encoder(path, 20) as encoder:
        for i, t in enumerate(positions):
            image = np.full((96, 160, 3), 50, dtype=np.uint8)
            cv2.rectangle(image, (8 + i, 35), (26 + i, 50), (100, 145, 180), -1)
            frame = VideoFrame(i, int(t), Fraction(1, 100), Fraction(1, 20), image)
            encoder.push(frame, image)
    encoder.validate()
    return path
