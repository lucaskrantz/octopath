from typing import Protocol

import numpy as np

from octopus.tracking.association import Track
from octopus.types import Detection, Image


class Tracker(Protocol):
    def reset(self) -> None: ...

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        image: Image,
        motion: np.ndarray | None = None,
    ) -> list[Track]: ...
