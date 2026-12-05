from typing import Protocol

import numpy as np

from octopus.tracking.history import History


class Forecaster(Protocol):
    @property
    def model_id(self) -> str: ...

    def predict(self, history: History, diagonal: float) -> np.ndarray:
        """Return full-horizon displacement divided by the reference diagonal."""
        ...
