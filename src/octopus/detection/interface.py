from typing import Protocol

from octopus.types import Detection, VideoFrame


class Detector(Protocol):
    def detect(self, frame: VideoFrame) -> list[Detection]: ...
