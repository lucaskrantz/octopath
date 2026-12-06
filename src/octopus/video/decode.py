from collections.abc import Generator
from pathlib import Path
from typing import cast

import av

from octopus.types import Image, VideoFrame


class Decoder:
    def __init__(self, path: Path):
        self.path = path.resolve(strict=True)

    def metadata(self) -> dict:
        with av.open(str(self.path)) as container:
            if not container.streams.video:
                raise ValueError(f"no video stream in {self.path}")
            stream = container.streams.video[0]
            info = stream.codec_context
            return {
                "backend": "pyav",
                "version": av.__version__,
                "codec": info.name,
                "width": info.width,
                "height": info.height,
                "time_base": str(stream.time_base),
                "nominal_fps": float(stream.average_rate) if stream.average_rate else None,
                "duration_s": float(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base
                else None,
                "has_audio": bool(container.streams.audio),
            }

    def __iter__(self) -> Generator[VideoFrame, None, None]:
        with av.open(str(self.path)) as container:
            if not container.streams.video:
                raise ValueError(f"no video stream in {self.path}")
            previous = None
            index = 0
            for packet in container.demux(video=0):
                # Ogg/Theora streams carry empty packets for repeated frames; the demuxer's
                # trailing flush packet is also empty but has no decoding timestamp, and
                # dropping it would lose frames still buffered by the decoder.
                if packet.size == 0 and packet.dts is not None:
                    continue
                for frame in packet.decode():
                    if frame.pts is None or not frame.time_base:
                        raise ValueError(f"missing presentation timestamp at frame {index}")
                    timestamp = frame.pts * frame.time_base
                    if previous is not None and timestamp <= previous:
                        raise ValueError(f"non-monotonic presentation timestamp at frame {index}")
                    previous = timestamp
                    yield VideoFrame(
                        index,
                        frame.pts,
                        frame.time_base,
                        frame.duration * frame.time_base
                        if frame.duration and frame.duration > 0
                        else None,
                        cast(Image, frame.to_ndarray(format="bgr24")),
                    )
                    index += 1
            if previous is None:
                raise ValueError(f"no decoded frames in {self.path}")
