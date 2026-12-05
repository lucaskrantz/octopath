import platform
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.error import FFmpegError

from octopus.io import provenance
from octopus.types import VideoFrame
from octopus.video.encode import Encoder


def doctor() -> dict:
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    device: dict[str, bool | str] = {"cpu": True, "cuda": False, "mps_available": False}
    try:
        import torch

        device.update(
            cuda=torch.cuda.is_available(), mps_available=torch.backends.mps.is_available()
        )
        if torch.cuda.is_available():
            device["cuda_name"] = torch.cuda.get_device_name()
    except ImportError:
        pass
    h264, encoder_error = False, None
    try:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "probe.mp4"
            image = np.zeros((32, 32, 3), dtype=np.uint8)
            with Encoder(path, 5) as encoder:
                encoder.push(VideoFrame(0, 0, Fraction(1, 5), Fraction(1, 5), image), image)
            encoder.validate()
            h264 = True
    except (OSError, ValueError, FFmpegError) as error:
        encoder_error = str(error)
    ffmpeg_version = (
        subprocess.run([ffmpeg, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
        if ffmpeg
        else None
    )
    return {
        "schema_version": 1,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "devices": device,
        "detector_supported_devices": ["cpu", *(["cuda"] if device["cuda"] else [])],
        "ffmpeg": ffmpeg_version,
        "ffprobe": ffprobe,
        "pyav": av.__version__,
        "h264_render_verified": h264,
        "encoder_error": encoder_error,
        **provenance(),
    }
