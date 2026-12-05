"""Synthetic VFR test with deterministic detector outputs."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from octopus.config import CameraConfig, PipelineConfig
from octopus.forecasting.baselines import Baseline
from octopus.io import read_json
from octopus.pipeline import Pipeline, process_video
from octopus.types import Detection, FrameRecord
from octopus.video.decode import Decoder
from octopus.visualization.renderer import render_file


class SyntheticDetector:
    def detect(self, frame):
        x = float(8 + frame.index)
        return [Detection(detection_id=0, bbox_xyxy=(x, 35, x + 18, 50), confidence=0.92)]


def timestamps(path: Path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [float(f["best_effort_timestamp_time"]) for f in json.loads(result.stdout)["frames"]]


def test_vfr_pipeline_and_independent_replay(tmp_path, synthetic_video):
    # This fixture covers 2.2 s at irregular intervals, plus the final frame duration.
    config = PipelineConfig(camera=CameraConfig(mode="static"))
    pipeline = Pipeline(config, SyntheticDetector(), Baseline("constant_velocity", config.forecast))
    path = process_video(
        synthetic_video, tmp_path / "outputs", pipeline, {"fixture": "synthetic"}, True
    )
    meta = read_json(path / "run.json")
    assert meta["status"] == "finished"
    records = [
        FrameRecord.model_validate_json(line)
        for line in (path / "frames.jsonl").read_text().splitlines()
    ]
    assert len(records) == 45
    assert {t.track_id for record in records for t in record.tracks} == {1}
    assert len(records[-1].tracks[0].forecast.steps) == 10
    assert records[-1].tracks[0].forecast.uncertainty.status == "unavailable"
    assert records[-1].tracks[0].forecast.steps[0].dt_s == 0.2
    assert pq.read_table(path / "trajectories.parquet").num_rows == 45
    rendered = timestamps(path / "annotated.mp4")
    assert rendered == pytest.approx(timestamps(synthetic_video), abs=1 / 90000)
    replayed = path / "replay.mp4"
    replay = render_file(synthetic_video, path / "frames.jsonl", path / "run.json", replayed)
    assert replay["frames"] == len(records)
    assert (replay["width"], replay["height"]) == (160, 96)
    assert timestamps(replayed) == rendered


def test_causality_and_partial_run(tmp_path, synthetic_video):
    config = PipelineConfig(camera=CameraConfig(mode="static"))
    origin = list(Decoder(synthetic_video))[-1]
    a = Pipeline(config, SyntheticDetector(), Baseline("stationary", config.forecast))

    class ChangedFuture(SyntheticDetector):
        def detect(self, frame):
            return [] if frame.index == 44 else super().detect(frame)

    b = Pipeline(config, ChangedFuture(), Baseline("stationary", config.forecast))

    def prefix(pipeline, adversarial_future=False):
        result = None
        for frame in Decoder(synthetic_video):
            if frame.index == 44 and adversarial_future:
                frame.image[:] = np.roll(frame.image, 20, axis=1)
            record = pipeline.update(frame, "synthetic")
            if frame.index == 43:
                result = record.tracks[0].forecast
        return result

    original = prefix(a)
    assert original is not None
    assert original == prefix(b, True)

    class FailingDetector(SyntheticDetector):
        def detect(self, frame):
            if frame.index > 2:
                raise RuntimeError("synthetic decoder boundary failure")
            return super().detect(frame)

    with pytest.raises(RuntimeError, match="boundary failure"):
        process_video(
            synthetic_video,
            tmp_path / "failed",
            Pipeline(config, FailingDetector(), None),
            {},
            False,
        )
    run = next((tmp_path / "failed").iterdir())
    assert read_json(run / "run.json")["status"] == "failed"
    assert (run / "frames.jsonl.partial").exists()
    assert not (run / "frames.jsonl").exists()
    assert origin.index == 44


def test_no_detections_suppressed(tmp_path, synthetic_video):
    class Empty:
        def detect(self, frame):
            return []

    run = process_video(
        synthetic_video, tmp_path / "empty", Pipeline(PipelineConfig(), Empty(), None), {}, False
    )
    assert pq.read_table(run / "trajectories.parquet").num_rows == 0
    assert read_json(run / "summary.json")["track_count"] == 0
