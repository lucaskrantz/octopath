import hashlib
import runpy
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from octopus import sampling
from octopus.harvest import SEGMENT_DEFAULTS, SEGMENT_V1, HarvestQueue
from octopus.io import checksum, read_json
from octopus.types import VideoFrame
from octopus.video.decode import Decoder
from octopus.video.encode import Encoder


@pytest.fixture
def shots(tmp_path):
    path = tmp_path / "shots.mp4"
    # The white shot at 0.13–0.19s lies entirely between consecutive grid times.
    times = [0, 7, 13, 19, 40, 110, *range(147, 1350, 37)]
    with Encoder(path, 10) as encoder:
        for i, t in enumerate(times):
            value = 240 if i == 2 else 16
            image = np.full((96, 160, 3), value, np.uint8)
            encoder.push(VideoFrame(i, t, Fraction(1, 100), Fraction(1, 4), image), image)
    return path


def verify(index, path):
    manifest = read_json(index)
    frames = list(Decoder(path))
    sheets = manifest["sheets"]
    for intervals in (sheets, manifest["scenes"]):
        assert intervals[0]["start_s"] == manifest["start_s"]
        assert intervals[-1]["end_s"] == manifest["end_s"]
        for a, b in zip(intervals, intervals[1:]):
            assert a["end_s"] == b["start_s"]
    ticks = []
    for page in sheets:
        assert checksum(index.parent / page["file"]) == page["sha256"]
        assert cv2.imread(str(index.parent / page["file"])).shape == (1452, 1536, 3)
        for tile in page["tiles"]:
            f = frames[tile["frame"]]
            assert tile["pts"] == f.pts and Fraction(tile["time_base"]) == f.time_base
            assert tile["time_s"] == f.timestamp
            assert tile["pixels_sha256"] == hashlib.sha256(f.image.tobytes()).hexdigest()
            scene = manifest["scenes"][tile["scene"]]
            assert scene["first_frame"] <= f.index <= scene["last_frame"]
            if f.index in (scene["first_frame"], scene["last_frame"]):
                edge = tile["boundary"]
                assert checksum(index.parent / edge["file"]) == edge["sha256"]
            for tick in range(*tile["ticks"]):
                target = manifest["start_s"] + tick / manifest["settings"]["hz"]
                assert (
                    f.timestamp <= target < frames[f.index + 1].timestamp
                    if f.index + 1 < len(frames)
                    else f.timestamp <= target
                )
                ticks.append(tick)
    assert ticks == list(range(manifest["ticks"]))
    return manifest


def test_vfr_short_scene_and_repeatable_output(shots, tmp_path):
    db = HarvestQueue(tmp_path / "work.db")
    source = db.ingest(shots)["sha256"]
    result = sampling.run_segment(db, "worker")
    index = Path(result["index"])
    m = verify(index, shots)
    assert m["end_s"] == 13.56
    assert m["ticks"] == 28
    assert [s["start_s"] for s in m["scenes"]] == [0, 0.13, 0.19]
    assert [s["last_frame"] for s in m["scenes"]] == [1, 2, 38]
    assert len(m["sheets"][0]["tiles"]) == 24
    assert 0 < len(m["sheets"][-1]["tiles"]) < 24
    assert result["index_sha256"] == checksum(index)
    assert db.status()["counts"]["queued"] == len(m["sheets"])
    assert not sampling.run_segment(db, "worker")["claimed"]
    copy = tmp_path / "copy"
    sampling.sample(shots, source, SEGMENT_DEFAULTS, copy, lambda: None)
    assert {p.name: checksum(p) for p in index.parent.iterdir()} == {
        p.name: checksum(p) for p in copy.iterdir()
    }


def test_recheck(synthetic_video, tmp_path):
    db = HarvestQueue(tmp_path / "queue.db")
    source = db.ingest(synthetic_video)["sha256"]
    baseline = sampling.run_segment(db, "worker")
    job = sampling.recheck(db, source, 0.12, 1.22)
    assert job == sampling.recheck(db, source, 0.12, 1.22)
    result = sampling.run_segment(db, "worker")
    m = verify(Path(result["index"]), synthetic_video)
    assert m["input_sha256"] != baseline["input_sha256"]
    assert m["ticks"] == 6 and m["settings"]["hz"] == 5
    assert (m["start_s"], m["end_s"]) == (0.12, 1.22)
    with pytest.raises(ValueError):
        sampling.recheck(db, source, 1, 1)


def test_interrupted_handoff(shots, tmp_path, monkeypatch):
    path = tmp_path / "jobs.db"
    db = HarvestQueue(path)
    db.ingest(shots)
    original = sampling._save

    def interrupt(path, image):
        if path.name == "sheet-00002.jpg":
            raise KeyboardInterrupt
        return original(path, image)

    with monkeypatch.context() as patch:
        patch.setattr(sampling, "_save", interrupt)
        with pytest.raises(KeyboardInterrupt):
            sampling.run_segment(db, "worker")
    assert db.claim("discover", "reader") is None
    result = sampling.run_segment(HarvestQueue(path), "replacement")
    assert db.status()["jobs"][0]["attempts"] == 2
    for i in range(result["sheets"]):
        child = db.claim("discover", "reader")
        assert child["inputs"]["index_sha256"] == result["index_sha256"]
        assert child["inputs"]["sheet"] == i
    assert db.claim("discover", "reader") is None


def test_sustained_motion_and_low_contrast_cut(tmp_path, monkeypatch):
    # A steady 25-level change is above the absolute threshold but has no spike.
    # A 33-level jump after motion slows is a cut, even below 15% of full scale.
    levels = [20, 45, 70, 95, 105, 138, 148, 158]

    def frames(_path):
        for i, level in enumerate(levels):
            image = np.full((32, 48, 3), level, np.uint8)
            yield VideoFrame(i, i + 10, Fraction(1, 3), Fraction(1, 3), image)

    monkeypatch.setattr(sampling, "Decoder", frames)
    settings = dict(SEGMENT_DEFAULTS, hz=5, start_s=1 / 3, end_s=7 / 3)
    m = sampling.sample(tmp_path, "fixture", settings, tmp_path / "out", lambda: None)
    assert [s["first_frame"] for s in m["scenes"]] == [1, 5]
    assert m["ticks"] == 10
    assert m["sheets"][0]["tiles"][0]["pts"] == 11


def test_cli_legacy_job_and_recheck(synthetic_video, tmp_path, monkeypatch):
    from octopus.cli import dispatch, parser

    path = tmp_path / "queue.db"
    db = HarvestQueue(path)
    # Simulate the T-046 registry before settings were explicit.
    monkeypatch.setattr("octopus.harvest.SEGMENT_DEFAULTS", {})
    source = db.ingest(synthetic_video)
    monkeypatch.undo()
    assert db.ingest(synthetic_video) == source
    assert db.status()["counts"]["queued"] == 1

    def cli(*args):
        return dispatch(parser().parse_args(["harvest", *args, "--db", str(path)]))[0]

    assert cli("segment")["job"] == source["job"]
    follow = cli("recheck", "--source", source["sha256"], "--start", "0.1", "--end", "0.8")
    assert cli("segment")["job"] == follow["job"]
    assert cli("segment") == {"claimed": False}
    assert cli("status")["counts"]["done"] == 2


@pytest.mark.parametrize("case", ["fade", "slow", "dark", "occlusion", "exposure", "same_view"])
def test_fade_comparison(case, tmp_path, monkeypatch):
    # All changes are below the hard-cut threshold. The two views have equal means.
    left = np.zeros((54, 96, 3), np.uint8)
    left[:, :48] = 1
    right = 1 - left
    levels = [80, 64, 48, 32, 16, 0, 0, 0, 16, 32, 48, 64, 80]
    if case == "slow":
        levels[8:10] = [4, 8]
    if case == "dark":
        levels = [0] * len(levels)
    if case == "exposure":
        levels = [max(8, n) for n in levels]

    def frames(_path):
        for i, level in enumerate(levels):
            view = right if (i >= 8 and case == "fade") or (i >= 9 and case == "slow") else left
            image = view * level
            if case == "occlusion":
                image[:, :24] = 80
            yield VideoFrame(i, i, Fraction(1, 24), Fraction(1, 24), image)

    monkeypatch.setattr(sampling, "Decoder", frames)
    for version in (1, 2):
        settings = dict(SEGMENT_DEFAULTS, version=version)
        out = tmp_path / str(version)
        m = sampling.sample(tmp_path, "fixture", settings, out, lambda: None)
        assert m["ticks"] == 2
        if case in ("fade", "slow") and version == 2:
            boundary = 8 if case == "fade" else 10
            assert [s["first_frame"] for s in m["scenes"]] == [0, boundary]
            assert m["scenes"][0]["break_after"] == "fade"
            assert [t["frame"] for t in m["sheets"][0]["tiles"]] == [0, boundary - 1, boundary, 12]
        else:
            assert len(m["scenes"]) == 1


@pytest.mark.parametrize("legacy", [True, False])
def test_v1_evidence_survives_v2_ingest(shots, tmp_path, monkeypatch, legacy):
    db = HarvestQueue(tmp_path / "work.db")
    with monkeypatch.context() as patch:
        patch.setattr("octopus.harvest.SEGMENT_DEFAULTS", {} if legacy else SEGMENT_V1)
        old = db.ingest(shots)
    original = sampling.run_segment(db, "worker")
    index = Path(original["index"])
    assert read_json(index)["settings"]["version"] == 1
    audit = Path(__file__).resolve().parents[2] / "tools/annotate/video-v1/verify_sampling.py"
    verify = runpy.run_path(str(audit))["verify"]
    source = {"media_sha256": old["sha256"], "source_id": "fixture"}
    report = verify(db, db.status()["jobs"], source, [])
    assert report["index_sha256"] == original["index_sha256"]
    if legacy:
        db.enqueue(old["sha256"], "segment", SEGMENT_DEFAULTS)
    else:
        assert db.ingest(shots)["job"] != old["job"]
    new = sampling.run_segment(db, "worker")
    assert new["input_sha256"] != original["input_sha256"]
    assert checksum(index) == original["index_sha256"]
    report = verify(db, db.status()["jobs"], source, [])
    assert report["index_sha256"] == original["index_sha256"]


def test_continuity_replay_includes_pre_window_fade_history():
    def frames(levels):
        for i, level in enumerate(levels):
            image = np.full((32, 48, 3), level, np.uint8)
            yield VideoFrame(i, i, Fraction(1, 24), Fraction(1, 24), image)

    with pytest.raises(ValueError, match="fade"):
        list(sampling.continuous_frames(frames([16, 8, 0, 2, 4, 8]), 3, 5))
    with pytest.raises(ValueError, match="cut"):
        list(sampling.continuous_frames(frames([16, 16, 128, 128]), 1, 3))
    assert len(list(sampling.continuous_frames(frames([16, 16, 128, 128]), 2, 3))) == 4
