from fractions import Fraction
from hashlib import sha256

import numpy as np
import pytest
from pydantic import ValidationError

from octopus.annotation import propagation as flow
from octopus.annotation.references import Exclusion, Selection
from octopus.datasets.manifest import Labels
from octopus.io import checksum, read_json, write_json
from octopus.types import VideoFrame


@pytest.fixture
def window(tmp_path, monkeypatch):
    texture = np.random.default_rng(42).integers(0, 256, (100, 140, 3), dtype=np.uint8)
    frames = [VideoFrame(i, i, Fraction(1, 24), None, texture.copy()) for i in range(4)]
    monkeypatch.setattr(flow, "Decoder", lambda _: frames)

    def build(overlays=()):
        (tmp_path / "clip.nut").write_bytes(b"fixture")
        rows = [
            dict(
                clip_frame=f.index,
                source_frame=10 + f.index,
                pixels_sha256=sha256(f.image.tobytes()).hexdigest(),
            )
            for f in frames
        ]
        common = dict(
            source="a" * 64, asset_id="fixture", asset_sha256=checksum(tmp_path / "clip.nut")
        )
        write_json(
            tmp_path / "map.json",
            dict(
                **common,
                frames=rows,
                overlays=overlays,
                scene=dict(first_frame=10, last_frame=9 + len(frames)),
            ),
        )
        selection = Selection(
            source=common["source"],
            map_sha256=checksum(tmp_path / "map.json"),
            frames=[10, 11, 9 + len(frames)],
            exclusions=[],
        )
        obj = dict(
            track_id=1, bbox_xyxy=[10, 10, 90, 90], visibility=1.0, occluded=False, truncated=False
        )
        inputs = tmp_path / "inputs.json"
        write_json(
            inputs,
            dict(
                version=1,
                **common,
                map_sha256=selection.map_sha256,
                endpoints=[dict(**rows[i], object=obj, iou=1.0) for i in (0, -1)],
            ),
        )
        return tmp_path, inputs, selection

    return frames, build


def test_only_drafts(window):
    _, build = window
    args = build()
    result = flow.propagate(*args)
    assert result == flow.propagate(*args)
    assert result["status"] == "draft" and result["corrections"] == []
    assert [r["clip_frame"] for r in result["proposals"]] == [1, 2]
    assert result["endpoint_iou"] == 1
    with pytest.raises(ValidationError):
        Labels.model_validate(result)


@pytest.mark.parametrize("reason", ["cut", "fade", "uncertain", "overlay"])
def test_exclusion_between_samples(window, reason):
    _, build = window
    args = build()
    args[-1].exclusions.append(Exclusion(first=12, last=12, reason=reason, evidence="manual"))
    with pytest.raises(ValueError, match=reason):
        flow.propagate(*args)


def test_cut_halts_before_new_shot(window):
    frames, build = window
    frames[2].image.fill(0)
    result = flow.propagate(*build())
    assert [r["clip_frame"] for r in result["proposals"]] == [1]
    assert result["corrections"] == [dict(clip_frame=2, reason="cut")]


def test_lost_and_overlay(window, monkeypatch):
    frames, build = window
    for frame in frames:
        frame.image.fill(0)
    assert flow.propagate(*build())["corrections"][0]["reason"] == "lost"
    monkeypatch.setattr(flow, "advance", lambda *args: ((25, 10, 105, 90), None))
    result = flow.propagate(*build([[100, 10, 110, 30]]))
    assert result["corrections"] == [dict(clip_frame=1, reason="graphic_overlap")]
    assert not result["proposals"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [({"occluded": True}, "occlusion"), ({"track_id": 2}, "identity_conflict")],
)
def test_conflicting_endpoints(window, change, reason):
    _, build = window
    args = build()
    data = read_json(args[1])
    data["endpoints"][1]["object"].update(change)
    write_json(args[1], data)
    result = flow.propagate(*args)
    assert result["corrections"] == [dict(clip_frame=3, reason=reason)]
    assert not result["proposals"]


def test_endpoint_drift_remains_flagged(window):
    _, build = window
    args = build()
    data = read_json(args[1])
    data["endpoints"][1]["object"]["bbox_xyxy"] = [50, 10, 130, 90]
    write_json(args[1], data)
    result = flow.propagate(*args)
    assert result["corrections"] == [dict(clip_frame=3, reason="identity_conflict")]
    assert result["proposals"][0]["bbox_xyxy"] == [23, 10, 103, 90]
    assert result["proposals"][0]["raw_xyxy"] == (10, 10, 90, 90)


def test_changed_input(window):
    _, build = window
    args = build()
    (args[0] / "clip.nut").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        flow.propagate(*args)


def test_jump(window, monkeypatch):
    frames, _ = window

    def move(src, dst, **kwargs):
        return np.array([[1.0, 0.0, 50.0], [0.0, 1.0, 0.0]]), np.ones(len(src))

    monkeypatch.setattr(flow.cv2, "estimateAffinePartial2D", move)
    image = flow.gray(frames[0].image)
    assert flow.advance(image, image, (10, 10, 90, 90), (140, 100)) == (None, "jump")


@pytest.mark.parametrize("slow", [False, True])
def test_unmarked_legacy_fade_stops_flow(window, monkeypatch, slow):
    frames, build = window
    levels = [32, 16, 0, 4, 8, 16, 32] if slow else [32, 16, 0, 16, 32]
    for i in range(len(frames), len(levels)):
        frames.append(VideoFrame(i, i, Fraction(1, 24), None, frames[0].image.copy()))
    for frame, level in zip(frames, levels, strict=True):
        frame.image.fill(0)
        if frame.index >= (4 if slow else 3):
            frame.image[:, 70:] = level
        else:
            frame.image[:, :70] = level
    # Even perfect apparent flow through black cannot authorize a crossing.
    monkeypatch.setattr(flow, "advance", lambda prev, cur, box, size: (box, None))
    result = flow.propagate(*build())
    assert result["corrections"] == [dict(clip_frame=5 if slow else 3, reason="fade")]
    assert all(row["clip_frame"] < 3 for row in result["proposals"])
    assert "endpoint_iou" not in result


def test_window_ending_during_fade_needs_review(window, monkeypatch):
    frames, build = window
    for frame, level in zip(frames, [16, 8, 0, 2], strict=True):
        frame.image.fill(level)
    monkeypatch.setattr(flow, "advance", lambda prev, cur, box, size: (box, None))
    result = flow.propagate(*build())
    assert result["corrections"] == [dict(clip_frame=3, reason="fade")]
    assert [row["clip_frame"] for row in result["proposals"]] == [1]
