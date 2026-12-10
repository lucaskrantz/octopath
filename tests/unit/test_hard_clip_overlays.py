"""Protect the overlay paint rule that rebuilds the T-018 hard-clip cohort."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def overlays(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/annotate/field-v1")
    )
    return import_module("ablate_hard_clip_overlays")


def test_donor_rect_mirrors_the_band_beyond_each_edge(overlays):
    assert overlays.donor_rect([10, 20, 30, 26], "below") == [10, 26, 30, 32]
    assert overlays.donor_rect([10, 20, 30, 26], "above") == [10, 14, 30, 20]
    with pytest.raises(ValueError):
        overlays.donor_rect([10, 20, 30, 26], "left")


def test_paint_mirrors_the_band_and_leaves_the_rest_alone(overlays):
    image = np.zeros((12, 6, 3), dtype=np.uint8)
    image[6:9] = 40  # the band below the rectangle
    image[6, :, 0] = [1, 2, 3, 4, 5, 6]
    overlays.paint(image, [{"name": "logo", "rect_xyxy": [0, 3, 6, 6], "fill_from": "below"}])
    marked = [[value, 40, 40] for value in (1, 2, 3, 4, 5, 6)]
    # Rows 8, 7 and 6 mirror upward, so the painted block ends flush against the band it reads.
    assert image[3].tolist() == [[40, 40, 40]] * 6
    assert image[4].tolist() == [[40, 40, 40]] * 6
    assert image[5].tolist() == marked
    assert image[6].tolist() == marked
    assert not image[9:].any()


def test_paint_rejects_a_rectangle_or_fill_band_outside_the_frame(overlays):
    image = np.zeros((12, 6, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="rectangle outside"):
        overlays.paint(image, [{"name": "logo", "rect_xyxy": [4, 3, 9, 6], "fill_from": "below"}])
    with pytest.raises(ValueError, match="fill band outside"):
        overlays.paint(image, [{"name": "logo", "rect_xyxy": [0, 3, 6, 9], "fill_from": "below"}])


@pytest.mark.parametrize(
    ("boxes", "rect", "fill_from", "message"),
    [
        ([[2, 4, 5, 8]], [0, 4, 6, 10], "above", "covers a labelled box"),
        ([[2, 12, 5, 16]], [0, 8, 6, 12], "below", "reads a labelled box"),
    ],
)
def test_check_overlays_rejects_a_label_near_the_paint(overlays, boxes, rect, fill_from, message):
    entry = {
        "asset_id": "synthetic",
        "boxes_xyxy": boxes,
        "overlays": [{"name": "logo", "rect_xyxy": rect, "fill_from": fill_from}],
    }
    with pytest.raises(ValueError, match=message):
        overlays.check_overlays(entry)


def test_check_overlays_rejects_a_fill_that_reads_a_later_rectangle(overlays):
    entry = {
        "asset_id": "synthetic",
        "boxes_xyxy": [],
        "overlays": [
            {"name": "logo", "rect_xyxy": [0, 10, 6, 16], "fill_from": "below"},
            {"name": "caption", "rect_xyxy": [0, 18, 6, 24], "fill_from": "above"},
        ],
    }
    with pytest.raises(ValueError, match="reads the later overlay"):
        overlays.check_overlays(entry)


def test_check_overlays_accepts_the_recorded_geometry(overlays):
    entry = {
        "asset_id": "synthetic",
        "boxes_xyxy": [[100, 100, 200, 200]],
        "overlays": [
            {"name": "logo", "rect_xyxy": [0, 0, 60, 20], "fill_from": "below"},
            {"name": "caption", "rect_xyxy": [0, 400, 600, 440], "fill_from": "above"},
        ],
    }
    overlays.check_overlays(entry)
