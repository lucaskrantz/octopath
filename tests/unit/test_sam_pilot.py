"""Protect the held-out boundary measurement when the review route resets SAM."""

from importlib import import_module
from pathlib import Path

import pytest


def test_boundary_uses_incoming_mask_before_reviewed_reset(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/annotate"))
    pilot = import_module("sam_pilot")

    class Predictor:
        def reset_state(self, state):
            state.clear()

        def add_new_points_or_box(self, state, *, frame_idx, obj_id, box):
            state[frame_idx] = box

        def propagate_in_video(self, state, *, start_frame_idx, max_frame_num_to_track):
            mask = torch.zeros((1, 1, 12, 12))
            x1, y1, x2, y2 = state[start_frame_idx]
            mask[0, 0, y1:y2, x1:x2] = 1
            for index in range(start_frame_idx, start_frame_idx + max_frame_num_to_track + 1):
                yield index, [1], mask

    first = [1, 2, 4, 6]
    next_box = [6, 4, 10, 8]
    anchors = {
        0: {"status": "visible", "box": first},
        2: {"status": "visible", "box": next_box},
        4: {"status": "no_visible_octopus", "box": None},
    }
    rows = [{"index": n, "timestamp_s": n / 30, "frozen": True} for n in range(6)]
    prompts, results = pilot.propagate(Predictor(), {}, rows, anchors, {})
    assert [prompt["index"] for prompt in prompts] == [0, 2, 4]
    assert 0 not in results
    assert results[2]["box"] == first
    assert results[2]["segment_anchor"] == 0
    assert results[3]["box"] == results[4]["box"] == next_box
    assert results[5]["box"] is None
