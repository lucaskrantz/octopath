"""Protect the comparison helpers behind the hard-clip seed-variance report."""

from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/annotate/field-v1")
    )
    return import_module("ablate_seed_variance")


def test_spread_reports_each_end_and_the_range(study):
    entry = study.spread([10, 68, 50])

    assert entry == {
        "values": [10, 68, 50],
        "minimum": 10,
        "median": 50,
        "maximum": 68,
        "range": 58,
    }


def test_checkpoint_identity_separates_weights_from_run_paths(study, tmp_path):
    torch = pytest.importorskip("torch")

    def write(name, weight, project):
        checkpoint = {
            "model": {"layer.weight": torch.full((2,), weight)},
            "ema": {"layer.weight": torch.full((2,), weight)},
            "loss": 1.5,
            "config": {"project": project},
        }
        path = tmp_path / f"{name}.pt"
        torch.save(checkpoint, path)
        return path

    same_weights = study.checkpoint_identity(
        write("reference", 1.0, "/runs/first"), write("candidate", 1.0, "/runs/second")
    )

    assert same_weights["weights_identical"] is True
    assert same_weights["file_sha256_identical"] is False
    assert same_weights["weight_groups"]["model"]["differing_tensors"] == 0
    assert set(same_weights["differing_fields"]) == {
        "config.project",
        "config.project_candidate",
    }

    moved_weights = study.checkpoint_identity(
        write("same_path_a", 1.0, "/runs/first"), write("same_path_b", 2.0, "/runs/first")
    )

    assert moved_weights["weights_identical"] is False
    assert moved_weights["weight_groups"]["model"]["differing_tensors"] == 1
    assert moved_weights["differing_fields"] == {}
