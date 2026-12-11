"""Protect the schedule and spread helpers behind the overlay-free seed-variance report."""

from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/annotate/field-v1")
    )
    return import_module("ablate_overlay_free_seed_variance")


def test_every_fit_carries_the_declared_optimizer_update_budget(study):
    plan = study.fits()
    for name, spec in plan.items():
        assert spec["minibatches"] * spec["epochs"] == spec["updates"], name
    matched = {name for name, spec in plan.items() if spec["role"] != "equal-schedule-supplement"}
    assert {plan[name]["updates"] for name in matched} == {study.MATCHED_UPDATES}
    assert study.MATCHED_UPDATES == 270
    equal = {name for name, spec in plan.items() if spec["role"] == "equal-schedule-supplement"}
    assert {plan[name]["updates"] for name in equal} == {study.EQUAL_UPDATES}
    assert study.EQUAL_UPDATES == 540


def test_every_seed_fits_a_control_and_a_supplement_at_the_matched_budget(study):
    plan = study.fits()
    assert len(study.STUDY_SEEDS) >= 3
    assert len(plan) == 3 * len(study.STUDY_SEEDS)
    for seed in study.STUDY_SEEDS:
        control = plan[study.fit_name(study.CONTROL, seed)]
        supplement = plan[study.fit_name(study.SUPPLEMENT, seed)]
        equal = plan[study.equal_fit_name(seed)]
        assert control["arm"] == study.CONTROL
        assert control["cohort"] is None
        assert (control["epochs"], control["minibatches"]) == (30, study.CONTROL_MINIBATCHES)
        assert supplement["arm"] == study.SUPPLEMENT
        assert supplement["cohort"] == study.COHORT_NAME
        assert (supplement["epochs"], supplement["minibatches"]) == (
            15,
            study.MATCHED_MINIBATCHES,
        )
        assert equal["role"] == "equal-schedule-supplement"
        assert equal["epochs"] == control["epochs"]
        assert equal["minibatches"] == supplement["minibatches"]
        assert {control["seed"], supplement["seed"], equal["seed"]} == {seed}


def test_the_equal_schedule_arm_keeps_the_control_schedule_not_its_budget(study):
    plan = study.fits()
    control = plan[study.fit_name(study.CONTROL, study.STUDY_SEEDS[0])]
    equal = plan[study.equal_fit_name(study.STUDY_SEEDS[0])]
    assert equal["epochs"] == control["epochs"]
    assert equal["updates"] == 2 * control["updates"]


def test_spread_reports_each_end_and_the_range(study):
    assert study.spread([9, 16, 33]) == {
        "values": [9, 16, 33],
        "defined_values": 3,
        "minimum": 9,
        "median": 16,
        "maximum": 33,
        "range": 24,
    }


def test_spread_ignores_undefined_values(study):
    assert study.spread([0.5, None, 0.25])["defined_values"] == 2
    assert study.spread([0.5, None, 0.25])["median"] == 0.375
    assert study.spread([None, None, None]) == {
        "values": [None, None, None],
        "defined_values": 0,
        "minimum": None,
        "median": None,
        "maximum": None,
        "range": None,
    }


def test_scalar_delta_is_the_supplement_minus_the_control(study):
    control = {"true_positives@0.50": 110, "precision@0.10": 0.4153, "recall@0.05": None}
    supplement = {"true_positives@0.50": 101, "precision@0.10": 0.3008, "recall@0.05": 0.5}

    delta = study.scalar_delta(control, supplement)

    assert delta["true_positives@0.50"] == -9
    assert delta["precision@0.10"] == pytest.approx(-0.1145)
    assert delta["recall@0.05"] is None


def test_trajectory_summary_keeps_the_epoch_order(study):
    trajectory = {
        "2": {"train_loss": 5.5, "map50": 0.4, "map50_95": 0.3, "precision": 0.4, "recall": 0.4},
        "1": {"train_loss": 5.6, "map50": 0.3, "map50_95": 0.2, "precision": 0.3, "recall": 0.4},
    }

    summary = study.trajectory_summary(trajectory)

    assert summary["epochs"] == 2
    assert summary["first_epoch"]["train_loss"] == 5.6
    assert summary["last_epoch"]["train_loss"] == 5.5
    assert summary["train_loss"] == [5.6, 5.5]
    assert summary["map50"] == [0.3, 0.4]
