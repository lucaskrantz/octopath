"""End-to-end review delivery and escalation using synthetic shapes only."""

import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from threading import Barrier

import cv2
import numpy as np
import pytest

from octopus import discovery
from octopus.harvest import HarvestQueue
from octopus.io import read_json
from octopus.sampling import run_segment
from octopus.types import VideoFrame
from octopus.video.encode import Encoder

FIXTURE = Path(__file__).parents[1] / "fixtures/discovery_shapes.py"


def reviewer(rule):
    return [sys.executable, str(FIXTURE), rule]


@pytest.fixture
def reel(tmp_path):
    path = tmp_path / "reel.mp4"
    # White flash background forces a 100 ms shot entirely between ticks.
    events = {2: "brief", 5: "occluded", 9: "graphic", 13: "lookalike", 19: "faint", 26: "clear"}
    times = [0, 5, 7, 8, *range(10, 130, 5)]
    with Encoder(path, 10) as encoder:
        for i, t in enumerate(times):
            kind = events.get(i)
            image = np.full((108, 192, 3), 150 if kind == "brief" else 35, np.uint8)
            color = (20, 30, 85 if kind == "faint" else 220)
            if kind == "lookalike":
                cv2.fillConvexPoly(image, np.array([[96, 12], [82, 90], [110, 90]]), color)
            elif kind:
                cv2.circle(image, (96, 47), 21, color, -1)
                for x in range(60, 140, 10):
                    cv2.line(image, (96, 54), (x, 78), color, 4)
                if kind == "occluded":
                    image[43:] = 35
                if kind == "graphic":
                    cv2.rectangle(image, (30, 22), (155, 74), (240, 240, 10), -1)
            encoder.push(VideoFrame(i, t, Fraction(1, 10), Fraction(1, 2), image), image)
    return path


def setup_queue(path, video):
    queue = HarvestQueue(path)
    queue.ingest(video)
    result = run_segment(queue, "sampler")
    return queue, read_json(Path(result["index"]))


def test_fixture_misses_and_disagreement(tmp_path, reel):
    labels = {}
    retained = {}
    for rule in ("sensitive", "strict"):
        queue, index = setup_queue(tmp_path / f"{rule}.db", reel)
        assert len(index["sheets"]) == 2
        for _ in index["sheets"]:
            discovery.review_one(queue, rule, reviewer(rule))
        rows = [j["evidence"] for j in queue.status()["jobs"] if j["stage"] == "discover"]
        labels[rule] = {}
        retained[rule] = set()
        for row in rows:
            assert row["reviewer"] == rule
            for span in row["spans"]:
                frame = row["frames"][span["first"]]
                labels[rule][frame] = span["label"]
                if span["route"] in {"candidate", "segment"}:
                    retained[rule].add(frame)
                if frame in (2, 26):
                    assert span["route"] == "candidate"
                if frame in (5, 9):
                    assert span["route"] == "segment"
        assert labels[rule][2] == "confirmed"
        assert labels[rule][5] == "uncertain"
        assert labels[rule][9] == "overlay_obscured"
        assert labels[rule][13] == "other_cephalopod"
        assert labels[rule][26] == "confirmed"
        assert set(labels[rule]) == set(range(28))
    # A miss discards a target instead of retaining it for closer inspection.
    positives = {2, 5, 9, 19, 26}
    misses = {k: positives - frames for k, frames in retained.items()}
    assert misses == {"sensitive": set(), "strict": {19}}
    assert {i for i in range(28) if labels["sensitive"][i] != labels["strict"][i]} == {19}


def test_parallel_interrupt_and_recovery(tmp_path, reel, monkeypatch):
    path = tmp_path / "jobs.db"
    queue, index = setup_queue(path, reel)
    barrier = Barrier(2)
    original = discovery._review

    def interrupt(task, command):
        barrier.wait(timeout=10)
        if command == ["interrupt"]:
            raise KeyboardInterrupt
        return original(task, command)

    with monkeypatch.context() as patch:
        patch.setattr(discovery, "_review", interrupt)
        with ThreadPoolExecutor(max_workers=2) as workers:
            lost = workers.submit(discovery.review_one, HarvestQueue(path), "one", ["interrupt"])
            other = workers.submit(
                discovery.review_one, HarvestQueue(path), "two", reviewer("sensitive")
            )
            with pytest.raises(KeyboardInterrupt):
                lost.result()
            assert other.result()["claimed"]
    assert discovery.review_one(queue, "retry", reviewer("sensitive"))["claimed"]
    assert discovery.review_one(queue, "retry", reviewer("sensitive")) == {"claimed": False}
    jobs = queue.status()["jobs"]
    sheets = [j for j in jobs if j["stage"] == "discover"]
    assert sorted(j["attempts"] for j in sheets) == [1, 2]
    assert {j["owner"] for j in sheets} == {"two", "retry"}
    spans = [s for j in sheets for s in j["evidence"]["spans"]]
    assert spans[0]["start_s"] == 0 and spans[-1]["end_s"] == index["end_s"]
    assert all(a["end_s"] == b["start_s"] for a, b in zip(spans, spans[1:]))
    assert [i for j in sheets for i in j["evidence"]["frames"]] == list(range(28))
    children = [s["child"] for s in spans if "child" in s]
    assert len(set(children)) == len(children) == 5
    assert set(children) == {j["id"] for j in jobs if j["state"] == "queued"}
    assert run_segment(queue, "dense")["claimed"]
    decision = discovery.review_one(queue, "dense-reader", reviewer("sensitive"))
    assert decision["spans"][0]["route"] == "native_review"
    assert queue.claim("native_review", "native") is not None


def test_malformed_reviews_never_publish(synthetic_video, tmp_path, monkeypatch):
    queue, _ = setup_queue(tmp_path / "jobs.db", synthetic_video)

    def bad_answer(task, command):
        return discovery.Review.model_validate(
            dict(
                job=task["job"],
                sheet_sha256=task["sheet_sha256"],
                spans=[
                    dict(first=0, last=0, label="probable", overlay=False, reason="partial arm")
                ],
            )
        )

    monkeypatch.setattr(discovery, "_review", bad_answer)
    with pytest.raises(ValueError, match="omitted"):
        discovery.review_one(queue, "partial")
    jobs = queue.status()["jobs"]
    assert len(jobs) == 2
    assert jobs[1]["evidence"] is None and jobs[1]["state"] == "queued"
    index = Path(jobs[0]["evidence"]["index"])
    image = index.parent / read_json(index)["sheets"][0]["file"]
    image.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="hash"):
        discovery.review_one(queue, "tamper")
    index.write_text("{}")
    with pytest.raises(ValueError, match="index hash"):
        discovery.review_one(queue, "index")
    assert queue.status()["counts"]["failed"] == 1


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"first": 1}, "cover each"),
        ({"last": 1}, "scene boundaries"),
        ({"reason": "  "}, "reason"),
        ({"label": "negative"}, "label"),
        ({"overlay": "false"}, "overlay"),
        ({"label": "overlay_obscured"}, "overlay=true"),
    ],
)
def test_review_contract(changes, error):
    task = {"job": "test", "sheet_sha256": "hash", "tiles": [{"scene": 0}, {"scene": 1}]}
    span = dict(first=0, last=0, label="uncertain", overlay=False, reason="occlusion")
    with pytest.raises(ValueError, match=error):
        review = discovery.Review.model_validate(
            dict(job="test", sheet_sha256="hash", spans=[span | changes])
        )
        discovery._decisions(task, review)


def test_cli_manual_review(synthetic_video, tmp_path, monkeypatch, capsys):
    import io
    import json

    from octopus.cli import dispatch, parser

    path = tmp_path / "queue.db"
    queue, index = setup_queue(path, synthetic_video)
    job = queue.status()["jobs"][1]["id"]
    page = index["sheets"][0]
    response = dict(
        job=job,
        sheet_sha256=page["sha256"],
        spans=[
            dict(
                first=0,
                last=len(page["tiles"]) - 1,
                label="non_field",
                overlay=False,
                reason="generated clip",
            )
        ],
    )
    args = parser().parse_args(["harvest", "discover", "--db", str(path), "--owner", "agent"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(response)))
    data, code = dispatch(args)
    assert code == 0 and data["job"] == job
    assert json.loads(capsys.readouterr().out)["job"] == job
    assert queue.status()["counts"] == dict(done=2, queued=0, failed=0, running=0)


def test_targeted_review_does_not_consume_other_work(tmp_path, reel):
    queue, _ = setup_queue(tmp_path / "jobs.db", reel)
    _, first, second = queue.status()["jobs"]
    result = discovery.review_one(queue, "target", reviewer("strict"), job_id=second["id"])
    assert result["job"] == second["id"]
    assert discovery.review_one(queue, "later", job_id=second["id"]) == {"claimed": False}
    assert queue.claim("discover", "fifo")["id"] == first["id"]


def test_pilot_rechecks_reconcile_with_initial_decisions():
    from octopus.io import fingerprint

    directory = Path(__file__).parents[2] / "tools/annotate/video-v1/verification"
    pilot = read_json(directory / "discovery-pilot.json")
    source = read_json(directory / "sampling.json")[0]
    ordinary = [row for row in pilot if row["hz"] == 2]
    dense = [row for row in pilot if row["hz"] == 5]
    assert [r["sheet"] for r in ordinary] == [0, 1]
    assert ordinary[0]["end_s"] == ordinary[1]["start_s"]
    expected = {}
    for row in pilot:
        assert row["source"] == source["sha256"]
        if row["hz"] == 2:
            assert row["index_sha256"] == source["index_sha256"]
        inputs = {
            k: row[k]
            for k in ("parent", "input_sha256", "index_sha256", "sheet", "start_s", "end_s")
        }
        assert fingerprint([row["source"], "discover", inputs]) == row["job"]
        cursor, time = 0, row["start_s"]
        for span in row["spans"]:
            assert (span["first"], span["start_s"]) == (cursor, time)
            assert span["end_s"] > time
            cursor, time = span["last"] + 1, span["end_s"]
            if span["route"] == "segment":
                assert row["hz"] == 2
                expected[span["child"]] = (span["start_s"], span["end_s"])
        assert (cursor, time) == (len(row["frames"]), row["end_s"])
    assert len(expected) == len(dense) == 4
    assert {row["parent"]: (row["start_s"], row["end_s"]) for row in dense} == expected
