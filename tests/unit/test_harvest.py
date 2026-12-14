import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from octopus.cli import main
from octopus.harvest import HarvestQueue
from octopus.io import checksum


def test_cli_reopens_registry_and_deduplicates(synthetic_video, tmp_path, monkeypatch, capsys):
    db = tmp_path / "queue.sqlite3"

    def run(*args, expected=0):
        monkeypatch.setattr(sys, "argv", ["octopus", "harvest", *args, "--db", str(db)])
        assert main() == expected
        captured = capsys.readouterr()
        if expected:
            assert captured.err.startswith("octopus:")
            return None
        return json.loads(captured.out)

    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"invalid")
    run("ingest", "--source", str(bad), expected=1)
    assert run("status")["sources"] == []
    url = "https://example.org/source"
    first = run("ingest", "--source", str(synthetic_video), "--url", url)
    assert first["sha256"] == checksum(synthetic_video)
    assert first["metadata"]["width"] == 160
    assert run("ingest", "--source", str(synthetic_video)) == first
    copy = shutil.copyfile(synthetic_video, tmp_path / "copy.mp4")
    assert run("ingest", "--source", str(copy)) == first
    state = run("status")
    assert state["counts"] == {"queued": 1, "running": 0, "done": 0, "failed": 0}
    assert state["jobs"][0]["id"] == first["job"]
    assert state["jobs"][0]["stage"] == "segment"
    (source,) = state["sources"]
    assert source["url"] == url
    assert source["path"] == str(synthetic_video.resolve())
    assert HarvestQueue(db).source_path(first["sha256"]) == synthetic_video.resolve()
    with synthetic_video.open("ab") as stream:
        stream.write(b"changed")
    run("ingest", "--source", str(synthetic_video), expected=1)
    with pytest.raises(ValueError, match="media changed"):
        HarvestQueue(db).source_path(first["sha256"])
    assert run("status") == state


def test_exclusive_claim_and_durable_evidence(synthetic_video, tmp_path):
    db = tmp_path / "jobs.db"
    job = HarvestQueue(db).ingest(synthetic_video)["job"]
    barrier = Barrier(4)

    def compete(worker):
        queue = HarvestQueue(db)
        barrier.wait(timeout=10)
        return queue.claim("segment", str(worker))

    with ThreadPoolExecutor(max_workers=4) as workers:
        claims = list(workers.map(compete, range(4)))
    (winner,) = [claim for claim in claims if claim]
    queue = HarvestQueue(db)
    assert winner["id"] == job
    assert "lease" not in queue.status()["jobs"][0]
    with pytest.raises(ValueError, match="evidence"):
        queue.complete(job, winner["lease"], {})
    evidence = {"manifest": "cuts.json", "cuts": [0, 10]}
    queue.complete(job, winner["lease"], evidence)
    with pytest.raises(ValueError, match="lease"):
        queue.fail(job, winner["lease"], "late error")
    reopened = HarvestQueue(db)
    assert reopened.ingest(synthetic_video)["job"] == job
    assert reopened.claim("segment", "next") is None
    (row,) = reopened.status()["jobs"]
    assert row["state"] == "done"
    assert row["evidence"] == evidence


def test_lease_fencing_and_crash_limit(synthetic_video, tmp_path):
    now = 100
    path = tmp_path / "jobs.db"
    queue = HarvestQueue(path, clock=lambda: now)
    job = queue.ingest(synthetic_video)["job"]
    first = queue.claim("segment", "worker", 10)
    now = 105
    queue.renew(job, first["lease"], 10)
    now = 110
    assert queue.claim("segment", "other") is None
    now = 115
    with pytest.raises(ValueError, match="lease"):
        queue.renew(job, first["lease"])
    restarted = HarvestQueue(path, clock=lambda: now)
    second = restarted.claim("segment", "worker", 10)
    assert second["attempt"] == 2
    assert second["lease"] != first["lease"]
    with pytest.raises(ValueError, match="lease"):
        queue.complete(job, first["lease"], {"stale": True})
    now = 125
    assert restarted.claim("segment", "third", 10)["attempt"] == 3
    now = 135
    assert not restarted.claim("segment", "fourth")
    (row,) = queue.status()["jobs"]
    assert row["state"] == "failed"
    assert row["error"] == "lease expired"


def test_job_identity_and_bounded_retries(synthetic_video, tmp_path):
    queue = HarvestQueue(tmp_path / "queue.db")
    source = queue.ingest(synthetic_video)["sha256"]
    inputs = {"start": 2, "end": 4}
    job = queue.enqueue(source, "discover", inputs, max_attempts=2)
    assert job == queue.enqueue(source, "discover", {"end": 4, "start": 2})
    assert job != queue.enqueue(source, "review", inputs)
    assert job != queue.enqueue(source, "review", {"start": 3})
    for attempt in (1, 2):
        claim = queue.claim("discover", "worker")
        assert claim["attempt"] == attempt
        assert claim["inputs"] == inputs
        queue.fail(job, claim["lease"], "unable to decode")
    assert queue.claim("discover", "worker") is None
    assert queue.status()["counts"]["failed"] == 1
    assert queue.claim("review", "another") is not None


def test_children_and_evidence_commit_together(synthetic_video, tmp_path):
    queue = HarvestQueue(tmp_path / "jobs.db")
    job = queue.ingest(synthetic_video)["job"]
    claim = queue.claim("segment", "segmenter")
    child = ("discover", {"sheet": 1})
    evidence = {"manifest": "cuts.json"}
    with pytest.raises(ValueError, match="stage"):
        queue.complete(job, claim["lease"], evidence, children=(child, ("", {})))
    assert queue.claim("discover", "reader") is None
    assert queue.status()["counts"]["running"] == 1
    queue.complete(job, claim["lease"], evidence, children=(child, child))
    assert queue.claim("discover", "reader")["inputs"] == {"sheet": 1}
    assert queue.claim("discover", "reader2") is None
    assert queue.status()["counts"]["done"] == 1
