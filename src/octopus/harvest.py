"""One-host, persistent work queue for video discovery and review."""

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from octopus.io import checksum, fingerprint
from octopus.video.decode import Decoder

SEGMENT_V1 = {"version": 1, "hz": 2, "threshold": 0.08}
SEGMENT_DEFAULTS = {**SEGMENT_V1, "version": 2}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    sha256 TEXT PRIMARY KEY, path TEXT UNIQUE NOT NULL, url TEXT,
    metadata TEXT NOT NULL, registered_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES sources(sha256),
    stage TEXT NOT NULL, inputs TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL,
    owner TEXT, lease TEXT, expires_at REAL, evidence TEXT, error TEXT
);
CREATE INDEX IF NOT EXISTS pending ON jobs(stage, state);
CREATE INDEX IF NOT EXISTS expiry ON jobs(expires_at) WHERE state='running';
"""


def _enqueue(
    db: sqlite3.Connection, source: str, stage: str, inputs: dict, max_attempts: int
) -> str:
    if not stage.strip() or type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("a stage and positive attempt limit are required")
    job = fingerprint([source, stage, inputs])
    db.execute(
        """INSERT INTO jobs(id, source, stage, inputs, max_attempts)
           VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING""",
        (job, source, stage, json.dumps(inputs, allow_nan=False), max_attempts),
    )
    return job


class HarvestQueue:
    def __init__(self, path: Path, *, clock: Callable[[], float] = time.time):
        self.path = path.resolve()
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        # Serialize claim and expiry decisions. Never hold the lock during media I/O.
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """UPDATE jobs SET state=CASE WHEN attempts < max_attempts
                   THEN 'queued' ELSE 'failed' END, error='lease expired',
                   lease=NULL, expires_at=NULL WHERE state='running' AND expires_at <= ?""",
                (self.clock(),),
            )
            yield db

    def ingest(self, path: Path, url: str | None = None) -> dict:
        path = path.resolve(strict=True)
        if not path.is_file():
            raise ValueError("expected a local video file")
        before = path.stat()
        decoder = Decoder(path)
        metadata = decoder.metadata()
        with closing(decoder.__iter__()) as frames:
            next(frames)  # Reject headers without a decodable, timestamped frame.
        digest = checksum(path)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("source changed during ingestion")
        with self._transaction() as db:
            existing = db.execute(
                "SELECT sha256 FROM sources WHERE path=?", (str(path),)
            ).fetchone()
            if existing and existing["sha256"] != digest:
                raise ValueError(
                    "registered path changed; restore it and use a new path for new media"
                )
            db.execute(
                """INSERT INTO sources VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(sha256) DO UPDATE SET url=coalesce(sources.url, excluded.url)""",
                (digest, str(path), url, json.dumps(metadata, allow_nan=False), self.clock()),
            )
            # T-046 registered the original default segment jobs with empty inputs.
            legacy = fingerprint([digest, "segment", {}])
            if db.execute("SELECT 1 FROM jobs WHERE id=?", (legacy,)).fetchone():
                job = legacy
            else:
                job = _enqueue(db, digest, "segment", SEGMENT_DEFAULTS, 3)
            return {"sha256": digest, "job": job, "metadata": metadata}

    def source_path(self, source: str) -> Path:
        with self._transaction() as db:
            row = db.execute("SELECT path FROM sources WHERE sha256=?", (source,)).fetchone()
        if not row:
            raise ValueError("unknown source")
        path = Path(row["path"])
        if checksum(path) != source:
            raise ValueError("registered media changed")
        return path

    def completed_origin(self, job: str) -> tuple[str, str]:
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            row = db.execute(
                "SELECT source, stage FROM jobs WHERE id=? AND state='done'", (job,)
            ).fetchone()
        if row is None:
            raise ValueError("expected completed job")
        return row[0], row[1]

    def completed(self, job: str, source: str, stage: str) -> dict:
        """Read a verified parent's evidence without loading the entire queue."""
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            row = db.execute(
                """SELECT evidence FROM jobs WHERE id=? AND source=?
                   AND stage=? AND state='done'""",
                (job, source, stage),
            ).fetchone()
        if row is None:
            raise ValueError(f"missing completed {stage} job for this source")
        return json.loads(row[0])

    def enqueue(self, source: str, stage: str, inputs: dict, *, max_attempts: int = 3) -> str:
        with self._transaction() as db:
            return _enqueue(db, source, stage, inputs, max_attempts)

    def claim(
        self, stage: str, owner: str, seconds: int = 300, *, job_id: str | None = None
    ) -> dict | None:
        if not owner.strip() or type(seconds) is not int or seconds <= 0:
            raise ValueError("worker and positive lease duration required")
        with self._transaction() as db:
            row = db.execute(
                """SELECT * FROM jobs WHERE stage=? AND state='queued'
                   AND (? IS NULL OR id=?) ORDER BY rowid LIMIT 1""",
                (stage, job_id, job_id),
            ).fetchone()
            if row is None:
                return None
            lease = uuid4().hex
            expires = self.clock() + seconds
            db.execute(
                """UPDATE jobs SET state='running', owner=?, lease=?, expires_at=?,
                   attempts=attempts+1 WHERE id=?""",
                (owner, lease, expires, row["id"]),
            )
            return {
                "id": row["id"],
                "source": row["source"],
                "inputs": json.loads(row["inputs"]),
                "lease": lease,
                "expires_at": expires,
                "attempt": row["attempts"] + 1,
            }

    @contextmanager
    def _leased(self, job: str, lease: str) -> Iterator[tuple[sqlite3.Connection, str]]:
        with self._transaction() as db:
            row = db.execute(
                """SELECT source FROM jobs WHERE id=? AND lease=?
                   AND state='running' AND expires_at>?""",
                (job, lease, self.clock()),
            ).fetchone()
            if row is None:
                raise ValueError("invalid or expired lease")
            yield db, row["source"]

    def renew(self, job: str, lease: str, seconds: int = 300) -> None:
        if type(seconds) is not int or seconds <= 0:
            raise ValueError("positive lease duration required")
        with self._leased(job, lease) as (db, _):
            db.execute(
                "UPDATE jobs SET expires_at=max(expires_at, ?) WHERE id=?",
                (self.clock() + seconds, job),
            )

    def complete(
        self,
        job: str,
        lease: str,
        evidence: dict,
        *,
        children: tuple[tuple[str, dict], ...] = (),
        independent_of: str | None = None,
    ) -> None:
        """Commit evidence and release downstream jobs together, or roll back both."""
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("completion requires evidence")
        with self._leased(job, lease) as (db, source):
            if (
                independent_of
                and db.execute(
                    """SELECT 1 FROM jobs WHERE id=? AND state='done'
                   AND owner=(SELECT owner FROM jobs WHERE id=?)""",
                    (independent_of, job),
                ).fetchone()
            ):
                raise ValueError("review requires a different owner")
            db.execute(
                """UPDATE jobs SET state='done', evidence=?, error=NULL,
                   lease=NULL, expires_at=NULL WHERE id=?""",
                (json.dumps(evidence, allow_nan=False), job),
            )
            for stage, inputs in children:
                _enqueue(db, source, stage, inputs, 3)

    def fail(self, job: str, lease: str, reason: str) -> None:
        if not reason.strip():
            raise ValueError("failure requires a reason")
        with self._leased(job, lease) as (db, _):
            db.execute(
                """UPDATE jobs SET state=CASE WHEN attempts < max_attempts THEN 'queued'
                   ELSE 'failed' END, error=?, lease=NULL, expires_at=NULL WHERE id=?""",
                (reason, job),
            )

    def status(self) -> dict:
        with self._transaction() as db:
            sources = [dict(row) for row in db.execute("SELECT * FROM sources ORDER BY rowid")]
            jobs = [
                dict(row)
                for row in db.execute(
                    """SELECT id, source, stage, inputs, state, attempts, max_attempts,
                   owner, expires_at, evidence, error FROM jobs ORDER BY rowid"""
                )
            ]
        counts = {"queued": 0, "running": 0, "done": 0, "failed": 0}
        for source in sources:
            source["metadata"] = json.loads(source["metadata"])
        for job in jobs:
            counts[job["state"]] += 1
            job["inputs"] = json.loads(job["inputs"])
            if job["evidence"]:
                job["evidence"] = json.loads(job["evidence"])
        return {"sources": sources, "counts": counts, "jobs": jobs}
