# Documentary source registry and work queue

Use a local SQLite file shared by workers on one host. The default is
`artifacts/harvest.sqlite3` relative to the current directory. For several
worktrees, pass the same absolute path to each command.

```bash
db="$HOME/workspace/harvest/queue.sqlite3"
uv run --no-sync octopus harvest ingest --source episode.mp4 --url "$SOURCE_URL" --db "$db"
uv run --no-sync octopus harvest status --db "$db"
```

The optional URL records provenance. Ingest reads local files only. It probes
metadata, decodes the first timestamped frame, hashes the file, and commits the
source and its `segment` job in one transaction. Repeating the operation keeps
the first path and first supplied URL for those bytes, including after completion.
Keep that file available. Restore modified files and give new versions distinct
paths. Registration makes no judgment about permissions or training suitability.

Status returns JSON with sources, counts and jobs. A queued job waits for a
worker. [T-047](../tickets/T-047-harvest-sampling.md) implements segmentation.
Database creation and lease expiry happen on demand. No daemon is required.

## Worker contract

Use [HarvestQueue](../src/octopus/harvest.py) from a worker on the database host.
Claim returns a dictionary or `None` if no job for that stage is ready.

```python
from pathlib import Path
from octopus.harvest import HarvestQueue

queue = HarvestQueue(Path.home() / "workspace/harvest/queue.sqlite3")
job = queue.claim("segment", "worker-1", seconds=300)
if job:
    key = job["id"], job["lease"]
    path = queue.source_path(job["source"])  # verify bytes before processing
```

- Renew with `queue.renew(*key, seconds=300)` before expiry, including during long
  decodes. Expired claims and explicit failures consume an attempt. The third
  unsuccessful segmentation attempt leaves a failed job with an error.
- Report failure with `queue.fail(*key, reason)`. An invalid or expired lease
  raises ValueError. Discard that attempt's output.
- Write immutable artifacts under an attempt-specific path before calling
  `queue.complete(*key, evidence, children=(("discover", inputs),))`. The queue
  commits evidence and child jobs together. Store paths and digests in evidence.
  Queue transactions cannot roll back filesystem writes.
- Use `queue.enqueue(source_sha256, stage, inputs, max_attempts=3)` for independent
  work. Job identity includes the source hash, stage and JSON inputs. Include
  interval boundaries, settings and method version when they affect results.
  An identical request returns the existing job, retaining its original attempt
  limit and state. Execution can repeat after crashes. Only a current lease can
  publish results. Inspect failed jobs before intentionally enqueueing revised inputs.

## Verification on 2026-12-14

The generated 160×96 H.264 smoke clip produced job `5da6cc03…` twice, with one
queued job after reopening. [Tests](../tests/unit/test_harvest.py) exercised four
concurrent claimants, deadlines, retry limits, stale writes and atomic handoff.

On the Linux dev host, the two 1080p files matched the [T-041 source
hashes](../tools/annotate/video-v1/review.json). The shared database above
contained two queued segmentation jobs and no active claims.

| Source | Duration (s) | SHA-256 prefix | Job prefix |
| --- | ---: | --- | --- |
| Social Life | 2584.457 | e2968ee7862a | b9b874b2568b |
| Inside the Brain | 2549.922 | 09e776e19c42 | 274ced222976 |

### macOS startup warning

On Apple M3 the smoke commands and `octopus --help` on the pre-ticket main
revision `94a2f13` printed duplicate Objective-C class warnings for AVFFrameReceiver
and AVFAudioReceiver from PyAV libavdevice.62 and OpenCV libavdevice.61 on stderr.
JSON output and decoding succeeded. [T-054](../tickets/T-054-macos-video-libraries.md)
tracks the conflicting libraries.
