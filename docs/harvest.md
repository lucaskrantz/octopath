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

## Generate discovery sheets

Run one segmentation job per invocation on the host that owns the media. Use the same
database path for all operations. A worker returns JSON with the published index path
and digest, or `{"claimed": false}` when there is no segmentation work.

```bash
uv run --no-sync octopus harvest segment --db "$db" --owner sampler-1
uv run --no-sync octopus harvest status --db "$db"
```

For a closer look, copy the source SHA-256 from status. Rechecks use source-relative
seconds, include the start and exclude the end. Use an end within the media duration.

```bash
uv run --no-sync octopus harvest recheck --db "$db" --source "$sha256" --start 30 --end 35
uv run --no-sync octopus harvest segment --db "$db" --owner sampler-1
```

A recheck joins the same first-in, first-out queue as full-source runs. The sampler
decodes from the beginning to preserve exact frame numbers, so rechecks late in long
videos cost more. The worker renews its lease during decoding. After interruption,
rerun the command. A hard crash requires lease expiry first. An unfinished source
restarts from frame zero in a fresh attempt directory. Previously completed jobs stay
complete. Only the winning attempt publishes review work.

### Sampling and scene boundaries

The [sampler](../src/octopus/sampling.py) uses a half-second grid for discovery and
a 0.2-second grid for rechecks. Each tick selects the frame displayed then, using
presentation timestamps relative to the first frame. Consecutive ticks on a held
frame share a tile. The last frame uses its encoded duration or the preceding gap.
A single frame with no known duration fails explicitly.

Version 1 compares consecutive 96×54 BGR thumbnails. Its score is mean absolute
channel difference divided by 255, minus the smaller of the two neighboring
differences. Missing neighbors count as zero. A score of at least 0.08 starts a
new scene. This favors abrupt changes over sustained movement and keeps both
edges of a one-frame shot. Gradual edits can be missed and abrupt camera motion
can resemble a cut. Reviewers should inspect transitions even within one scene ID.

Version 2 is the default for new jobs. It retains the v1 cut rule and adds
a [fade check](../src/octopus/video/fades.py) on every native frame, including
the prefix before a dense interval. On a 0–255 scale it looks for at least
two drops in mean channel level of 0.5 or more without a comparable rise,
reaching black (mean ≤1). Keep the last thumbnail at level ≥8 before
black. Wait until the incoming view also reaches level 8 before comparing
the two, since the first faint frame can hide a change of view. Divide each
by its own mean and cap values
at 4 to limit bright graphics. A mean absolute difference above 0.4 ends
the old scene with `"break_after": "fade"` and starts another at that frame.
An unchanged view can survive an exposure dip. Noise or movement can mimic
a new view, and dissolves or similar views can escape detection. Review
both edges before choosing new track anchors.

Explicit v1 and empty legacy inputs retain v1 behavior. Recheck with new
settings to get a separate index and job. Never renumber published scenes.

Each scene contributes its first and last frame even if no tick falls inside it.
The worker saves full-size boundary JPEGs and places those frames on the sheets
in timestamp order. Long holds and edges mean a page need not span 12 seconds.
Every page covers a contiguous review interval. Its last instant belongs to the
next page. The final page leaves unused cells black.

### Read a discovery job

1. Look up `inputs.parent` in the same queue's status. Read the parent's
   `evidence.index` and check its SHA-256 against the child's `inputs.index_sha256`.
2. Read `sheets[inputs.sheet]` from the index. Paths resolve beside the index.
   Check the JPEG hash before review. Tiles run left to right, then top to bottom,
   four columns by six rows. A single page can span several scenes.
3. The label under each image shows frame time in seconds, zero-based scene and
   source frame. For native review use the tile's original `pts`, `time_base`,
   frame number and decoded BGR pixel SHA-256. A frame already on display when
   a recheck starts can carry an earlier timestamp. The `ticks` pair gives the
   half-open range of grid indices, relative to the requested interval.
4. Save decisions against source hash, input fingerprint and source interval.
   The fingerprint covers the sampling version, cadence, threshold and any
   recheck limits. T-046 jobs with empty settings use the initial 2 Hz defaults.
   Scene numbers are local to the index. Preserve uncertainty for
   [T-048](../tickets/T-048-discovery-workers.md).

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

## T-047 verification

The [sampling tests](../tests/unit/test_sampling.py) use 39 variable-rate frames over
13.56 seconds. A one-frame shot between 0.13 and 0.19 seconds survives between
sampling ticks. The tests compare native pixel hashes, timestamps and interval
membership against a fresh decode, compare all regenerated files byte for byte,
and interrupt a write on the second sheet. Only the successful retry releases
discovery work. Rechecks also cover a nonzero timestamp origin and fractional
interval endpoints.

### Cut and recheck spot check

A visual check of Social Life sheet 4 showed a transition from a reef to an
overhead view that an initial absolute threshold of 0.15 missed. The worker was
interrupted before publication. On retry the motion-relative rule preserved
both frames 802 and 803, splitting at 33.491792 seconds. A separate 5 Hz
sampling pass over [33.25, 34.25) selected frames 797, 801, 806, 811 and 816,
plus boundary frames 802, 803 and 821. Shared frames had identical decoded
pixel hashes. This one-second recheck required reading the preceding 797 frames.
[T-055](../tickets/T-055-indexed-rechecks.md) tracks direct access to late intervals.

### Documentary coverage

The [dev audit](../tools/annotate/video-v1/verification/sampling.json) reconciled
both MP4 packet timelines with every grid tick, scene span, source frame reference,
sheet interval and discovery job. It verified the stored JPEG checksums for all
sheets and boundary frames. Native pixel hashes were independently checked on the
synthetic fixture and the recheck overlap above.

| Source | Frames | 2 Hz ticks | Scenes | Boundary JPEGs | Tiles | Sheets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Social Life | 61,965 | 5,169 | 446 | 892 | 5,982 | 250 |
| Inside the Brain | 61,137 | 5,100 | 509 | 1,018 | 6,024 | 251 |

All 718 cuts in the earlier T-041 review had a match within 50 ms. This measures
agreement with one earlier detector. The 955 candidate scenes still need visual
classification. Neither timeline coverage nor an apparent absence on a sheet
establishes an empty interval.

Run the audit from the repository root with the shared queue on dev.

```bash
v=tools/annotate/video-v1
uv run --no-sync python "$v/verify_sampling.py" --db "$db" --output artifacts/sampling.json
cmp artifacts/sampling.json "$v/verification/sampling.json"
```
