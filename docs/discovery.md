# Review documentary sheets

The [discovery worker](../src/octopus/discovery.py) leases one verified contact sheet
per invocation. A person or a visual agent supplies the judgments. The repository
does not bundle a general-purpose vision model. The worker validates the response
and records decisions and follow-up jobs together. It never writes dataset labels.

## Review a sheet

Run on the host with the [harvest queue and sheets](harvest.md#read-a-discovery-job).
Use a distinct reviewer name for each worker. The request is one JSON line on
stdout with the absolute sheet path, ordered tile references, instructions and a
response schema. Open the sheet and read across each row from left to right.
Reply on stdin with one line of JSON. The worker prints a receipt on success.

```bash
db="$HOME/workspace/harvest/queue.sqlite3"
uv run --no-sync octopus harvest discover --db "$db" --owner reviewer-a
```

With a local vision adapter, put the executable and all its arguments after
`--reviewer`. It receives the request on stdin and must return only the response
object on stdout. Send diagnostics to stderr. Only use adapters authorized for
the footage. No network service is required by the worker.

```bash
uv run --no-sync octopus harvest discover --db "$db" --owner reviewer-b --reviewer "$ADAPTER"
```

The example below assumes exactly two tiles in a single scene. Copy the full
job ID and sheet hash from the request.

```json
{"job":"<job>","sheet_sha256":"<sheet_sha256>","spans":[{"first":0,"last":1,"label":"probable","overlay":true,"reason":"A curved arm extends from the crevice but the suckers are in shadow."}]}
```

- Cover every tile once in order, including boundary-only samples. Both indices are
  inclusive and zero-based. Split at every scene, subject or overlay change, even
  if several camera views share one scene ID. The worker derives half-open time
  intervals from the source timestamps and page limits.
- Specify whether any graphic is present on every span. Use `overlay_obscured`
  with `overlay: true` if a graphic prevents identification. Explain the visible
  cues and uncertainty.
- The worker verifies the published index and image hashes, checks the response
  against this job and rejects gaps, overlap and cross-scene decisions. Invalid
  responses, timeouts and interruptions consume one attempt. A hard crash
  leaves the lease active for up to 15 minutes. A local adapter has 14 minutes.
- By default a worker takes the oldest queued discovery job. Supply `--job ID`
  before `--reviewer` to target one queued job. If it is unavailable the command
  returns `{"claimed":false}` without taking unrelated work. Stop a worker loop
  on this result or an error. Inspect errors before retrying.

## Follow-up work

| Judgment | Action |
| --- | --- |
| `confirmed` | Queue a candidate interval for T-049. Verify native extent before labeling. |
| `probable`, `camouflaged`, `uncertain`, `overlay_obscured` | At 2 Hz queue a 5 Hz segment job. At 5 Hz queue native review. |
| `other_cephalopod`, `empty_candidate`, `non_field`, `presenter`, `animation` | Retain only the observation and reason. These are never verified negatives. |

Run `octopus harvest segment --db "$db"` for each pending dense interval. Find
the resulting discovery jobs in status by matching their input parent to the
span's child ID. New indices have their own scene numbers. Use the source hash
and time interval to join decisions across sampling rates. Candidate and native
review jobs reference their discovery parent. That parent's evidence supplies
the original frame numbers, exact interval, overlay flag and reviewer rationale.

## Verification

The [synthetic test](../tests/unit/test_discovery.py) generates 28 labeled frames
including a 100 ms appearance between regular ticks, an occlusion, a graphic,
a pointed lookalike and a low-contrast target. Two [fixture-only pixel rules](../tests/fixtures/discovery_shapes.py)
read the rendered JPEGs in separate processes. The sensitive rule retained all
five target tiles for review. The strict rule missed one of five. Their labels
differed on one of 28 tiles, the faint target. This checks routing and measurement
on constructed shapes. It does not estimate documentary accuracy.

Two concurrent workers claimed distinct pages. One was interrupted before
publication. After retry, the test reconciled both sheets with all 28 frames,
contiguous intervals and five distinct child jobs. Unresolved dense evidence
reached native review. Reproduce with `uv run --no-sync pytest tests/unit/test_discovery.py`.

### Social Life pilot

One visual reviewer inspected the first two 2 Hz sheets (48 tiles, 0 to 20.479 s)
and all four resulting 5 Hz rechecks (29 additional tile observations).
The [decision ledger](../tools/annotate/video-v1/verification/discovery-pilot.json)
records six candidate spans and four unresolved native-review spans. Adjacent
spans may depict the same animal. The 499 remaining original sheets belong to
the full T-052 pilot. No independent second review has been performed on these
real sheets.

The initial scene 3 includes a dark crevice, a fade through black and a new view
underneath an octopus. Dense frames 347–370 remain uncertain while frame 375
already shows arms and suckers. Keep the two views separate for tracking.
[T-056](../tickets/T-056-fade-boundaries.md) tracks automatic fade handling.
