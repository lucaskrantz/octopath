# Work board

**Status:** current — the queue of finishable work; regenerate with
`tickets write`.

> Generated from the ticket files in this directory. Do not hand-edit.
> Remote claims may be newer than this snapshot.
> Ready to build is ordered by priority, then by ticket ID.

> See the [roadmap](<../docs/status.md>) for project milestones.

8 tickets: 2 open, 0 doing, 0 owner, 0 blocked, 5 done, 0 obsolete, 1 superseded.

## Owner inbox — only a human can settle these

Each states the question and the decision it unblocks. Nothing below can be closed by
an agent.

_Empty._

## Ready to build — open, safe, unblocked, premise current

| Ticket | Priority | Milestone | Done when |
| --- | --- | --- | --- |
| [`T-005`](T-005-agent-signed-reviewed-labels.md) Agent-sign reviewed labels for three independent recording groups | high | M1 | at least three independent recording groups carry `reviewed` labels signed by an agent with recorded evidence, each label being exhaustive over the whole decoded clip with `reviewed_ranges` covering every frame and explicit negatives where the animal is absent; `octopus data prepare --dataset data --seed 42` exits 0 and freezes `data/manifests/split.json` with at least three reviewed independent groups; and `data/manifests/quality.json` reports zero errors. |

## In progress

_None._

## Blocked on something external

_None._

## Open but waiting on another ticket

| Ticket | Depends on | Safe to build |
| --- | --- | --- |
| [`T-008`](T-008-first-detector-training-run.md) Train the first octopus detector on agent-signed labels | T-005 | yes |

## Done

| Ticket | Completed | Evidence |
| --- | --- | --- |
| [`T-002`](T-002-measure-hybrid-annotation-route.md) Measure a hybrid annotation route against the frozen pilot set | 2026-12-08 | `run-hybrid` and `score` completed on all 84 frozen frames, with 28 window starts reviewed. The [pilot report](../tools/annotate/evidence/pilot-report.json) records 92.9% box coverage, 196.1 s wall time, and IoU ≥ 0.50 on 26/26 interior and 8/20 pre-reset boundary references. The [route decision](../docs/annotation-automation.md) records the failed boundary requirement. `make check` passed (15 tests, 1 opt-in test deselected). No dataset labels were written. |
| [`T-003`](T-003-agent-review-evidence-gate.md) Fail validation when an agent-signed label has no evidence | 2026-12-08 | `make check` passed with 25 tests, including 10 evidence cases. `uv run --no-sync octopus data validate --dataset data --pre-split` exited 0 on all 1,673 assets. The worktree's `data/manifests/quality.json` reports zero errors and matches the pre-existing report byte for byte. |
| [`T-004`](T-004-draft-labels-seven-pilot-clips.md) Write draft labels for the seven pilot clips | 2026-12-08 | The [seven canonical drafts](../tools/annotate/drafts/labels) contain 78 positive frames and three explicit negatives. Three uncertain frames remain outside the ranges. The [agent evidence](../tools/annotate/drafts/evidence) matches the source videos and frozen frames. Import returned seven labels, the manifest check printed `7 {'draft'}`, and pre-split validation reported seven `unassigned:video:draft` assets and zero errors over all 1,673 assets. `make check` passed 26 tests. |
| [`T-006`](T-006-assign-camera-modes.md) Assign a camera mode to every acquired video | 2026-12-08 | The [per-clip review](../docs/camera-modes.md) records 30 static and 43 moving videos. Acquisition backfilled the existing media manifest without downloading any files. The ticket's manifest check printed `73 []`. Pre-split validation exited 0 with zero errors over all 1,673 assets in `data/manifests/quality.json`. `make check` passed 26 tests. |
| [`T-007`](T-007-inaturalist-stills-route.md) Decide how the 1,600 iNaturalist stills enter training | 2026-12-08 | The [stills review report](../tools/annotate/evidence/inat-stills-report.json) records 48 photos from 48 recording groups, 39 boxed photos (81.3% coverage), 50.6% median box area, seven abstentions (14.6%), and 34 underwater training candidates. Asset hashes, selection order, box bounds and metrics were verified against the acquired dataset. The [dataset decision](../docs/dataset.md#inaturalist-stills-in-detector-training) reserves eligible stills for supplemental boxed positives in a later training dataset. `uv run --no-sync octopus data validate --dataset data --pre-split` exited 0 with zero errors over all 1,673 assets. `make check` passed 26 tests with one opt-in test deselected. |

## Closed without building

Kept deliberately: a ticket that became redundant is a finding about the plan, not
noise to delete.

| Ticket | Status | Why |
| --- | --- | --- |
| [`T-001`](T-001-review-pilot-annotations.md) Review and import annotations for the three pilot clips | superseded | replaced by T-005 |
