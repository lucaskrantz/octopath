# Work board

**Status:** current — the queue of finishable work; regenerate with
`tickets write`.

> Generated from the ticket files in this directory. Do not hand-edit.
> Remote claims may be newer than this snapshot.
> Ready to build is ordered by priority, then by ticket ID.

> See the [roadmap](<../docs/status.md>) for project milestones.

8 tickets: 6 open, 0 doing, 0 owner, 0 blocked, 1 done, 0 obsolete, 1 superseded.

## Owner inbox — only a human can settle these

Each states the question and the decision it unblocks. Nothing below can be closed by
an agent.

_Empty._

## Ready to build — open, safe, unblocked, premise current

| Ticket | Priority | Milestone | Done when |
| --- | --- | --- | --- |
| [`T-003`](T-003-agent-review-evidence-gate.md) Fail validation when an agent-signed label has no evidence | high | M1 | a label whose `reviewed_by` starts with `agent:` fails validation unless a matching evidence file exists and its recorded prompt/schema hash and frame hashes agree with the label and the asset's SHA-256; a matching evidence file passes; both cases are covered by tests that run under `make check`; and `docs/annotation.md` names the evidence path and contents. The current dataset, which holds no agent-signed labels, still validates with zero errors. |
| [`T-004`](T-004-draft-labels-seven-pilot-clips.md) Write draft labels for the seven pilot clips | high | M1 | the three `furvus` ethogram clips and the four `commons-kora27-red-sea` clips have canonical label files in `data/annotations/canonical/`, `data/manifests/media.json` records them as `annotation_status: draft`, each label carries track IDs through the clip plus explicit negative frames where no octopus is visible, and every frame the route did not actually look at is left outside the label rather than guessed. Nothing in the dataset is marked `reviewed`, and `data/manifests/quality.json` reports zero errors. |
| [`T-006`](T-006-assign-camera-modes.md) Assign a camera mode to every acquired video | normal | M1 | every video asset in `data/manifests/media.json` records `static`, `moving` or `stabilised` instead of `unknown`, the decision for each clip is recorded with the evidence used (sampled frames, or the source's own description), `docs/dataset.md` says how the call was made, and `data/manifests/quality.json` reports zero errors. |
| [`T-007`](T-007-inaturalist-stills-route.md) Decide how the 1,600 iNaturalist stills enter training | normal | M1 | a decision is recorded stating whether the 1,600 photographs enter detection training as boxed positives, as image-only evaluation or negative material, or not at all; the decision is backed by a measured sample (at least 40 stills through the chosen route, with box coverage, box area and the abstention rate reported); the licence constraint is restated in the decision - 1,399 of the 1,600 are CC BY-NC and their sources are not permitted for `demo`; and `docs/dataset.md` carries the outcome. |

## In progress

_None._

## Blocked on something external

_None._

## Open but waiting on another ticket

| Ticket | Depends on | Safe to build |
| --- | --- | --- |
| [`T-005`](T-005-agent-signed-reviewed-labels.md) Agent-sign reviewed labels for three independent recording groups | T-003, T-004 | yes |
| [`T-008`](T-008-first-detector-training-run.md) Train the first octopus detector on agent-signed labels | T-005 | yes |

## Done

| Ticket | Completed | Evidence |
| --- | --- | --- |
| [`T-002`](T-002-measure-hybrid-annotation-route.md) Measure a hybrid annotation route against the frozen pilot set | 2026-12-08 | `run-hybrid` and `score` completed on all 84 frozen frames, with 28 window starts reviewed. The [pilot report](../tools/annotate/evidence/pilot-report.json) records 92.9% box coverage, 196.1 s wall time, and IoU ≥ 0.50 on 26/26 interior and 8/20 pre-reset boundary references. The [route decision](../docs/annotation-automation.md) records the failed boundary requirement. `make check` passed (15 tests, 1 opt-in test deselected). No dataset labels were written. |

## Closed without building

Kept deliberately: a ticket that became redundant is a finding about the plan, not
noise to delete.

| Ticket | Status | Why |
| --- | --- | --- |
| [`T-001`](T-001-review-pilot-annotations.md) Review and import annotations for the three pilot clips | superseded | replaced by T-005 |
