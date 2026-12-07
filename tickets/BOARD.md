# Work board

**Status:** current — the queue of finishable work; regenerate with
`tickets write`.

> Generated from the ticket files in this directory. Do not hand-edit.
> Remote claims may be newer than this snapshot.
> Ready to build is ordered by priority, then by ticket ID.

> See the [roadmap](<../docs/status.md>) for project milestones.

8 tickets: 7 open, 0 doing, 0 owner, 0 blocked, 0 done, 0 obsolete, 1 superseded.

## Owner inbox — only a human can settle these

Each states the question and the decision it unblocks. Nothing below can be closed by
an agent.

_Empty._

## Ready to build — open, safe, unblocked, premise current

| Ticket | Priority | Milestone | Done when |
| --- | --- | --- | --- |
| [`T-002`](T-002-measure-hybrid-annotation-route.md) Measure a hybrid annotation route against the frozen pilot set | high | M1 | `tools/annotate/pilot.py` can run a `hybrid` route that seeds each window from agent-verified anchor boxes and propagates with a local tracker to the next anchor, re-anchoring at every window boundary; the agent anchor set covers every window boundary of the frozen cohort, not the eight frames scored so far; and `data/pilot/report.json` states the hybrid's coverage, box area, temporal IoU, wall time and cross-route IoU against the same frozen frames the other three routes used. `docs/annotation-automation.md` then records the measured numbers and names the route the later tickets use, or states that no route met the bar. |
| [`T-003`](T-003-agent-review-evidence-gate.md) Fail validation when an agent-signed label has no evidence | high | M1 | a label whose `reviewed_by` starts with `agent:` fails validation unless a matching evidence file exists and its recorded prompt/schema hash and frame hashes agree with the label and the asset's SHA-256; a matching evidence file passes; both cases are covered by tests that run under `make check`; and `docs/annotation.md` names the evidence path and contents. The current dataset, which holds no agent-signed labels, still validates with zero errors. |
| [`T-006`](T-006-assign-camera-modes.md) Assign a camera mode to every acquired video | normal | M1 | every video asset in `data/manifests/media.json` records `static`, `moving` or `stabilised` instead of `unknown`, the decision for each clip is recorded with the evidence used (sampled frames, or the source's own description), `docs/dataset.md` says how the call was made, and `data/manifests/quality.json` reports zero errors. |

## In progress

_None._

## Blocked on something external

_None._

## Open but waiting on another ticket

| Ticket | Depends on | Safe to build |
| --- | --- | --- |
| [`T-004`](T-004-draft-labels-seven-pilot-clips.md) Write draft labels for the seven pilot clips | T-002 | yes |
| [`T-005`](T-005-agent-signed-reviewed-labels.md) Agent-sign reviewed labels for three independent recording groups | T-003, T-004 | yes |
| [`T-008`](T-008-first-detector-training-run.md) Train the first octopus detector on agent-signed labels | T-005 | yes |
| [`T-007`](T-007-inaturalist-stills-route.md) Decide how the 1,600 iNaturalist stills enter training | T-002 | yes |

## Done

_None yet._

## Closed without building

Kept deliberately: a ticket that became redundant is a finding about the plan, not
noise to delete.

| Ticket | Status | Why |
| --- | --- | --- |
| [`T-001`](T-001-review-pilot-annotations.md) Review and import annotations for the three pilot clips | superseded | replaced by T-005 |
