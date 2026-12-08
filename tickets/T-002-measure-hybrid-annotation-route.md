# T-002 — Measure a hybrid annotation route against the frozen pilot set

**Status:** done
**Claimed:** 2026-12-08
**Completed:** 2026-12-08
**Evidence:** `run-hybrid` and `score` completed on all 84 frozen frames, with 28 window starts reviewed. The [pilot report](../tools/annotate/evidence/pilot-report.json) records 92.9% box coverage, 196.1 s wall time, and IoU ≥ 0.50 on 26/26 interior and 8/20 pre-reset boundary references. The [route decision](../docs/annotation-automation.md) records the failed boundary requirement. `make check` passed (15 tests, 1 opt-in test deselected). No dataset labels were written.
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/annotation-automation.md — first route comparison 2026-12-06
**Done when:** `tools/annotate/pilot.py` can run a `hybrid` route that seeds each window from agent-verified anchor boxes and propagates with a local tracker to the next anchor, re-anchoring at every window boundary; the agent anchor set covers every window boundary of the frozen cohort, not the eight frames scored so far; and `data/pilot/report.json` states the hybrid's coverage, box area, temporal IoU, wall time and cross-route IoU against the same frozen frames the other three routes used. `docs/annotation-automation.md` then records the measured numbers and names the route the later tickets use, or states that no route met the bar.
**Verify:** `uv run --no-sync python tools/annotate/pilot.py score` and confirm `data/pilot/report.json` contains a `hybrid` entry beside `agent`, `owlv2` and `track-mil`, with the same frame cohort and the doc's table matching the artifact. No dataset label is written by this ticket.
**Depends on:** none

## Context

The 2026-12-06 pilot measured three routes on 84 frozen frames and none of them is usable alone: the
text-prompted detector returns 3.54 boxes per frame at a quarter of the image, MIL propagation drifts
to 0.392 IoU against per-frame detection over a full clip, and the agent route makes the tightest
boxes (5.7% median area) but covered only 8 frames from a single annotator.

The hybrid is the only route the measurement supports: the agent's strength is judgement on a single
frame, the tracker's strength is cheap coverage between two frames a person or agent has actually
looked at. Do not write labels from this ticket, and do not pick the route from this pilot's
self-consistency alone - the acceptance bar is agreement with the agent anchors on window interiors
plus bounded drift at boundaries, and the report must say what was measured and what was not.
