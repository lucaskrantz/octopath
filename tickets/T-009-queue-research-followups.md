# T-009 — Queue the underwater vision research follow-ups

**Status:** done
**Completed:** 2026-12-08
**Evidence:** The six linked ticket records specify acceptance criteria, verification, sources, and dependencies. Topic validation passed for all 15 records, and the board preview showed T-010 ready alongside T-008 and the other five additions waiting on their stated dependencies.
**Milestone:** M6
**Priority:** normal
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-08
**Done when:** The queue contains actionable research follow-ups covering field evaluation data, assisted annotation, detector comparison, tracking and camera reference, still-image training, and forecasting.
**Verify:** Run `tickets check --topic` and `tickets print`, and review the queue against the existing first detector and still-image tickets.
**Depends on:** none

## Outcome

- [T-010 · Independently review a field benchmark](T-010-independent-field-benchmark.md)
- [T-011 · Measure SAM 2.1 for assisted annotation](T-011-measure-sam-assisted-annotation.md)
- [T-012 · Compare YOLOX-Nano and RF-DETR Nano](T-012-compare-field-detectors.md)
- [T-013 · Evaluate field tracking and camera reference](T-013-field-tracking-camera-reference.md)
- [T-014 · Measure the value of underwater stills](T-014-measure-underwater-stills-ablation.md)
- [T-015 · Benchmark causal two-second forecasts](T-015-benchmark-field-forecasts.md)

T-008 remains the first video-only detector run. The annotation and detector experiments use the new development footage. The forecast evaluation uses the reserved test footage after model and threshold selection.
