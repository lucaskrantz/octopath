# T-012 — Compare YOLOX-Nano and RF-DETR Nano on field footage

**Status:** done
**Claimed:** 2026-12-09
**Completed:** 2026-12-09
**Evidence:** The [field comparison](../docs/field-detectors.md) and [run evidence](../tools/annotate/field-v1/verification/detector-comparison.json) record the frozen training and development cohorts, schedules, model licenses, checkpoint hashes, detection scores, and matched CPU benchmark. RF-DETR Nano reached 71.16% AP50 and 52.32% AP50–95 versus 20.66% and 6.15% for field-trained YOLOX-Nano. At confidence 0.50 it matched 113 of 208 boxes with one false positive on the explicit negatives. Its decode-plus-inference p50 was 81.8 ms versus 48.8 ms. The report selects RF-DETR for offline evaluation. `make check` passed 26 tests.
**Milestone:** M2
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/evaluation.md
**Done when:** YOLOX-Nano and RF-DETR Nano are evaluated on the same frozen video-only training and development cohorts. The report records detection quality, representative runtime cost and checkpoint provenance, then names the model to carry into final field evaluation or identifies what evidence is still needed.
**Verify:** Record both run configurations, training assets, split fingerprints and checkpoint hashes. Reproduce AP50, AP50–95, precision and recall at the selected operating thresholds, false positives on negative footage, and recall on small or camouflaged instances. Measure per-frame latency and peak memory under the same decoding, hardware and precision settings, and record input sizes and any hardware comparability limits.
**Depends on:** T-008, T-010
**Reviewed:** 2026-12-09 — confirm the pilot checkpoint and its provenance establish a YOLOX-Nano baseline to compare on field-v1 development footage.

## Context

Use T-008's run as the first field baseline. Fit and tune both models on their assigned training and development footage. Keep test footage reserved until selection. Record code, checkpoint and runtime licenses under the project license gate. The published RF-DETR COCO benchmark motivates the comparison. The decision depends on Octopath footage and hardware.

[Project license gate](../octopus-agent-spec.md#22-license-gate) · [RF-DETR paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5bed8703db85ab27dc32f6a42f8fbdb6-Abstract-Conference.html) · [RF-DETR checkpoint licenses](https://github.com/roboflow/rf-detr)

## Follow-up review

- T-015 · 2026-12-09 · Confirm the forecast evaluation still applies. Replay RF-DETR Nano at confidence 0.50 with the audited tracker and camera settings on development, then count matched forecast-ready histories before opening the reserved test recordings.
