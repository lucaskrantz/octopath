# T-010 — Freeze an independently reviewed underwater field benchmark

**Status:** done
**Claimed:** 2026-12-08
**Completed:** 2026-12-08
**Evidence:** The [field-v1 manifest](../tools/annotate/field-v1/verification/benchmark.json) freezes 429 visually reviewed frames across four development recording groups and two final-test groups. The [review package](../tools/annotate/field-v1/README.md) records independent judgments, adjudication, 44 explicit negatives, five unresolved presence frames, challenge counts, 12 development and 139 test disagreement frames, and six development and eight test complete moving forecast windows. `octopus data validate --require-splits` reported [zero errors](../tools/annotate/field-v1/verification/quality.json) and the installer found no decoded duplicates crossing splits. The fingerprint is `0ab35ceea32bbffbdd164e5f91bfec6606aa36d04e163962aa1660da1c4e3c20`. `make check` passed 26 tests with one opt-in test deselected.
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/evaluation.md
**Done when:** A versioned benchmark manifest freezes at least two eligible development and two final-test recording groups, sourced from at least two field recording sources, with frame-complete boxes, identities, explicit negatives and ambiguity recorded. Independent second review and adjudication are documented. The cohort covers camouflage, empty background, occlusion and reappearance, static and moving viewpoints, and at least one multi-animal sequence. Both partitions provide continuous, reliably referenced motion intervals long enough for Octopath's two-second history and two-second target.
**Verify:** Validate label coverage, rights, source-video and label hashes, group isolation and cross-split duplicate checks using the dataset validator. Record the benchmark fingerprint and a per-partition count of review disagreements, challenge cases, and eligible forecast windows.
**Depends on:** T-005, T-006
**Reviewed:** 2026-12-08 — confirm the first agent-reviewed split and camera review provide the baseline and source inventory.

## Context

The first prepared dataset has one recording group per split. Start from the acquired footage, including the camera-mode inventory. Keep whole recording groups, derived clips and duplicate footage together. Check candidates against the first detector's training group and reserve the final-test footage from annotation-route tuning, detector training and model selection. Keep the existing pilot split reproducible by using a new dataset version.

Have a second reviewer independently check the reference boxes and identities before seeing candidate-model output. Record adjudication for disagreements and leave genuinely ambiguous intervals marked. Report challenge counts so later tickets can identify slices with limited evidence. UVOT400 and VMAT are potential external stress tests after per-clip rights and recording overlap checks.

[Octopath camera inventory](../docs/camera-modes.md) · [UVOT400 paper](https://doi.org/10.1016/j.neucom.2025.132586) · [VMAT paper](https://link.springer.com/article/10.1007/s11263-023-01762-5)
