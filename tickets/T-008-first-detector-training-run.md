# T-008 — Train the first octopus detector on agent-signed labels

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-09
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/status.md — M2 detector training blocked on reviewed data
**Done when:** `octopus train detector` runs to completion on the prepared dataset and writes a checkpoint plus metrics; the run records which assets were trained on and that their labels were agent-signed rather than human-signed; validation metrics are reported as measured, including recall and precision on the held-out groups, with the split fingerprint they were measured against; and the report states plainly what the numbers do and do not establish given that no human-reviewed ground truth exists.
**Verify:** `uv run --no-sync octopus train detector --config configs/detector.yaml --dataset data/reviewed-pilot --output artifacts/detector` exits 0, writes the checkpoint and metric artifacts, and the report cites the split fingerprint from `data/reviewed-pilot/manifests/split.json`.
**Depends on:** T-005
**Reviewed:** 2026-12-08 — amended after T-005. Use the first reviewed video cohort and reserve its test group for held-out evaluation.

## Context

Install and prepare the [reviewed video cohort](../docs/annotation.md#first-reviewed-cohort)
with seed 42. The export has 37 positive train frames and 14 positive validation frames. The
YOLOX-Nano path, the training CLI, the inference adapter and the CPU timing probe are already
verified on synthetic data.

The report should identify the single agent reviewer and explain that measured precision and
recall describe agreement with that reviewer on a small cohort. Keep the arm-kinematics test
recording out of fitting and model selection. Its boxes were created by the same direct visual
review process as the rest of the cohort. [Frozen split](../tools/annotate/reviewed/verification/split.json)
