# T-008 — Train the first octopus detector on agent-signed labels

**Status:** open
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/status.md — M2 detector training blocked on reviewed data
**Done when:** `octopus train detector` runs to completion on the prepared dataset and writes a checkpoint plus metrics; the run records which assets were trained on and that their labels were agent-signed rather than human-signed; validation metrics are reported as measured, including recall and precision on the held-out groups, with the split fingerprint they were measured against; and the report states plainly what the numbers do and do not establish given that no human-reviewed ground truth exists.
**Verify:** `uv run --no-sync octopus train detector --config configs/detector.yaml --dataset data --output artifacts/detector` exits 0, writes the checkpoint and metric artifacts, and the report cites the split fingerprint from `data/manifests/split.json`.
**Depends on:** T-005

## Context

M2 needs a frozen split with reviewed positives in train and validation, which T-005 produces. The
YOLOX-Nano path, the training CLI, the inference adapter and the CPU timing probe are already verified
on synthetic data, so this ticket is about the first real run rather than new machinery.

The honest limit is label provenance: every label will be agent-signed, so validation metrics describe
agreement with an automated annotator, not with human truth. That must be in the report in plain words.
If the metrics look good, the next question is how much of that is the labeler agreeing with the
tracker that produced the labels - say so, and keep one group out of training entirely so at least one
number is measured on footage no part of the annotation route saw.
