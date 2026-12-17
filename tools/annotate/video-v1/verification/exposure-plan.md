# T-045 exposure diagnostic · registered 2026-12-17

Freeze the known [T-044 comparison](report.json) at SHA-256
`2831214c2427cf502cf285fca75e9c13955dde7be93f9a8a235c65ae28ab5e47`.
Reconstruct it from the Linux archives before fitting. Stop on any mismatch in the
control gate, ledger, scores, observations, weights or 270-update counts. Rebuild
the identical 120 training and 23 validation images using the [original rule](plan.md)
and the existing duplicate audit. Require exact ledger equality.

Run one fresh RF-DETR Nano fit on that host from the same publisher checkpoint,
seed 42, four CPU threads, batch four and the original recipe with epochs and
patience set to 30. Require 30 × 30 = 900 checkpoint EMA updates. Use last.pt only.
Score only the same field-v1 development assets and require identical reviewed rows
and coverage. No reserved media, tuning, best-epoch selection or additional seeds.

Primary comparison is pooled AP50. For AP50 and recall report the original gap
(control minus nine epochs), recovery (30 minus nine epochs) and remaining gap
(control minus 30 epochs), in percentage points. Negative remaining gaps mean
the longer fit exceeded control. Report precision, recall and false detections
on explicit empty frames at confidence 0.30 and IoU 0.50, pooled and per clip.
Leave precision undefined for zero predictions. Report final checkpoint and
tensor hashes, updates and fit seconds separately. Extra exposure and extra
compute change together. Preserve T-044 as the matched-budget result.
