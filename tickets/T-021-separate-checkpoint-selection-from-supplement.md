# T-021 — Separate checkpoint selection from the supplement effect

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-10
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-hard-clip-overlays.md
**Done when:** With the optimizer-update budget still matched, the overlay-free hard-clip arm and the empty-interval-negative arm are refitted with checkpoint selection held to the control's schedule, and the report states whether their confidence-0.50 precision and recall, their confidence-0.10 operating points and their matched forecast-ready histories move toward the video-only control.
**Verify:** Record the resolved schedule and selector rule for each fit, the selected epoch and weight digest, AP50 and AP50-95, precision and recall at confidence 0.50 and 0.10 with IoU 0.50, empty-frame false positives on the 44 development negatives, small and camouflage matches, per-clip deltas, and ByteTrack matched instances and matched forecast-ready histories. Confirm the video-only control reproduces its T-014/T-017 metrics, that the field-v1 test groups stay reserved, and that the duplicate and rights checks pass.
**Depends on:** T-018, T-019, T-020
**Reviewed:** 2026-12-10 — new ticket from T-017, T-018 and T-020. Three supplemented arms selected an early development checkpoint against the control's epoch 30, so the confound has to be separated before any supplement is adopted or rejected on coverage grounds.

## Context

Every supplemented arm in this series selected an earlier development checkpoint than the
control. The overlay-free hard-clip arm selected epoch 5 of 15, the empty-interval-negative arm
epoch 3 of 15, and the overlaid arm epoch 6 of 15, while the video-only control selected epoch
30 in every run. Both supplemented outcomes carry the signature of that early stop rather than
of the supplement itself: precision rises while recall falls, and the loss concentrates in one
recording. Until the selector is separated from the supplement, no supplemented recipe can be
adopted or rejected on coverage grounds.
[Overlay-free repeat](../docs/field-hard-clip-overlays.md) ·
[Empty-interval negatives](../docs/field-empty-intervals.md) ·
[Seed variance](../docs/field-hard-clip-seed-variance.md)
