# T-022 — Bound seed variance on the overlay-free hard-clip arm

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-10
**Milestone:** M2
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/field-hard-clip-overlays.md
**Done when:** The overlay-free hard-clip arm and its video-only control are each fitted under at least three process seeds from the schedule T-021 resolves, and the report states whether the residual confidence-0.50 recall gap, the confidence-0.10 camouflage gain and the ByteTrack forecast-ready history count survive the seed change, with the spread of each measure.
**Verify:** Record every seed, a per-fit weight digest, the selected epoch, AP50 and AP50-95, precision and recall at confidence 0.50 and 0.10, small and camouflage matches, empty-frame false positives, matched instances and matched forecast-ready histories. Prove the seed changed the fit from per-epoch metric trajectories rather than from checkpoint file bytes, which vary with the embedded run path. Keep the 270-update budget for each pair.
**Depends on:** T-021
**Reviewed:** 2026-12-10 — new ticket from T-018. The overlay-free arm rests on one fit, and T-019 showed the overlaid arm's confidence-0.50 outcome spans 58 boxes across three seeds.

## Context

T-019 bounded seed variance for the overlaid T-017 arms but not for the overlay-free rebuild.
T-018 reports a single fit per arm: 34.13% recall at confidence 0.50 against the control's
52.88%, precision above the control, and 117 matched instances against 128. The residual gap is
small enough that a seed spread could span it, so the recipe decision cannot rest on one fit.
Run the seeds against the schedule T-021 settles, so the spread is measured on the recipe that
would actually be adopted rather than on a confounded one.
[Overlay-free repeat](../docs/field-hard-clip-overlays.md)
