# T-017 — Test whether hard video examples improve detector coverage

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-09
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-stills.md
**Done when:** A controlled RF-DETR Nano comparison measures whether adding reviewed continuous underwater clips with small or camouflaged octopuses and explicit empty intervals improves video recall and sustains more matched forecast-ready histories. The report compares precision, small and camouflage recall, empty-frame false positives and matched history availability on independent development recordings, and records which recipe to carry forward.
**Verify:** Freeze the licensed training and independent development recording groups, check duplicate isolation, and preserve the T-010 reserved test assignments. Record source and label hashes, paired process seeds, initialization and matched optimizer-update budgets. Score both detectors at the same confidence and IoU points and replay ByteTrack with the same per-clip camera policy. Report forecast-ready origin counts and suppression reasons by recording.
**Depends on:** T-014, T-015
**Reviewed:** 2026-12-09 — confirm after T-014 and T-015. The stills left difficult positives unresolved at confidence 0.50 and the forecast test measured zero runtime histories. Compare detector quality and track continuity on independent difficult footage.

## Context

The 34-still ablation added 13 matches at confidence 0.50 and eight false positives on empty frames while leaving all three small and all 22 camouflaged boxes unmatched. The stills covered a median of 50.6% of image area. Start with video examples that resemble the missed cases and include uninterrupted sequences long enough to measure the two-second history gate. Keep the existing field-v1 test groups reserved from training and operating-point selection. [Stills ablation](../docs/field-stills.md) · [Forecast availability benchmark](../docs/field-forecasts.md)
