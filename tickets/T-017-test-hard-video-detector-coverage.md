# T-017 — Test whether hard video examples improve detector coverage

**Status:** done
**Claimed:** 2026-12-09
**Completed:** 2026-12-10
**Evidence:** The [hard-clip report](../docs/field-hard-clips.md), [versioned cohort](../tools/annotate/field-v1/verification/hard-clips-ablation-cohort.json), [paired metrics](../tools/annotate/field-v1/verification/hard-clips-ablation-report.json) and [ByteTrack replays](../tools/annotate/field-v1/verification/hard-clips-replay-video-only.json) record 37 video samples in both matched arms plus 38 train-only hard-clip frames in the supplemented arm, at 270 matched optimizer updates each. The control reproduced T-014's checkpoint scores and per-clip metrics exactly. At confidence 0.50 the supplement fell from 110 to 10 matched boxes, precision dropped from 93.22% to 90.91%, empty-frame false positives fell from one to zero, and no small or camouflaged box matched. At 0.10 it gained three camouflaged matches and 21 empty-frame false positives. ByteTrack matched instances fell from 128 to 22 and matched forecast-ready histories from 71 to zero. An equal-epoch rerun selected the same epoch-6 checkpoint and reproduced every score. Kept the video-only recipe and queued T-018, T-019 and T-020. Cohort rebuilds matched byte for byte, review, rights and duplicate checks passed, and `make check` passed 28 tests.
**Follow-up:** [T-018](T-018-remove-broadcast-overlays-from-hard-clips.md) removes the broadcast overlays that contaminate two cohort clips, [T-019](T-019-bound-seed-variance-in-hard-clip-ablation.md) bounds seed variance around the single fit, and [T-020](T-020-harvest-empty-interval-negatives.md) supplies the explicit empty-interval negatives this cohort could not.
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

## Follow-up review

- T-018 **Reviewed:** 2026-12-10 — new ticket. Two cohort clips carry a broadcast logo in every frame and one carries title captions, so the measured loss cannot separate hard footage from overlay contamination.
- T-019 **Reviewed:** 2026-12-10 — new ticket. The reported collapse rests on one seeded fit per arm, and the equal-epoch rerun rules out the schedule without bounding seed variance.
- T-020 **Reviewed:** 2026-12-10 — new ticket. The cohort supplied no explicit negative, so the ticket's empty-interval premise and its false-positive question remain unmeasured.
