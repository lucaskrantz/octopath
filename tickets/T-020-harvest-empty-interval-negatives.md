# T-020 — Harvest explicit empty-interval negatives and measure false-positive control

**Status:** done
**Claimed:** 2026-12-10
**Completed:** 2026-12-10
**Evidence:** The [empty-interval report](../docs/field-empty-intervals.md), [review record](../tools/annotate/evidence/empty-intervals-report.json), [versioned cohort](../tools/annotate/field-v1/verification/empty-intervals-cohort.json) and [paired metrics](../tools/annotate/field-v1/verification/empty-intervals-report.json) audit 64 training-permitted video assets in 43 recording groups and freeze 48 reviewed explicit negatives from two empty spans of one disjoint group (`figshare-1558261`, frames 970–1156 at 38.80–46.24 s and 1272–1830 at 50.88–73.20 s); the other 62 clips are rejected with a recorded reason, 48 held-out empty frames stay out of training, and the cohort rebuilds byte for byte. Both matched arms spend 270 optimizer updates (37 images at 30 epochs of 9 minibatches, 75 images at 15 epochs of 18) and the control reproduces T-017's control observations (83db7e45), quality, per-clip metrics and best epoch 30 exactly, while checkpoint file bytes differ as they did between T-014 and T-017. Training on 38 of the negatives cut false positives on the 44 development negatives from 1 to 0 at confidence 0.50 and from 37 to 0 at 0.10, and on the 48 held-out empty frames from 22 to 0 and 83 to 1, but at 0.50 no detection cleared the threshold (recall 52.88% → 0/208) and at 0.10 precision rose from 41.53% to 98.95% while recall fell from 73.08% to 45.19%. AP50 fell from 71.08% to 61.45% at an epoch-3 selection, the reserved test groups took no training or selection images, the duplicate and rights checks passed, and `make check` passed 29 tests with one deselected.
**Follow-up:** Filed follow-ups: [T-021](T-021-separate-checkpoint-selection-from-supplement.md) pins the checkpoint selector or trains to the control's schedule so the 0.50 outcome is separated from the early selection; [T-023](T-023-acquire-broader-empty-interval-pool.md) acquires negatives from at least twenty independent scenes across three recording groups, because this ticket's audit proves the present corpus supplies only one; and [T-024](T-024-presence-uncertain-interval-set.md) records the buried-animal interval as a presence-uncertain set beside field-v1 rather than inside its frozen fingerprint. The negative harvest itself is a finding: the present corpus supplies no further admissible empty material outside the reserved field-v1 groups.
**Milestone:** M2
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/field-hard-clips.md
**Done when:** A reviewed cohort of empty underwater intervals from training-permitted recording groups is frozen, and a matched-optimizer-update ablation reports false positives on the 44 field-v1 development negatives and on those recordings' own empty frames, with and without the negative frames in training.
**Verify:** Record the negative-interval source groups and time ranges, frame hashes, the overlay audit, cohort fingerprint, both arms' checkpoint hashes and matched optimizer-update counts, false positives per empty frame at confidence 0.50 and 0.10, and the precision and recall changes on positive development frames. Confirm the test groups stay reserved and the duplicate and rights checks pass.
**Depends on:** T-017
**Reviewed:** 2026-12-10 — new ticket from T-017. The cohort supplied no explicit negative, so this question is still unmeasured.

## Context

T-017 reviewed 72 hard-clip frames and found no explicit negative: each animal stayed in view for every usable frame. The supplemented arm therefore raised empty-frame false positives at confidence 0.10 from 37 to 58 with no negative training data to counter them, and the ticket's own premise, empty intervals that resemble deployment, remains untested. [Hard-clip ablation](../docs/field-hard-clips.md) · [Review record](../tools/annotate/evidence/hard-clips-report.json)

Harvest frames where no octopus is identifiable across a continuous span, review them the same way with the same abstention rules, and reject any source whose overlays or lighting make it unusable as background. Keep the group isolation rule from T-017: no material from the four field-v1 development groups or the two reserved test groups.

## Proposed follow-ups

- **Separate the negative cohort from checkpoint selection.** Done when: the treatment recipe is
  re-measured with the selector pinned to the control's epoch or with the extra epochs needed for
  a 30-epoch budget, and the same two measurement sets are reported. Verify: `report` shows the
  selected epoch, the matched or equal-epoch update counts, false positives per empty frame at
  0.50 and 0.10 on both sets, and precision and recall at both thresholds. Depends on: T-020.
  Evidence: [empty-interval report](../docs/field-empty-intervals.md#development-results).
- **Broaden the negative cohort.** Done when: reviewed octopus-absent intervals from at least
  three disjoint training-permitted recording groups and twenty independent scenes are frozen,
  and the matched-update ablation is repeated on them. Verify: a review record with per-frame
  hashes, spans, the overlay audit and the sampling rule; a cohort fingerprint; false positives
  per empty frame at 0.50 and 0.10 on the development negatives and on held-out empty frames.
  Depends on: T-020. Evidence: [candidate audit](../tools/annotate/evidence/empty-intervals-report.json)
  (62 of 64 audited clips rejected).
- **Record the buried-animal interval as a benchmark case.** Done when: the `figshare-1558261`
  burial at frames 640–660 and its persistence cue are represented as an explicit
  presence-uncertain interval in the review vocabulary and in a frozen review record. Verify: the
  review record carries the interval, its frame hashes and the abstention reason, and the
  reviewer instructions name it. Depends on: T-020. Evidence: [review record](../tools/annotate/evidence/empty-intervals-report.json)
  (25 abstentions in the post-burial interval).

## Follow-up review

- T-021 **Reviewed:** 2026-12-10 — new ticket. This ticket's treatment arm selected epoch 3 of 15 against the control's epoch 30, the same early-selection signature T-018 shows, so the selector must be separated from the negative supplement before its operating point is judged. [Evidence](../docs/field-empty-intervals.md#development-results)
- T-023 **Reviewed:** 2026-12-10 — new ticket. The candidate audit proves the present corpus supplies admissible empty spans from one recording group only, so a broader negative pool needs acquisition rather than re-review. [Evidence](../tools/annotate/evidence/empty-intervals-report.json)
- T-024 **Reviewed:** 2026-12-10 — new ticket. The 25 abstentions include the burial at frames 640–660, which is currently measured only as a review abstention and cannot enter field-v1 without changing its frozen fingerprint. [Evidence](../tools/annotate/evidence/empty-intervals-report.json)
- T-026 **Reviewed:** 2026-12-10 — new ticket. T-023's acquisition reached 6 of the 20 required independent scenes from reachable licensed sources, so the remaining target and the licensing decision it needs now sit in the owner inbox rather than in an audit queue. [Evidence](../tools/annotate/evidence/empty-interval-pool-report.json)
