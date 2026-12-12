# T-036 — Measure whether the larger training cohort lifts the final-test gates

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-12
**Milestone:** M6
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A matched-optimizer-update RF-DETR Nano run trained on the T-035 cohort reports whether AP50 on the field-v2 reserved test groups improves over the 37-frame single-clip recipe, at a single pre-registered operating point, with both arms fitted and scored under the same rule.
**Verify:** Record both arms' weight digests and matched optimizer-update counts, the control's reproduction of the published 71.08% AP50 on the four field-v1 development recordings, and per-clip AP50, AP50-95, precision and recall at 0.50 and 0.10, the small and camouflage strata, empty-frame false positives and matched tracking instances on the field-v2 test groups. Confirm the test groups contributed nothing to training, frame selection, epoch choice or threshold choice, and state the operating point before scoring.
**Depends on:** T-034, T-035, T-038
**Reviewed:** 2026-12-12 — confirm after T-038. The ticket still applies unchanged: the cohort comparison is still unmeasured and T-038 moved no field-v2 clip, range, label, split assignment or fingerprint, so the reserved test groups are still unspent. Only the reading of the static group changes: its per-group AP must be reported as a fixed-camera presence read on one wholly occluded and truncated macro track and must not be cited as static-camera, BRUV or deployment-view evidence ([static group caveat](../docs/field-v2-benchmark.md), [plan.json](../tools/annotate/field-v2/plan.json)). Previously reviewed 2026-12-11 — new ticket from T-027. No honest measurement of the cohort is possible on field-v1, whose reserved split has been spent, so this waits for the field-v2 benchmark.

## Context

T-035 builds the cohort; this ticket answers the question it exists for. The comparison must be
matched in optimizer updates and scored at one pre-registered operating point, because T-022 showed
that a single-seed advantage disappeared under seed variation and T-025 showed that quoting one fixed
confidence level can reverse a conclusion about coverage.

If the larger cohort does not lift the gates, that is the finding, and it moves the question from
data volume to data domain — the next step would be acquisition rather than review, and it becomes an
ownern decision on which sources may be licensed.
[Final-test gates](../docs/field-test-gates.md) ·
[Evaluation protocol](../docs/evaluation.md)
