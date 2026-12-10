# T-020 — Harvest explicit empty-interval negatives and measure false-positive control

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-10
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
