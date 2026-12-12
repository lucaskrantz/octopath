# T-042 — Measure the BRUV cohort against its own held-out deployment

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-12
**Milestone:** M6
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A matched-optimizer-update RF-DETR Nano comparison trains one arm on the field corpus alone and one arm on the field corpus plus the T-039 BRUV cohort, and reports detection AP50, AP50-95, precision and recall at a pre-registered operating point plus 0.50 and 0.10, and the small and camouflage strata, on the cohort's own held-out deployment (site 89) and on the four field-v1 development recordings, with the direction of the change stated plainly.
**Verify:** Record both arms' weight digests, matched optimizer-update counts and the exact scheduling arithmetic; the pre-registration commit for the operating point; the control's reproduction of the published development metrics within the declared seed envelope; per-clip and aggregate results on held-out site 89 and on the four development recordings; proof that site 89 and the other held-out sites contributed nothing to training, frame selection or epoch choice; and confirmation that the reserved field-v2 split was not read.
**Depends on:** T-039
**Reviewed:** 2026-12-12 — new ticket from T-039. The cohort held out an entire deployment as a test split precisely so this comparison could be made without spending field-v2.

## Context

T-039 froze 160 positive frames from 8 independent deployments and held out **site 89 as a 46-frame
test split**, never trained on. That is the honest measurement this project has been missing: the
first time a detector trained partly on deployment-like footage is judged on deployment-like footage
it has never seen.

T-036 could not deliver this. It tests the T-035 cohort, which came from the laboratory-heavy corpus,
and it correctly refused to spend the reserved field-v2 split after its control missed the published
instrument by 71.86% versus 71.08% — inside the project's own three-seed spread, so a host-portability
effect rather than a broken recipe. The supervisor ruling is that field-v2 stays unspent until a
recipe worth confirming exists; this comparison uses the BRUV cohort's own holdout instead.

**Report the direction honestly.** Site 89 is 46 frames from one deployment, so the confidence
interval is wide and a null result is entirely possible. What matters is whether training on
deployment-like footage moves recall on deployment-like footage at all — that is the question every
negative result in this repository has been circling.
[BRUV cohort](../docs/bruv-cohort-v1.md) ·
[Final-test gates](../docs/field-test-gates.md) ·
[Seed variance](../docs/field-overlay-free-seed-variance.md)
