# T-042 — Measure the BRUV cohort against its own held-out deployment

**Status:** done
**Claimed:** 2026-12-12
**Completed:** 2026-12-12
**Evidence:** Both arms ran the frozen RF-DETR Nano recipe at exactly 270 optimizer updates: the control 30 epochs × 9 minibatches on 37 field images (final `model`/`ema` digest `8be27a9a81649f67…`, `train_model` `5c56a47cd2a7f979…`) and the treatment 9 epochs × 30 minibatches on 120 images (37 field + 83 pre-registered, content-blind cohort frames; `46ea2c360491fc29…` / `91353d879677c951…`), under the operating point confidence 0.30 / IoU 0.50 pre-registered and committed at `6877e23` before any fit or score. The control reproduced the host instrument metric for metric at AP50 71.86%, AP50–95 51.37%, precision 95.97% and 119/208 boxes at 0.50 — inside the declared three-seed envelope (69.08–71.88%, 50.59–51.81%, 93.22–98.28%, 110–119 boxes) and identical to T-036's Linux control, while the published seed-42 values are 71.08% / 50.93% / 93.22% / 110. On held-out site 89 the control matched 1/46 boxes at 0.50 (AP50 0.34%, precision 2.50%) and the treatment 0/46 (AP50 0.33%, 3/46 at 0.10 with precision 0.93% against 3.57%), so the direction on the cohort's own deployment is null to slightly negative, one matched box down at the two high-confidence points in a 46-frame single-deployment sample. On the four field-v1 development recordings the treatment was clearly negative at the matched budget: AP50 33.18% against 71.86%, AP50–95 23.95% against 51.37%, confidence-0.50 recall 2/208 against 119/208 and confidence-0.30 recall 33/208 against 131/208, while its only rise at 0.10 (157/208 against 154/208) was bought with 1,446 false positives against 251, because the final-epoch rule scores update 270 while the trainer's best treatment epoch was update 120. Isolation is recorded in the [machine report](../tools/annotate/field-v1/verification/bruv-cohort-report.json): 0 site-89 or other held-out stems, assets or groups in training or frame selection, site 89 used for no training, selection, epoch, threshold or checkpoint choice, and 0 field-v2 frames, media, labels or scores read (only the reservation list's group and split fields were consulted by the existing T-039 builder); `make check` passes 95 tests and `tickets check --topic` passes 42 tickets.
**Follow-up:** Three follow-ups are proposed, not filed, each with its Done-when, Verify, dependencies and evidence in [the report](../docs/bruv-cohort-match.md#proposed-follow-ups): bound the one-box site-89 difference across at least three process seeds (depends on T-042, T-022); refit both arms at 540 updates to separate the treatment's convergence cost from its domain content (depends on T-042, T-021); and use all 114 cohort frames under a budget that keeps the arms matched (depends on T-042).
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
