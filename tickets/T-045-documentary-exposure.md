# T-045 — Test whether more updates recover documentary development performance

**Status:** done
**Completed:** 2026-12-17
**Evidence:** The [pre-registered](../tools/annotate/video-v1/verification/exposure-plan.md) [exposure diagnostic](../docs/documentary-exposure.md) verified the original 270-update fits and the new 900-update checkpoint with identical initialization, seed, validation images and scoring rows. AP50 fell from 51.24% to 30.99% against 71.86% for control. Recall recovered 6.73 points but remained 43.27 points behind control. The [report](../tools/annotate/video-v1/verification/exposure.json) rebuilt twice byte for byte. No reserved groups entered the run. `make check` passed 138 tests with one deselected. No new ticket is needed because T-053 already covers seed variation and both budgets on the curated pool.
**Milestone:** M2
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/documentary-comparison.md
**Done when:** Compare T-044's 120-image treatment at nine and 30 epochs with the original 30-epoch control. Quantify how much of the development AP50 and recall loss remains after both recipes have made 30 passes over the original images. Report the extra compute separately.
**Verify:** Pre-register the comparison. Verify identical T-044 inventory, seed, initialization, validation set and scoring rows. Confirm 900 updates for the longer arm and 270 for each original arm. Report final checkpoint digests, per-clip and pooled AP50, precision, recall and empty-frame false detections at 0.30 confidence and 0.50 IoU. Check that no reserved group enters the run.
**Depends on:** T-044
**Reviewed:** 2026-12-14 — new ticket after T-044. The larger training set reduced exposure to the original images.

## Context

[T-044](../docs/documentary-comparison.md) lost 20.62 AP50 points at matched updates.
The longer schedule changes both exposure and compute. Label it as a diagnostic and keep
the matched-update result intact.
