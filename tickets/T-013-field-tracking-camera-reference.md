# T-013 — Measure field tracking and camera-reference error

**Status:** done
**Claimed:** 2026-12-09
**Completed:** 2026-12-09
**Evidence:** The [field audit](../docs/field-tracking.md) replayed one scored detection stream across four development recording groups. Both trackers measured HOTA 10.89% and IDF1 10.23%, with 31 of 208 reference instances matched and zero matched forecast-ready histories. The [audit record](../tools/annotate/field-v1/verification/tracking-audit.json) includes DetA, AssA, occlusion recovery, held-out landmark residuals, reference resets, and mantle-versus-box displacement. The report selects ByteTrack and an audited per-clip camera policy. `make check` passed 26 tests.
**Milestone:** M3
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/architecture.md
**Done when:** A development-cohort report compares ByteTrack and BoT-SORT with identical detector outputs, measures camera-reference quality against independently marked background landmarks, and quantifies how much visible-box centres move relative to marked mantle points on a reviewed subset. The report selects the tracker and camera policy for forecast evaluation.
**Verify:** Replay both tracker configurations from the same scored detector observations. Record HOTA with DetA and AssA, IDF1, identity switches and recovery after occlusion, together with landmark residuals, reference resets and forecast eligibility by camera mode. Report box-centre versus mantle displacement on intervals that include arm motion with a stationary mantle and body locomotion.
**Depends on:** T-008, T-010
**Reviewed:** 2026-12-09 — confirm the pilot checkpoint provides a common detector input for the two tracker comparisons on field-v1 development footage.

## Context

Use the first detector as the shared input so the association comparison can proceed independently from the detector upgrade experiment. Include moving-camera and static sequences. Reserve audit landmarks from transform fitting. Report periods in which background parallax or sparse features make the reference unreliable. The mantle annotations are diagnostic evidence for interpreting the existing box-centre forecasts.

[DeepSea MOT](https://arxiv.org/html/2509.03499v1) · [BoT-SORT paper](https://arxiv.org/abs/2206.14651) · [Davidson Seamount locomotion data](https://zenodo.org/records/10795493)
