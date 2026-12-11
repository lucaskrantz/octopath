# T-033 — Add static-camera training coverage for the bait-camera failure

**Status:** done
**Claimed:** 2026-12-11
**Completed:** 2026-12-11
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A matched-optimizer-update RF-DETR Nano comparison fits the frozen video-only recipe with and without reviewed static-camera training frames harvested from training-permitted recording groups disjoint from every field-v1 group, and reports whether per-clip AP50 on a held-out static-camera recording and the small-object stratum improve without losing development performance.
**Verify:** Record the cohort fingerprint, every frame and label hash, the group-isolation proof, the rights and overlay audits, and a perceptual-hash duplicate check against every decoded field-v1 frame. Report both arms' weight digests, matched optimizer-update counts, per-clip AP50 and AP50-95, the operating points at 0.50 and 0.10, the small (<=1% area) and camouflage strata, empty-frame false positives and the development control reproduction.
**Depends on:** T-027
**Reviewed:** 2026-12-11 — new ticket from T-027. The final-test measurement located the failure in static cameras: 278 bait-camera boxes at 11.93% AP50 against 77.80% for the brooding clip, with the frozen recipe training on a single recording group.
**Evidence:** The corpus audit enumerated all 30 static-camera assets in 21 recording groups and rejected all 18 groups / 27 assets that are disjoint from field-v1: every one is laboratory, aquarium, ultrasound or macro footage, and six are also below the usable resolution bar, each reason recorded in [the review evidence](../tools/annotate/evidence/static-coverage-report.json). Because no field static camera exists outside the reserved split, the comparison was measured on the nearest deployment-like field view — 23 reviewed held-view seabed frames from two NOAA ROV groups (`commons-noaa-very-deep-ghostli--moana-2016` 22 frames, `commons-noaa-graneledone-boreo-ca-seafloor` 1) — with `commons-noaa-flapjack-octopus-seafloor` held entirely out, both arms fitted at exactly 270 optimizer updates (37 // 4 = 9 × 30 epochs; 60 // 4 = 15 × 18 epochs) and scored at T-021's final-epoch checkpoint. The control reproduced the published instrument exactly before any supplemented number was read: AP50 71.08%, AP50–95 50.93%, recall 110/208 at 0.50, weight digests `1d8b3431a645d4e5…` / `f1808706389ff5d1…` / `1d8b3431a645d4e5…`, `ema_updates` 270. The supplement loses badly: development AP50 34.91% (AP50–95 25.03%, 1/208 boxes at 0.50, 114/208 at 0.10 with 93 empty-frame false positives against 37) and the held-out clip falls from 1.19% to 0.34% AP50 with no box matched at 0.50 in either arm and the control's single 0.10 match gone in the supplement, so neither the held-out static-view read nor the small stratum improves and development performance is lost; the small stratum is 0/3 in both arms and the held-out references bottom out at 1.3% area. Group isolation, rights, overlay clearance and a perceptual-hash duplicate check over all 1,154 decoded field-v1 frames (zero overlaps, zero near-duplicates, minimum cross-clip distance 14 bits) are recorded in [the cohort](../tools/annotate/field-v1/verification/static-coverage-cohort.json) and [the report](../tools/annotate/field-v1/verification/static-coverage-report.json); only process seed 42 was fitted before the wall-clock budget ran out, which the report states rather than glosses. [Report](../docs/field-static-coverage.md)
**Follow-up:** Three gaps are proposed, not filed, in [the report](../docs/field-static-coverage.md#follow-ups): acquire field static-camera footage resembling the bait camera so the hypothesis becomes testable (depends on T-033, T-027); refit both arms under at least three process seeds to bound the development cost this single fit measured (depends on T-033, T-022); and re-derive per-asset camera modes to record where a moving-camera clip actually holds station, because six of the nine deployment-like field clips are labelled `moving` and had to be re-inspected by hand (depends on T-013).

## Context

The final-test measurement located the failure precisely: the brooding clip reaches 77.80% AP50
while the 278 bait-camera boxes reach 11.93%, and the frozen recipe trains on a single
recording group (37 prepared frames from `furvus-tci-ethogram-pilot`). Static cameras are
therefore the least-covered part of the deployment domain, and 0 of 28 small boxes matched at
either operating point.

The corpus already holds the material: 18 static-camera recording groups carry `training` in
their permitted uses and are disjoint from all seven field-v1 groups. Harvest from those, and
reject laboratory, aquarium and market footage even when it is training-permitted, because the
target domain is the field. Hold one static-camera recording back from training so the
comparison has an untouched per-clip read.
[Final-test gates](../docs/field-test-gates.md) ·
[Camera modes](../docs/camera-modes.md)
