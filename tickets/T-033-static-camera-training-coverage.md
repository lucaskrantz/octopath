# T-033 — Add static-camera training coverage for the bait-camera failure

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A matched-optimizer-update RF-DETR Nano comparison fits the frozen video-only recipe with and without reviewed static-camera training frames harvested from training-permitted recording groups disjoint from every field-v1 group, and reports whether per-clip AP50 on a held-out static-camera recording and the small-object stratum improve without losing development performance.
**Verify:** Record the cohort fingerprint, every frame and label hash, the group-isolation proof, the rights and overlay audits, and a perceptual-hash duplicate check against every decoded field-v1 frame. Report both arms' weight digests, matched optimizer-update counts, per-clip AP50 and AP50-95, the operating points at 0.50 and 0.10, the small (<=1% area) and camouflage strata, empty-frame false positives and the development control reproduction.
**Depends on:** T-027
**Reviewed:** 2026-12-11 — new ticket from T-027. The final-test measurement located the failure in static cameras: 278 bait-camera boxes at 11.93% AP50 against 77.80% for the brooding clip, with the frozen recipe training on a single recording group.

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
