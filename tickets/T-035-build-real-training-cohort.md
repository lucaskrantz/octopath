# T-035 — Build a real training cohort from the unused corpus

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A versioned training cohort of at least 400 reviewed positive frames from at least 15 independent field recording groups, at least 6 of them static-camera, is frozen with its own fingerprint, per-group counts and a duplicate audit, and the cohort rebuilds byte for byte from its documented review record.
**Verify:** Record the cohort fingerprint and a byte-identical rebuild; per-group and per-clip frame counts with the sampling rule; every frame and label hash; the rights, licence and overlay audit per source; the group-isolation proof against every field-v1 group and against the reserved field-v2 groups if that benchmark has landed; a perceptual-hash duplicate audit across all splits with the minimum distances; and the review record's abstentions with reasons. Confirm no frame from a reserved test group entered the cohort.
**Depends on:** none
**Reviewed:** 2026-12-11 — new ticket from T-027. The frozen recipe trains on 37 frames from one recording group and scores 29.66% AP50 on the reserved test split, while 61 unused training-permitted assets across 42 groups sit already acquired and rights-cleared.

## Context

The measured cause of the final-test failure is training-data volume and coverage, not
architecture or tuning. The frozen recipe trains on **37 prepared frames from one recording group**
(`furvus-tci-ethogram-pilot`), and it scores 29.66% AP50 on the reserved test split against a 75%
target — with the brooding clip at 77.80% and the 278 bait-camera boxes at 11.93%.

The corpus is not the constraint. Excluding the seven field-v1 groups and the one training group,
`data/manifests/media.json` holds **61 licence-verified assets with `training` in their permitted
uses, across 42 independent recording groups, totalling 39.6 minutes** — roughly 3,561 frames at
1.5 Hz before any review. That is an order of magnitude more material than the recipe uses, and it
is already acquired, rights-cleared and on disk. What is missing is reviewed labels.

Reject laboratory, aquarium, tank, market and microscope footage even where training-permitted: the
target domain is field and static-camera deployment. Prefer the material that resembles the measured
failure — static or BRUV-style cameras at distance, small subjects, natural or ROV lighting — while
keeping enough moving-camera variety that the four field-v1 development recordings do not regress.

This ticket stops at the frozen cohort. Training on it and measuring the gain against a reserved
split is T-036, so the data work is not blocked behind a benchmark freeze.
[Final-test gates](../docs/field-test-gates.md) ·
[Dataset and licences](../docs/dataset.md) ·
[Annotation protocol](../docs/annotation.md)
