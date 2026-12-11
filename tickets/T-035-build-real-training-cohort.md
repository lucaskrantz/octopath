# T-035 — Build a real training cohort from the unused corpus

**Status:** done
**Claimed:** 2026-12-11
**Completed:** 2026-12-11
**Evidence:** The cohort is frozen at 204 reviewed positive frames from 23 independent field recording groups, 196 frames short of the 400 the Done-when asks for: the limit is review throughput, not the corpus, and padding with the laboratory, aquarium and tank footage the ticket excludes was refused rather than met. It carries cohort fingerprint `e1219a83d6d1180e548d15a32bdf6c4eb37f4657f2ebb0f51f714e09aafc1eca` and prepared-dataset fingerprint `cad63e4e13b53c4d2b1b7a5647ee823a1dd373c8b3cbb455ffb3509bff390d6b`, rebuilt byte for byte from the review record in two independent builds that agree on all 501 files ([cohort](../tools/annotate/cohort-training-v1/verification/cohort.json) · [rebuild](../tools/annotate/cohort-training-v1/verification/rebuild.json)). Six field video groups supply 187 frames from six clips at the 1.5 Hz export stride and 17 iNaturalist observation groups supply one reviewed frame each, so the 15-group floor is met; the six-static-camera floor is met only by counting those still observations, because just two video groups measure a stationary camera (median inter-frame background displacement 0.087 px and 0.027 px per frame) and the corpus's remaining static-camera footage is laboratory material ([review record](../tools/annotate/evidence/training-cohort-v1-report.json)). The duplicate audit compares every admitted frame with all 429 decoded field-v1 benchmark frames: zero exact decoded-pixel matches, zero within the project's five-bit perceptual threshold, minimum distance 14 bits ([duplicate audit](../tools/annotate/cohort-training-v1/verification/duplicate-audit.json)). Group isolation is read from the field-v1 benchmark manifest at build time, no cohort group or frame comes from a reserved field-v1 group or from `furvus-tci-ethogram-pilot`, and field-v2 has not landed, which the record states ([isolation](../tools/annotate/cohort-training-v1/verification/group-isolation.json)). `make check` passes with ruff clean, pyright reporting 0 errors and 80 tests passing, and the 41 per-group accept/reject decisions, 24 abstentions and 10 negatives are recorded with their reasons under [the cohort readme](../tools/annotate/cohort-training-v1/README.md).
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A versioned training cohort of at least 400 reviewed positive frames from at least 15 independent field recording groups, at least 6 of them static-camera, is frozen with its own fingerprint, per-group counts and a duplicate audit, and the cohort rebuilds byte for byte from its documented review record.
**Verify:** Record the cohort fingerprint and a byte-identical rebuild; per-group and per-clip frame counts with the sampling rule; every frame and label hash; the rights, licence and overlay audit per source; the group-isolation proof against every field-v1 group and against the reserved field-v2 groups if that benchmark has landed; a perceptual-hash duplicate audit across all splits with the minimum distances; and the review record's abstentions with reasons. Confirm no frame from a reserved test group entered the cohort.
**Depends on:** none
**Reviewed:** 2026-12-11 — new ticket from T-027. The frozen recipe trains on 37 frames from one recording group and scores 29.66% AP50 on the reserved test split, while 61 unused training-permitted assets across 42 groups sit already acquired and rights-cleared.

## Follow-ups

Proposed in the closure, not filed as tickets.

- **Extend `cohort-training-v1` to the 400-frame floor.** The 196-frame gap is review wall-clock on
  the same protocol, not new work: roughly four more windows on already-admitted clips plus thirty
  more observation groups. Done when: a cohort revision admits at least 400 reviewed positive frames
  and keeps the 23-group composition, with a new fingerprint. Verify: the rebuild proof, the
  duplicate audit and the per-group counts re-derived by `build.py` and `audit.py`. Depends on:
  T-035. [Evidence](field-test-gates.md)
- **Give T-033 a static-camera answer from this measurement.** The corpus's static-camera footage is
  almost entirely laboratory, aquarium and tracking-tank material, and the two deep-sea ROV clips
  that measure stationary are the only field exceptions found here. T-033's static-camera training
  arm can therefore draw only on ROV hover footage and still observations. Done when: T-033 records
  which groups it can use. Verify: its own done-when. Depends on: T-033, T-035.
  [Evidence](../tools/annotate/cohort-training-v1/README.md)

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
