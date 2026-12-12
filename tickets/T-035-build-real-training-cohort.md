# T-035 — Build a real training cohort from the unused corpus

**Status:** done
**Claimed:** 2026-12-11
**Completed:** 2026-12-11
**Evidence:** The cohort is frozen at **213 admitted video frames from five video recording groups**, plus 17 single-frame iNaturalist observations reported separately and counted toward neither floor: 187 frames short of the 400-frame target and ten groups short of the fifteen-group floor, because the training-permitted field video outside the reserved benchmark is five groups holding 5.6 minutes — 345 frames at 1.5 Hz before any abstention — and not the 39.6 minutes the ticket premise attributed to the whole training-permitted corpus, the remainder being laboratory, aquarium, market, overlay-contaminated or close-up-only material, which is [T-033](T-033-add-static-camera-training-coverage.md)'s corpus finding. Broadcast overlays are painted out rather than tolerated: the flapjack logo at [T-018](T-018-remove-broadcast-overlays-from-hard-clips.md)'s recorded geometry is painted on 44 frames and the very-deep NOAA globe and OKEANOS EXPLORER 2016 caption on 43, two frames are excluded where a box reaches the painted caption, and `commons-noaa-new-octopus-speci-deep-waters` is dropped because its caption is drawn across the animal's labelled box in 38 of its 43 reviewed frames ([overlay handling](../tools/annotate/cohort-training-v1/verification/cohort.json)). Every admitted frame records its box provenance — 74 eye-native, 87 colour-extent, 69 propagated-camera — and 75 were re-inspected individually at native 1:1, a pass that forced four recorded corrections (asymmetric extent margins, a relaxed pale threshold, two re-measured keyframes, one abstained frame) and leaves 155 inspected at 0.5-0.75 scale, which the record states as a limitation rather than claiming as native verification ([review record](../tools/annotate/evidence/training-cohort-v1-report.json)). The cohort fingerprint is `425896474b9f071a229e152be9e93744c62d365f089ce9f671fcfb7abf73150f` and the prepared-dataset fingerprint `e159b439ed8f43878af979b88ee62a5f79bd5d8d6c1b3e3318afa35ee59e39e0`; two independent builds agree on all 553 files byte for byte, including the painted media each re-encoded independently, and a third rebuild refuses to differ from the committed manifest ([rebuild](../tools/annotate/cohort-training-v1/verification/rebuild.json)). The duplicate audit compares every admitted frame with all 429 decoded field-v1 benchmark frames (0 exact, 0 within the five-bit threshold, minimum distance 14 bits), group isolation is read from the benchmark manifest at build time with no cohort group reserved and field-v2 absent, and `make check` passes with ruff clean, pyright reporting 0 errors and 80 tests passing ([cohort readme](../tools/annotate/cohort-training-v1/README.md)).
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A versioned training cohort of every admissible positive frame the corpus's training-permitted field video can supply under this ticket's exclusion rules — measured at 213 video frames from five recording groups when the ticket closed — plus single-frame still observations reported separately and counted toward no floor, is frozen with its own fingerprint, per-group counts, a box-provenance audit and a duplicate audit, and the cohort rebuilds byte for byte from its documented review record. The corpus sets this ceiling rather than the review effort: excluding laboratory, aquarium, market, handling, night and watermarked footage leaves five field video groups holding 5.6 minutes, and one static video group.
**Verify:** Record the cohort fingerprint and a byte-identical rebuild; per-group and per-clip frame counts with the sampling rule; every frame and label hash; the rights, licence and overlay audit per source; the group-isolation proof against every field-v1 group and against the reserved field-v2 groups if that benchmark has landed; a perceptual-hash duplicate audit across all splits with the minimum distances; and the review record's abstentions with reasons. Confirm no frame from a reserved test group entered the cohort.
**Depends on:** none
**Reviewed:** 2026-12-11 — new ticket from T-027. The frozen recipe trains on 37 frames from one recording group and scores 29.66% AP50 on the reserved test split, while 61 unused training-permitted assets across 42 groups sit already acquired and rights-cleared.

## Follow-ups

Proposed in the closure, not filed as tickets.

- **Decide what the corpus can still give this cohort.** 213 of 400 video frames is the honest
  ceiling at 1.5 Hz with the abstention discipline this ticket sets: five field video groups, 5.6
  minutes, minus close-up and empty spans and the two overlay exclusions. Closing the gap means
  either accepting close-up frames whose animal crosses every frame edge, or acquiring new
  field footage, and neither is a labelling decision this ticket can make alone. Done when: the
  acquisition shortfall is either accepted or answered with new groups. Verify: the per-group
  inventory and the abstention reasons in the review record. Depends on: T-035, T-033.
  [Evidence](../tools/annotate/cohort-training-v1/README.md)
- **Give T-033 a static-camera answer from this measurement.** The corpus's static-camera footage is
  almost entirely laboratory, aquarium and tracking-tank material; of the five admitted field video
  groups exactly one measures a stationary camera (median inter-frame background displacement
  0.087 px per frame). T-033's static-camera arm can draw only on that clip and on still
  observations. Done when: T-033 records which groups it can use. Verify: its own done-when.
  Depends on: T-033, T-035. [Evidence](../tools/annotate/cohort-training-v1/README.md)
- **Re-inspect the 155 reduced-scale labels at native resolution before the next fit.** The
  provenance audit records which frames were only checked at 0.5-0.75 scale; a second pass at
  native resolution is the cheapest way to raise confidence in the mask-seeded boxes. Done when: the
  audit reports every admitted frame re-inspected at native 1:1 with any correction recorded.
  Verify: the updated `box_provenance` block and the unchanged cohort fingerprints. Depends on:
  T-035. [Evidence](../tools/annotate/evidence/training-cohort-v1-report.json)

## Reviewer note

The original target was 400 frames from 15 groups with 6 static video groups. That target was written from a metadata count of 61 training-permitted assets in 42 groups, which counted laboratory, aquarium, market and handling footage as available. Two tickets have since established that it cannot be met from this corpus: T-033 audited all 18 static-camera groups and rejected every one as non-field, and this ticket's own audit rejects 33 groups for the same family of reasons. The Done-when above now states the evidenced ceiling instead of a number that was never reachable, and the shortfall is recorded rather than absorbed. The cohort's value is that it is 5.7x the previous training volume across 5x the recording groups with a verified rebuild, not that it reached a target chosen from a metadata miscount.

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
