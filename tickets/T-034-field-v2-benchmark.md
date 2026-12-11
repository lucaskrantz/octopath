# T-034 — Freeze a field-v2 benchmark with an unspent reserved test split

**Status:** done
**Claimed:** 2026-12-11
**Completed:** 2026-12-11
**Evidence:** field-v2 freezes five new wild recording groups: `commons-atlantic-white-spotted-vember-2026` and `commons-octopus` in development, and the reserved test groups `commons-eggs-of-giant-pacific-octopus` (the corpus's only untrained wild `static` group), `commons-giant-pacific-octopus-in-washington` (a small partly hidden animal under a ledge in torch light) and `commons-octopus-vulgaris-poulpe-commun` (a den close-up), on top of the frozen recipe's carried training asset. 82 of the 807 decoded benchmark frames are newly reviewed here: development 38 frames in 2 groups with 2 `moving` modes, test 44 frames in 3 groups with 2 `moving` and 1 `static`, 82 reviewed boxes, 0 explicit negatives and 0 unresolved-presence frames, with every box keyframe read off a one-to-one pixel crop and every excerpt frame inspected in consecutive order ([review record](../tools/annotate/evidence/field-v2-review.json), [frozen benchmark](../tools/annotate/field-v2/verification/benchmark.json)). Disjointness is proven twice in the freeze: no field-v1 recording group, source asset or source SHA-256 overlaps, and none of the test groups appears in the twelve committed training, selection or calibration exports, with a control run that fails on `commons-caribbean-dwarf-octopus-260622` as it should ([candidate audit](../tools/annotate/field-v2/plan.json) rejects 17 laboratory, aquarium or market static groups, 6 spent field-v1 groups, 4 already-trained groups, 4 overlay clips and 2 inseparable ones). `octopus data validate --require-splits` reports zero errors ([quality.json](../tools/annotate/field-v2/verification/quality.json)), the duplicate audit finds zero cross-split exact matches over all decoded frames and minimum cross-split perceptual distances of 16, 18, 22 bits, and the fingerprints are benchmark `5c286a00755b56af432f80757500a8063778ba7f5ff891ac5cdd572f9b17f372` and split `2438d2ebe1c8a02e63187d4e79c2bb11955d26850eca051c89f094104764c9c2`. No detector, tracker or forecast model was run on any field-v2 frame: freezing is the deliverable and the [single-spend rule](../docs/field-v2-benchmark.md) makes spending a separate recorded run. The review is a single agent session without a blind second pass, so the manifest records `review_independence: single agent session; no blind second reviewer` and no disagreement count instead of a zero.
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A field-v2 benchmark freezes independently reviewed recording groups drawn from the existing corpus, disjoint from every field-v1 group and from field-v2's own training and development groups, with a reserved test split that has never been scored, and a written rule that the split may be spent exactly once.
**Verify:** Record the group assignments and the disjointness proof, per-group reviewed frame counts, the adjudication and abstention record, the benchmark and split fingerprints, a validity run of `octopus data validate --require-splits` with zero errors, a perceptual-hash duplicate audit across splits, and proof that no field-v2 test group appears in any prior training, selection or calibration export.
**Depends on:** T-010, T-027
**Reviewed:** 2026-12-11 — new ticket from T-027 and T-028. field-v1's reserved test split has been spent by both measurements, so no honest held-out evaluation remains and T-033 will move the training distribution.

## Context

field-v1's reserved test split has been spent: T-027 scored it and T-028 measured its forecast
gate. It cannot be re-tuned or re-read, which is exactly why it was reserved. Any further
detector comparison therefore has no honest held-out measurement left, and T-033 will change
the training distribution.

field-v2 does not need new footage. The corpus holds 49 recording groups and field-v1 uses 7,
so fresh independent groups exist. What it needs is the same review discipline field-v1 had:
adjudicated presence, explicit negatives, group-based splits, a frozen fingerprint, and the
discipline that the test groups are never touched until a recorded single spend.
[Field-v1 benchmark](../tools/annotate/field-v1/README.md) ·
[Evaluation protocol](../docs/evaluation.md)

## Follow-ups

Proposed, not filed.

- **Blind second review of the field-v2 test groups before the spend.** field-v2 has one agent
  review pass and no reviewer-disagreement count, while field-v1 paired its first pass with a
  separate blind session and recorded 151 disagreements. Done when: a reviewer that never saw the
  first pass adjudicates every `field-v2-brooding-macro`, `field-v2-ledge-den` and `field-v2-den-macro` frame, the
  disagreements are recorded, and any extent difference is adjudicated from the footage. Verify: the
  second-pass records, the disagreement ranges and an unchanged or republished split fingerprint.
  Depends on: T-010. [Evidence](../tools/annotate/evidence/field-v2-review.json)
- **Acquire wild fixed-camera footage with small subjects and empty intervals.** field-v2's reserved
  split has one static group whose animal fills a third of the frame, no negatives and no
  small-object stratum, because the corpus's small-subject camouflage group is in the T-017/T-018
  training arms and its only untrained wild empty intervals are in the T-020 negatives. Done when:
  at least three wild fixed-camera or BRUV recording groups with sub-1%-area animals and reviewed
  empty intervals exist in the corpus and are disjoint from every training arm. Verify: the rights
  and overlay audits, the duplicate audit against every decoded benchmark frame and a reviewed
  negative count per group. Depends on: T-023, T-034. [Evidence](../docs/field-v2-benchmark.md)
- **Score field-v2 once, under a pre-registered recipe.** The split is frozen and unspent; scoring
  is a separate ticket with its own pre-registration commit. Done when: one recorded run fixes the
  recipe, checkpoint, camera policy and operating points in a commit that precedes the first test
  inference, reports per-group AP50/AP50-95 and tracking, and marks the split spent. Verify: the
  pre-registration commit, the run fingerprints, the per-group counts and the spent flag. Depends on:
  T-034, T-027, T-033.
