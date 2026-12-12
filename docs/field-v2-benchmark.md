# field-v2 benchmark and the single-spend rule

Field benchmark v2 is a frozen, group-based detection and tracking benchmark on wild octopus
footage from the existing corpus, reserved after field-v1's test split was spent. It exists
because [field-v1's reserved split](field-test-gates.md) has now been read twice: T-027 scored
detection and tracking on it and T-028 measured its forecast gate. Nothing honest remains to hold
out in field-v1, so any further detector, threshold or training-distribution change would be
selected against footage that has already been scored.

[Benchmark contents, splits and reproduction](../tools/annotate/field-v2/README.md) ·
[Frozen benchmark manifest](../tools/annotate/field-v2/verification/benchmark.json) ·
[Review record](../tools/annotate/evidence/field-v2-review.json)

## The single-spend rule

1. **The field-v2 test groups are unspent.** No detector, tracker or forecast model has been
   scored on `commons-eggs-of-giant-pacific-octopus` or `commons-giant-pacific-octopus-in-washington`
   or on any frame of the `field-v2-brooding-macro` and `field-v2-ledge-den` excerpts. T-034 froze
   the benchmark and stopped there.
2. **One spend, then spent.** The split may be scored exactly once, by one recorded run whose
   recipe, checkpoint, camera policy, operating points and report shape are fixed and committed
   *before* the run. The commit that pre-registers them must precede the first inference pass on
   test frames.
3. **After the spend the split is closed.** No threshold, checkpoint, recipe, calibration or
   camera policy may be selected, tuned, re-scored or re-read with the test numbers in hand. A
   second measurement on the same groups needs a new reserved benchmark, not a looser reading of
   this one.
4. **The spend is recorded.** The scoring ticket records the pre-registration commit, the run
   command, the run's fingerprint outputs, and the `spent` flag's transition in its own evidence.
   The frozen manifest keeps `reserved_split_rule.spent: false`; spending is recorded by the
   scoring ticket, and this file is not edited to imply reusability.
5. **Development data is not affected.** `commons-atlantic-white-spotted-vember-2026` and
   `commons-octopus` are development groups. They may be used for selection and calibration
   without spending anything.

## Composition

| Role | Groups | Frames | Camera modes |
| --- | ---: | ---: | --- |
| Train (carried from the frozen recipe) | 1 | 725 | 1 `moving` |
| Development | 2 | 38 | 2 `moving` |
| Final test (reserved) | 3 | 44 | 2 `moving`, 1 `static` |

The reserved split carries a fixed-camera group because the deployment failure is a
static/BRUV domain: T-027 measured 11.93% AP50 on a fixed bait camera against 77.80% on a deep-sea
clip. The corpus's wild static-camera footage outside field-v1 is exactly one group, a macro
brooding shot, and every other static group is laboratory, aquarium or market footage; that
rejection list and the reason for each entry live in the
[benchmark README](../tools/annotate/field-v2/README.md) and in `plan.json`. That one group is not
deployment-like static coverage, and the next section records why in full.

## The static test group cannot support a static-camera conclusion

`brooding-macro` on `commons-eggs-of-giant-pacific-octopus` (source frames 1500–1511) is the
split's only `static` group, and it is a wholly occluded and truncated track. All 12 reviewed
frames carry `occluded: true` and `truncated: true`; the single track's box covers 20.34%–23.59% of
the 1,920 × 1,080 frame (median 22.10%), reaches the bottom edge on all 12 frames and the left edge
on one (x1 0–55 px, y1 565–575 px, x2 890–950 px, y2 1,080 px); and the only separable octopus
tissue is arm web and sucker crowns behind a curtain of pale egg capsules, which is what T-034's own
[review record](../tools/annotate/field-v2/reviews/brooding-macro.json) says.

**The split's static coverage rests on that single wholly occluded and truncated track, and it
cannot support a static-camera conclusion.** Twelve frames of one animal at macro scale, occluded
in every frame and cut by two frame edges, carry no empty frame, no deployment-scale subject, no
unoccluded outline to test box extent against and no second static group to separate a camera effect
from a group effect. The evaluation protocol does not recover the group either: `docs/evaluation.md`
ignores predictions that overlap only *identity-ambiguous* ground truth at IoU 0.50 or higher, and
these 12 boxes carry `identity_ambiguous: false`, so the group is scored as ordinary ground truth
whatever a detector emits. Three independent reviews reached the same verdict from different
directions: [T-033](field-static-coverage.md) rejected the group as deployment coverage ("macro
close-up of an egg cluster ... no separable octopus outline"), T-035 excluded it for labelability
among its 33 excluded groups, and T-034's review records that only the arm web and sucker crowns are
separable.

**T-036, and any scoring ticket after it, must not read a static-camera result out of this group.**
Report its per-group AP as a fixed-camera presence read on one occluded, truncated macro track and
state that the reserved split carries no usable static-camera measurement, because for any claim
about static-camera or BRUV detection this corpus holds no footage outside field-v1's spent split —
[the static-coverage audit](field-static-coverage.md) rejected all 18 candidate static groups, and
the only usable field held views in the corpus are NOAA ROV stations that are already in the T-017,
T-018 and T-033 cohorts or in field-v1's reserved split. No detector, tracker or forecast model has
been scored on this group, so the correction costs the freeze nothing but this record.

## What it can and cannot measure

field-v2 can measure detection AP50 and AP50-95 per group in a torch-lit ledge den and in a field den
close-up, a fixed-camera presence read on the one occluded and truncated macro track described
above, and tracking identity and association on 44 reserved frames. It cannot measure static-camera
or BRUV detection, because its only `static` group is that macro track: one occluded, truncated
animal in one brooding den is not a deployment view. It also cannot
measure the empty-frame false-positive rate (no explicit negatives in the split), the small-object
stratum (the corpus's small-subject camouflage footage is already in the T-017/T-018 training
arms), forecast supply (its excerpts are under one second) or generalisation across many recording
groups (three test groups). Those limits are stated in the benchmark README and are the basis of the
proposed follow-ups in [T-034](../tickets/T-034-field-v2-benchmark.md).

## Disjointness

No field-v2 group appears in field-v1 or in any prior training, selection or calibration export.
The freeze records both checks in `verification/benchmark.json`: recording groups, source assets
and source media SHA-256 against field-v1's seven groups, and a scan of the twelve committed
verification records that name cohort membership for training, selection and calibration. The
duplicate audit over all 791 decoded benchmark frames finds no cross-split exact duplicate and a
minimum cross-split perceptual distance of 16 bits.
