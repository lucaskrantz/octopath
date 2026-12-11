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

The reserved split deliberately carries a fixed-camera group, because the deployment failure is a
static/BRUV domain: T-027 measured 11.93% AP50 on a fixed bait camera against 77.80% on a deep-sea
clip. The corpus's wild static-camera footage outside field-v1 is exactly one group, a macro
brooding shot, and every other static group is laboratory, aquarium or market footage; that
rejection list and the reason for each entry live in the
[benchmark README](../tools/annotate/field-v2/README.md) and in `plan.json`.

## What it can and cannot measure

field-v2 can measure detection AP50 and AP50-95, per-group box behaviour in a fixed-camera den, in
a torch-lit ledge den and in a field den close-up, and tracking identity and association on 44
reserved frames. It cannot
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
