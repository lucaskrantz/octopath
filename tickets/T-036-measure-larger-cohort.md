# T-036 — Measure whether the larger training cohort lifts the final-test gates

**Status:** superseded
**Superseded by:** T-059
**Milestone:** M6
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A matched-optimizer-update RF-DETR Nano run trained on the T-035 cohort reports whether AP50 on the field-v2 reserved test groups improves over the 37-frame single-clip recipe, at a single pre-registered operating point, with both arms fitted and scored under the same rule.
**Verify:** Record both arms' weight digests and matched optimizer-update counts, the control's reproduction of the published 71.08% AP50 on the four field-v1 development recordings, and per-clip AP50, AP50-95, precision and recall at 0.50 and 0.10, the small and camouflage strata, empty-frame false positives and matched tracking instances on the field-v2 test groups. Confirm the test groups contributed nothing to training, frame selection, epoch choice or threshold choice, and state the operating point before scoring.
**Depends on:** T-034, T-035, T-038
**Reviewed:** 2026-12-17 — Owner retired this comparison. Both arms completed 270 updates on Linux. Development AP50 fell from 71.86% to 65.35% and the control missed its pre-registered gate. Field-v2 remains unspent. [T-059](T-059-field-v2-confirmation.md) reserves it for a stronger model after T-053. [T-060](T-060-cross-host-benchmark.md) covers cross-host rebuilds.

## Guard verification

On 2026-12-17 the runner was changed to check both fit records and revalidate the
field-v1 control before either arm can score or replay field-v2. Previously a treatment
checkpoint alone could reach those commands. The [regression tests](../tests/unit/test_cohort_gate.py)
exercise both arms and both commands, the published scores, and failures in AP50 or match count.
`make check` passed 92 tests with one opt-in case deselected. No field-v2 frames were read.
This fixes the bypass and protects the reservation.

## Attempt record

The comparison was pre-registered in commit `c3e9254` before any field-v2 frame was decoded:
[the pre-registration](../tools/annotate/field-v2/verification/cohort-arm-preregistration.json) fixes
the two arms at 270 optimizer updates (37 images x 30 epochs x 9 minibatches against 216 images x 5
epochs x 54 minibatches, where 216 = 179 pre-registered cohort frames + the control's 37), the
operating point at confidence 0.50 with IoU 0.50 matching (confidence 0.10 also reported), the
clip-independent `auto` camera policy and the report shape. The 179 cohort frames come from a
test-blind proportional allocation over the five admitted video groups (15 `atlantic-white-spotted`,
25 `caribbean-dwarf`, 37 `flapjack`, 36 `very-deep`, 66 `figshare-1558261`); the other 34 admitted
video frames and all 17 still observations are excluded by the update-divisibility arithmetic. 15
of the 179 come from `commons-atlantic-white-spotted-vember-2026`, a field-v2 development group, so
the development read would be partly in-sample for the treatment arm; the reserved test groups are
untouched.

The committed benchmark installers could not rebuild on this Linux x86-64 host: PyAV's FFmpeg
YUV->BGR conversion differs from the Apple M3 host's by a median of one grey level, so every
decoded-pixel hash differs while every clip, source range, label fingerprint, split assignment and
count is identical. The host rebuilt structure-identical datasets locally (field-v1
`f16b6bd1…` against `0ab35cee…`, field-v2 `98d5fdb5…` against `5c286a00…`, cohort `db5f8d39…`
against `42589647…`, each difference only pixel-derived hashes) and the 252 reviewed field-v1
development rows fingerprint identically to T-021 (`dc31f86b…`).

The video-only control then fitted the declared 270-update schedule in 1,782 s and reached AP50
71.86%, AP50-95 51.37%, precision 95.97% and 119/208 recall at confidence 0.50, against the
published 71.08%, 50.93%, 93.22% and 110/208. Eight of the nine extra matches are in `reef-exit`,
which the published control matches 103 times against this fit's 111. The weight digests
(`8be27a9a…` model and EMA, `5c56a47c…` training model) differ from T-021's. The pre-registered
instrument gate failed, so the control wrote no run record and the operators skipped
reserved scoring; the reserved split was not spent, and no field-v2 frame was decoded by either arm
([diagnostic](../tools/annotate/field-v2/verification/cohort-arm-instrument-diagnostic.json),
[attempt record](../docs/field-v2-cohort-run.md)).

## Development side-read after the decision

Once the owner question was committed, the treatment arm was fitted too, so the owner has a
development data point. Both arms ran the pre-registered rule on this host and were scored on the
field-v1 development split (252 reviewed frames, 44 explicit negatives), which is development data
and not the field-v2 gate. At the matched 270 updates the cohort arm reaches AP50 65.35% and 89
confidence-0.50 matches against the control's 71.86% and 119, with 25 fewer boxes in `reef-exit`;
it leads only at confidence 0.10 recall (167 against 154) at 15.90% precision against 38.02% and
152 empty-frame false positives against 55, and matches nine camouflage boxes at 0.10 against one.
The fit took 1,801 s and its own validation selected epoch 3 of 5. This matches T-021's convergence
finding — a larger per-epoch cohort converges more slowly under a fixed update budget — so nothing
measured here suggests the cohort lifts the configured operating point, and the split remains unspent ([numbers](../tools/annotate/field-v2/verification/cohort-arm-instrument-diagnostic.json)).
