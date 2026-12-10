# Checkpoint selection in the supplemented field-v1 arms

Hold checkpoint selection fixed and both supplements shrink, but neither closes. Re-scored at
the end of the same 270 optimizer updates instead of at the development-selected epoch, the
overlay-free hard-clip arm's confidence-0.50 recall rises from 34.13% (71 of 208) to 48.56%
(101 of 208) against 52.88% for the video-only control, so its deficit falls from 39 matched
boxes to nine, while the empty-interval-negative arm rises from 0 to 16 boxes at 94.12%
precision and from 0 to 34 ByteTrack-matched instances. What the selection does not explain is
the rest: the hard-clip arm's confidence-0.10 operating point moves away from the control on
precision, recall and empty-frame false positives, its four extra camouflage matches disappear,
and its tracker still matches 117 instances and 66 forecast-ready histories against 128 and 71;
the negative arm still misses every forecast-ready history and 94 of the control's 110
confidence-0.50 boxes. [T-018 repeat](field-hard-clip-overlays.md) ·
[T-020 negatives](field-empty-intervals.md) · [Seed spread](field-hard-clip-seed-variance.md) ·
[Paired metrics](../tools/annotate/field-v1/verification/checkpoint-selection-report.json)

## The confound and the rule that removes it

Both supplements were scored at a development-selected checkpoint that stopped well inside their
budget. The overlay-free arm selected epoch 5 of 15, which is optimizer update 90 of 270, and the
empty-interval arm selected epoch 3 of 15, which is update 54. The video-only control selected
epoch 30 of 30, its last update. The comparison those reports published therefore measured the
supplements after a third and a fifth of the training the control received, on top of the
supplement itself.

This study resolves the selection with one rule for every arm: **score the checkpoint saved at
the end of the last scheduled epoch** (`training/weights/last.pt`). No development-selected
checkpoint is consulted for the matched-update comparison, so no arm can be scored before the end
of its budget and no arm can stop earlier than another. The rule is fair to both arms because it
removes the choice rather than moving it: the arm that used to stop at update 90 is now measured
at update 270 like its control, and the control's own development peak was already its final
epoch, so its numbers do not move at all. The development-selected checkpoint is still scored and
reported for every fit, because that is the number T-018 and T-020 published and the reproduction
check has to be able to see it.

The secondary arm keeps the design T-017 used for its equal-epoch rerun and is labelled the same
way. The supplements run the control's 30-epoch schedule at their own 18 minibatches, which is
540 optimizer updates against the control's 270, so it is not a matched-update comparison and is
reported separately. Even that arm still *selects* epoch 5 and epoch 3: the weights at that epoch
are identical in the 15-epoch and the 30-epoch fits (digest `4f9db3d570078b89…` and
`433fb292f5403b31…` both times), so training longer does not move the selection, only the
final-epoch rule does.

| Fit | Cohort | Schedule | Optimizer updates | Selected epoch | Final epoch | Weights digest of the two checkpoints (first 16 hex digits) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Video only | T-014 recipe | 30 epochs × 9 minibatches | 270 | 30 | 30 | `1d8b3431a645d4e5` / `1d8b3431a645d4e5` |
| Video + 37 overlay-free hard frames | T-018 | 15 epochs × 18 minibatches | 270 | 5 | 15 | `4f9db3d570078b89` / `0374254f194b9070` |
| Video + 38 empty-interval negatives | T-020 | 15 epochs × 18 minibatches | 270 | 3 | 15 | `433fb292f5403b31` / `db4a649e9cd35ab8` |
| Video + 37 overlay-free hard frames, equal schedule | T-018 | 30 epochs × 18 minibatches | 540 | 5 | 30 | `4f9db3d570078b89` / `7b5a58fd8dbbd0c6` |
| Video + 38 empty-interval negatives, equal schedule | T-020 | 30 epochs × 18 minibatches | 540 | 3 | 30 | `433fb292f5403b31` / `0e9e0456c1f319a9` |

Each digest is the SHA-256 of every tensor name, shape and float64 payload in the checkpoint's
`model` group, so it identifies the weights rather than the file: the saved payload embeds the
run's absolute dataset and project paths, and the control's file hash differs from T-014's,
T-017's, T-018's and T-020's while its digest `1d8b3431a645d4e5…` is the same as the seed-42
control row in the seed study. [Seed variance](field-hard-clip-seed-variance.md)

## Instrument check

The control reproduces its published numbers at metric level and at weight level. Its development
scores are identical to T-018's control quality, per-clip records and observation hash and to
T-014's, its validator run selected epoch 30 with AP50 64.87% and AP50–95 47.87% exactly as in
T-014, T-017 and T-018, and its development AP50 is 71.08%, AP50–95 50.93% and its confidence-0.50
recall 110 of 208, which is the value this ticket's instrument check requires. Its ByteTrack replay
also reproduces the audited control: 128 matched instances, 71 matched forecast-ready histories,
and the same suppression counts of 12 camera-unreliable, 50 insufficient-history, 8 unconfirmed
and 32 lost.

Both supplemented fits reproduce the report they were published in. Scoring the
development-selected checkpoint again gives T-018's and T-020's development quality, per-clip
records and observation hash exactly, at the same selected epochs 5 and 3 and the same validator
metrics; only the checkpoint file hash differs, for the reason above. Nothing else was varied:
both cohorts were rebuilt through their own `prepare` paths and compared byte for byte against the
committed JSON, all five fits start from the same SHA-256-pinned RF-DETR Nano COCO weights at 384
pixels with the DINOv2 encoder frozen, AdamW at 0.0001, batch four, and the process seed at 42, and
`patience` equals the epoch budget so no fit can stop early. The resolved trainer options differ
between the control and the two matched-update fits only in `epochs` and `patience` (30 against
15) and not at all between the control and the two equal-schedule fits.

## Matched-update results

Every number below scores the same 252 reviewed development frames, including the 44 explicit
negatives, at confidence 0.50 and 0.10 with IoU 0.50.

| Metric | Video only, update 270 | Hard clips, update 270 | T-018: hard clips, update 90 | Empty negatives, update 270 | T-020: empty negatives, update 54 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AP50 | 71.08% | 66.93% | 68.04% | 60.34% | 61.45% |
| AP50–95 | 50.93% | 43.41% | 51.37% | 46.92% | 46.90% |
| Precision at 0.50 | 93.22% | 100.00% | 97.26% | 94.12% | no detection above 0.50 |
| Recall at 0.50 | 52.88% (110/208) | 48.56% (101/208) | 34.13% (71/208) | 7.69% (16/208) | 0.00% (0/208) |
| False positives on 44 empty frames at 0.50 | 1 | 0 | 0 | 0 | 0 |
| Small boxes matched at 0.50 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.50 | 0/22 | 0/22 | 0/22 | 0/22 | 0/22 |
| Precision at 0.10 | 41.53% | 30.08% | 35.21% | 85.29% | 98.95% |
| Recall at 0.10 | 73.08% (152/208) | 68.27% (142/208) | 72.12% (150/208) | 55.77% (116/208) | 45.19% (94/208) |
| False positives on 44 empty frames at 0.10 | 37 | 54 | 46 | 11 | 0 |
| Small boxes matched at 0.10 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.10 | 1/22 | 0/22 | 5/22 | 0/22 | 0/22 |

The confidence-0.50 recall gap of the overlay-free arm is mostly selection. Thirty of the 39
missing boxes come back at update 270, and only nine are still missing: reef-exit −2 matches,
observatory-kelp −1 and mimic-reappearance −6, per-clip AP50 94.52%, 13.39% and 54.76% against
95.42%, 26.59% and 46.87% for the control. Nothing else about that arm improves. Precision at
0.50 moves further above the control, 97.26% to 100.00% against 93.22%; AP50–95 falls from 51.37%
to 43.41%, which drops below the control's 50.93% and gives back the one metric T-018 reported as
improved; the confidence-0.10 operating point moves away from the control on precision (35.21% to
30.08% against 41.53%), on recall (72.12% to 68.27% against 73.08%) and on empty-frame false
positives (46 to 54 against 37); and the four camouflage matches that T-018 reported as a surviving
gain disappear entirely, 5 to 0 against the control's 1. At 0.10 the remaining gaps are reef-exit
−2, observatory-kelp −3, red-sea-camouflage −4 and mimic-reappearance −1 boxes.

The empty-interval arm moves toward the control on almost every counted quantity and still ends
far away. Its confidence-0.50 point stops being switched off: 16 matched boxes at 94.12% precision
instead of none, so precision now sits within a point of the control's 93.22%. Its confidence-0.10
operating point moves toward the control on all three counted fields — precision 98.95% to 85.29%
against 41.53%, recall 45.19% to 55.77% against 73.08%, and empty-frame false positives 0 to 11
against 37 — which says the epoch-3 checkpoint was over-suppressed at 0.10 rather than
miscalibrated in one direction only. Yet 94 of the control's 110 confidence-0.50 boxes are still
missing — 87 of them in reef-exit, where the control matches 103 boxes and this arm 16, and the
other seven in the three remaining recordings, where the control matches 1, 0 and 6 and this arm
none. Finishing the budget returns 16 boxes and leaves 94 missing. The small stratum still holds
three boxes and no fit in this series has matched one, so it carries no evidence either way.

## The equal-schedule arm

Reported separately, as T-017 did for its equal-epoch rerun: the supplements run the control's
30-epoch schedule at 18 minibatches, so they spend 540 optimizer updates against the control's 270
and this is not a matched-update comparison.

| Metric | Video only, 30 epochs (270 updates) | Hard clips, 30 epochs (540 updates) | Empty negatives, 30 epochs (540 updates) |
| --- | ---: | ---: | ---: |
| AP50 | 71.08% | 67.83% | 61.26% |
| AP50–95 | 50.93% | 41.32% | 46.03% |
| Precision at 0.50 | 93.22% | 97.46% | 100.00% |
| Recall at 0.50 | 52.88% (110/208) | 55.29% (115/208) | 18.27% (38/208) |
| False positives on 44 empty frames at 0.50 | 1 | 0 | 0 |
| Precision at 0.10 | 41.53% | 37.37% | 87.50% |
| Recall at 0.10 | 73.08% (152/208) | 69.71% (145/208) | 53.85% (112/208) |
| False positives on 44 empty frames at 0.10 | 37 | 25 | 6 |
| Small boxes matched at 0.50 | 0/3 | 0/3 | 0/3 |
| Small boxes matched at 0.10 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.50 | 0/22 | 0/22 | 0/22 |
| Camouflaged boxes matched at 0.10 | 1/22 | 0/22 | 0/22 |

Doubling the overlay-free arm's optimizer updates takes it past the control at confidence 0.50:
115 matched boxes at 97.46% precision against 110 at 93.22%, with reef-exit at 112 against 103 and
three mimic-reappearance boxes back. It does not become a better ranker — AP50–95 falls further,
to 41.32% — and it still matches no camouflage box. The negative arm gains far less from the same
extra budget, 38 boxes at 100.00% precision (18.27% recall), and its confidence-0.10 point recovers
to 53.85% recall at 87.50% precision. Read this arm only as a bound on what the missing updates
were worth, not as evidence that either supplement helps: its budget is twice the control's, and
the control was not run to 540 updates.

## Tracking continuity

ByteTrack replays the four development recordings under the audited per-clip camera policy from
T-013 with the tracking audit's own instrument, so every column is measured the same way.

| Fit | Rule | Matched instances | Matched forecast-ready histories | Suppression reasons |
| --- | --- | ---: | ---: | --- |
| Video only | selected = final | 128 | 71 | 12 camera-unreliable, 50 insufficient-history, 8 unconfirmed, 32 lost |
| Hard clips, update 270 | final epoch | 117 | 66 | 3 camera-unreliable, 50 insufficient-history, 20 lost |
| Hard clips, update 90 | development-selected | 117 | 66 | 3 camera-unreliable, 50 insufficient-history, 2 unconfirmed, 20 lost |
| Empty negatives, update 270 | final epoch | 34 | 0 | 34 insufficient-history, 3 unconfirmed, 19 lost |
| Empty negatives, update 54 | development-selected | 0 | 0 | no track formed |
| Hard clips, 540 updates | final epoch | 123 | 72 | 6 camera-unreliable, 50 insufficient-history, 3 unconfirmed, 20 lost |
| Empty negatives, 540 updates | final epoch | 60 | 0 | 60 insufficient-history, 5 unconfirmed, 39 lost |

The overlay-free arm's tracking is not a selection artefact: the same 117 instances and 66
forecast-ready histories at update 90 and at update 270, even though the two checkpoints differ by
30 confidence-0.50 matches. ByteTrack's association absorbs the extra detections and the shortfall
against the control's 128 and 71 stays exactly where T-018 measured it, per recording: reef-exit
117 against 122 and mimic-reappearance 0 against 6. At 540 updates the same arm reaches 123 and 72,
so the five missing forecast-ready histories are a training-budget effect rather than something
the supplement removes.

The negative arm's tracking is only partly a selection artefact. At update 270 it forms tracks for
34 instances where the selected checkpoint formed none, but none of them is forecast-ready: the
replay records 34 insufficient-history suppressions and zero matched forecast-ready histories. At
540 updates it reaches 60 instances and still zero histories. That arm's forecast supply is
switched off at every checkpoint this study measured.

One instrument limitation is now recorded rather than raised: the audited `stabilized` camera mode
loses its reference at reef-exit frame 59 under both negative-arm checkpoints, so the
`body_locomotion_swim_exit` mantle interval is unmeasurable for them and the replay records it as
unavailable with the reason `reference_warmup`. The tracking metrics do not depend on it; the
overlay-free and control checkpoints keep the reference and their mantle measurements are
unchanged.

## Verdict

The selection confound is real and it was inflating both deficits, but it does not explain either
residual gap, and the two gaps have different causes.

For the overlay-free hard clips the residual is a training-budget effect, not a coverage effect.
At the matched 270 updates the arm is nine confidence-0.50 boxes and five forecast-ready histories
short of the control, with a lower AP50–95 and a confidence-0.10 point that is now worse than the
control's in every counted field. Give the same arm the control's 30-epoch schedule and it passes
the control on confidence-0.50 boxes, 115 against 110, and on matched forecast-ready histories,
72 against 71, leaving five of the control's 128 tracked instances missing at 123. These 37 frames
therefore do not teach the detector something wrong about octopus coverage; they make each epoch
larger and slower to converge, and the matched-update comparison charges the supplement for that.
The published 34.13% was the epoch-90 value; the honest matched-update value is 48.56%.

For the empty-interval negatives the residual is the supplement: a confidence-calibration shift
that survives the selector and the schedule. At update 270 the arm recovers 16 of the 110 control
boxes at 0.50 and at 540 updates 38, while matching zero forecast-ready histories at every
checkpoint measured. The negative frames buy their empty-frame suppression, 37 false positives at
0.10 falling to 11 at matched updates and 6 at 540, by moving nearly every true detection below the
0.50 threshold, and they still cost 36 confidence-0.10 matches and 26 empty-frame false positives
relative to the control at the matched budget. Neither the selector nor a doubled budget restores
them.

The supported recipe decision is unchanged and now better attributed: keep the reviewed hard clips
out of the default training set, because they give back the ranking quality that made the
video-only recipe's AP50–95 competitive, and they charge a convergence cost under the
matched-update budget this series compares at; and keep the reviewed empty negatives out, because
their suppression is bought with a confidence shift that no checkpoint or schedule choice in this
study repaired.

T-025, which landed on main while this study was running, reaches the same separation from the
other side: at matched precision the overlay-free arm's box-level shortfall disappears while its
forecast-ready history shortfall survives. Its explanation — the supplemented fits emit far fewer
detections at or above the tracker's high-confidence gate — is the same convergence and
calibration cost measured here at the fixed thresholds, and it agrees that the residual is not a
coverage failure. That study rescores T-019's selected checkpoints; this one rescores the
final-epoch checkpoints of the matched-update arms, so the two are complementary rather than
duplicate measurements.

## Cohort rebuild, duplicates, rights and split reservation

Both cohorts were rebuilt from their committed JSONs through the T-018 and T-020 `prepare` paths
and compared byte for byte. The overlay-free cohort reproduces at sha256 `d0625704…` and the
empty-interval cohort at `5dfb283a…`, both identical to the committed files, in a run that
re-decoded every reviewed source frame, re-applied the overlay rule where the cohort has one,
re-checked every recorded frame hash and re-ran the duplicate audit over all 1,154 field-v1 frames.

The duplicate audits report no recording-group overlap, no exact duplicate and no near-duplicate
at the five-bit threshold for either cohort. The overlay-free frames come 16 bits and the
empty-interval frames 14 bits from the nearest field-v1 frame; the negative span pair is zero bits
apart with minimum strides of 7 and 23 frames, which T-020 recorded as the main limitation of that
near-static cohort and which this study inherits unchanged.

The rights check re-read the corpus manifest for every supplement frame. All 37 overlay-free frames
and all 38 negative frames are training-permitted and licence-verified, no supplement frame or
recording group belongs to the field-v1 split, and the two exports contain the frozen train and
development splits only. The test groups stay reserved: `field-v1-bait-camera` and
`field-v1-brooding-aggregation` contribute zero images to any of the five training arms, the 23
development images used for checkpoint selection are byte-identical in every arm, and every
operating-point row comes from the benchmark's development assets.

## Reproduce

Build the RF-DETR environment as its own directory, because `transformers==5.4.0` is not in the
lockfile and `uv sync` prunes it from the project `.venv`.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/ablate_checkpoint_selection.py
cohort=/Users/lucas/PythonProjects/octopath-artifacts/field-v1
corpus=/Users/lucas/PythonProjects/octopath/data
out=artifacts/checkpoint-selection
weights=artifacts/pretrained/rf-detr-nano.pth

artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" prepare \
  --corpus "$corpus"
# `prepare` rebuilds both committed cohorts and fails unless each cohort.json matches byte for byte.
for fit in video-only-matched-30 video-plus-hard-clips-matched-15 \
  video-plus-empty-frames-matched-15 video-plus-hard-clips-equal-30 \
  video-plus-empty-frames-equal-30; do
  artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" run \
    --fit "$fit" --checkpoint "$weights"
done
for fit in video-only-matched-30 video-plus-hard-clips-matched-15 \
  video-plus-empty-frames-matched-15; do
  for rule in final-epoch development-selected; do
    artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" replay \
      --fit "$fit" --rule "$rule"
  done
done
for fit in video-plus-hard-clips-equal-30 video-plus-empty-frames-equal-30; do
  artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" replay \
    --fit "$fit" --rule final-epoch
done
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" report
make check
```

`run` fits one arm at one schedule, writes the resolved schedule, the selected and final epoch,
the optimizer-update counts and the per-group weight digests, and scores both checkpoints. `replay`
names the checkpoint it replays and refuses to run if the weights changed. `report` re-verifies the
cohort rebuild, every training export, the resolved trainer options, the declared update budget,
the checkpoint hashes behind every score and replay, the control's reproduction of T-014 and T-017,
both supplements' reproduction of their own reports, the test-group reservation and the matched
update count in the primary comparison before writing. The overlay-free arm fit in 555 s, the
negative arm in 552 s, the control in 576 s, the equal-schedule fits in 817 s and 731 s, each
ByteTrack replay in about 45 s and the cohort rebuild in 3 min 18 s, on an Apple M3 with one other
detector fit running on the host.

## Follow-ups

Three gaps need separate work and are proposed, not filed.

- **Bound the final-epoch result across process seeds.** This study measures one seed per fit, and
  T-019 showed the supplemented arm's confidence-0.50 operating point spans 58 boxes across three
  seeds. Done when: both supplements are refitted under at least three process seeds under the
  final-epoch rule and the report states, per seed, the selected and final epoch, weight digest,
  AP50, AP50–95, precision and recall at 0.50 and 0.10, empty-frame false positives, small and
  camouflage matches, and matched tracking instances and forecast-ready histories, with the spread.
  Verify: record the resolved schedule and update budget per fit, the reproduction of the control
  at each seed, and the per-seed deltas against the control at the same rule. Depends on: T-019,
  T-021. [Evidence](field-checkpoint-selection.md)
- **Score a control at the equal-schedule budget.** The equal-schedule arm spends 540 optimizer
  updates against the control's 270, so it can bound what the missing updates were worth but cannot
  say whether the overlay-free supplement helps. Done when: the video-only control is trained for
  60 epochs of nine minibatches, scored at its final checkpoint, and compared with the 540-update
  overlay-free arm at the same update count. Verify: record both schedules, the selected and final
  epoch, weight digests, every operating point, empty-frame false positives, camouflage matches,
  and ByteTrack matched instances and forecast-ready histories. Depends on: T-021.
  [Evidence](field-checkpoint-selection.md)
- **Measure the empty-interval arm at a threshold its confidences support.** Its confidence-0.50
  point sits switched off, 16 of 208 boxes at the matched budget and 38 at 540 updates, while its
  confidence-0.10 point is 85.29% to 87.50% precise against the control's 41.53%, so the fixed
  thresholds compare two calibration states rather than two detectors. T-025 measured the two
  hard-clip arms only, so the negative arm still has no precision-matched operating point. Done
  when: the negative arm reports a development-selected threshold alongside 0.50 and 0.10, with
  the true and false positive counts and the empty-frame false positives at that threshold,
  against the same control under the same rule. Verify: record the selected threshold, the
  precision-recall curve it was selected from, and the delta against the control at both fixed
  thresholds and at the selected one. Depends on: T-021, T-025.
  [Evidence](field-checkpoint-selection.md)
