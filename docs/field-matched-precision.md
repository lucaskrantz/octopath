# The hard-clip arms at matched precision

The [seed-variance report](field-hard-clip-seed-variance.md) compared the two hard-clip arms at
confidence 0.50 and 0.10, and found the supplemented arm's precision higher at 0.50 but lower at
0.10 in every seed. Those fixed levels are different operating points: the supplemented arm's
confidence 0.10 point spends the control's recall with less precise confidences, while its 0.50
point sits on a cliff where it keeps almost nothing. This study re-expresses all six T-019 fits on
a dense threshold grid and selects one threshold per fit so that development precision is held at
the control's confidence-0.50 level. Recall then says what the supplement costs at a fixed
accuracy. The confidence-0.50 recall shortfall of 48.07, 24.04 and 29.33 points becomes a gap of
−2.40 and −11.06 points under seeds 42 and 7 and reverses to +2.89 points under seed 2024, so the
shortfall does not survive precision matching as a recipe property. What does survive is the loss
of forecast-ready histories, 0, 0 and 3 against 56, 57 and 57, because the supplemented arm's
detections sit far below the tracker's own high-confidence gate.
[T-019 seed variance](field-hard-clip-seed-variance.md) ·
[Matched-precision record](../tools/annotate/field-v1/verification/hard-clips-matched-precision-report.json)

## Design

The six T-019 fits are reused instead of refitted. Each selected checkpoint still exists on this
machine, and each one is identified by content rather than by file bytes: the `model` weight-group
digest of all six matches the committed per-seed digest, and every fit rescored from scratch
produces the committed `observations.json` sha256 and the committed development and per-clip
scores exactly. Checkpoint `sha256` is quoted only as a provenance tag, for the reason recorded in
the seed-variance report: the saved payload embeds the run's own absolute paths.
[T-019 cohort](../tools/annotate/field-v1/verification/hard-clips-seed-variance-cohort.json)

Nothing about the fits changes. The cohort is the T-019 cohort, byte for byte (`cmp`, sha256
`5ed11194…`), both arms keep their 270 matched optimizer updates and their development-selected
checkpoints, and the development rows are the benchmark's 252 reviewed frames and 44 explicit
negatives with IoU 0.50. What changes is only how those rows are read.

Each rescored observation file holds every detection at or above the scorer's 0.01 confidence
floor, so every threshold from 0.01 to 1.00 in 0.01 steps is a measured operating point rather
than an interpolation. The study reports the full 100-point grid and the 101-point interpolated
precision-recall curve for every fit, and it re-derives the committed 0.50 and 0.10 points field
by field from the same grid as a check on the re-expression: true and false positives, recall,
empty-frame false positives, small and camouflaged matches all agree with T-019.
[Curves and grids](../tools/annotate/field-v1/verification/hard-clips-matched-precision-curves.json)

## Selection rule

The reference precision is the control arm's committed development precision at confidence 0.50 —
93.22%, 97.52% and 93.28% under seeds 42, 7 and 2024 — because that is the operating point the
project's detector reports quote. Both arms are then matched to that level independently by one
rule, applied identically and stored verbatim in the record:

> development precision at least the control's confidence-0.50 development precision, then the
> highest recall on the 0.01-step confidence grid, ties broken toward the lower threshold.

A second rule, the threshold whose development precision is closest to the reference, is recorded
beside it as a robustness check. Both rules read development rows only; the field-v1 test groups
are never scored.

| Seed | Reference precision | Control threshold | Supplemented threshold | Supplemented precision at selection |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 93.22% | 0.50 | 0.32 | 93.75% |
| 7 | 97.52% | 0.50 | 0.43 | 97.94% |
| 2024 | 93.28% | 0.49 | 0.31 | 94.40% |

The selection is coarse by construction: 208 reference boxes and 44 negative frames mean one
extra false positive moves precision by about 0.8 points near the operating point. The
supplemented arm's curve is also a cliff, not a slope, at the threshold the rule picks. Under seed
42 the grid steps from 0.32 to 0.33 and recall drops from 50.48% to 46.63%, 105 matched boxes to
97, while precision moves 93.75% to 93.27%; the step below, 0.31, reaches only 91.60% precision,
so the selected point is a single grid step wide. Under the
alternative closest-precision rule the same seeds select 0.33, 0.47 and 0.30 for the supplemented
arm and 0.50, 0.50 and 0.50 for the control.

## Development results at the matched threshold

| Metric | Control 42 | Supplement 42 | Control 7 | Supplement 7 | Control 2024 | Supplement 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected threshold | 0.50 | 0.32 | 0.50 | 0.43 | 0.49 | 0.31 |
| Precision | 93.22% | 93.75% | 97.52% | 97.94% | 93.33% | 94.40% |
| Recall | 52.88% (110/208) | 50.48% (105/208) | 56.73% (118/208) | 45.67% (95/208) | 53.85% (112/208) | 56.73% (118/208) |
| False positives | 8 | 7 | 3 | 2 | 8 | 7 |
| Empty-frame false positives on 44 negatives | 1 | 0 | 0 | 0 | 2 | 1 |
| Negative frames with a false positive | 1 | 0 | 0 | 0 | 2 | 1 |
| Small boxes matched | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched | 0/22 | 0/22 | 0/22 | 0/22 | 0/22 | 0/22 |
| Recall gap against the control | — | −2.40 pts | — | −11.06 pts | — | +2.89 pts |
| Matched boxes, control minus supplement | — | 5 | — | 23 | — | −6 |

The matched points sit within 1.12 points of the reference precision by construction and agree on
recall to within 11.06 points. For contrast, the same fits at the fixed levels gave −48.07, −24.04 and
−29.33 points of recall at confidence 0.50 and precision deficits of 10.22, 1.89 and 11.18 points
at confidence 0.10. No fit matched a small box at any point, and camouflage matches are zero for
both arms at every matched threshold, against 1, 4, 2, 0, 1 and 0 at the fixed 0.10 level.
Empty-frame false positives fall from 37, 58, 55, 34, 43 and 58 at 0.10 to 1, 0, 0, 0, 2 and 1 at
the matched points.
[Fixed-level table](field-hard-clip-seed-variance.md)

## Precision-recall evidence

The curve-level metrics do not move, because a threshold choice cannot: AP50 stays 71.08%, 67.08%,
71.88%, 69.38%, 69.08% and 68.72%, and AP50–95 50.93%, 47.12%, 51.30%, 51.15%, 52.53% and 50.88%
for the six fits in the order control 42, supplement 42, control 7, supplement 7, control 2024,
supplement 2024. Interpolated precision at fixed recall shows how close the arms are away from the
cliff:

| Seed | Arm | Recall 0.30 | 0.40 | 0.50 | 0.55 | 0.60 | 0.70 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | Video only | 100.00% | 100.00% | 97.27% | 91.27% | 85.03% | 52.52% |
| 42 | Video plus hard clips | 95.77% | 94.12% | 93.86% | 90.62% | 88.11% | 32.52% |
| 7 | Video only | 99.01% | 99.01% | 98.29% | 98.29% | 88.89% | 54.65% |
| 7 | Video plus hard clips | 98.55% | 97.94% | 96.30% | 94.35% | 90.07% | 43.45% |
| 2024 | Video only | 100.00% | 100.00% | 97.22% | 92.80% | 83.44% | 42.20% |
| 2024 | Video plus hard clips | 100.00% | 99.00% | 98.26% | 96.64% | 86.30% | 33.26% |

At recall 0.50 the arms differ by 3.41, 1.99 and −1.04 points of precision, and at recall 0.55 by
0.64, 3.94 and −3.84 points, with the sign depending on the seed in both directions. The two
recipes are therefore close under any operating-point convention; the fixed confidence levels were
reading their calibration difference, not a detection-quality difference.

## Per-clip deltas at the matched threshold

| Clip | Seed | Control recall | Supplement recall | Delta | Control precision | Supplement precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reef exit | 42 | 80.47% (103/128) | 76.56% (98/128) | −3.91 pts | 97.17% | 93.33% |
| Reef exit | 7 | 85.94% (110/128) | 72.66% (93/128) | −13.28 pts | 100.00% | 97.89% |
| Reef exit | 2024 | 82.81% (106/128) | 83.59% (107/128) | +0.78 pts | 98.15% | 95.54% |
| Mimic reappearance | 42 | 22.22% (6/27) | 25.93% (7/27) | +3.70 pts | 100.00% | 100.00% |
| Mimic reappearance | 7 | 25.93% (7/27) | 7.41% (2/27) | −18.52 pts | 100.00% | 100.00% |
| Mimic reappearance | 2024 | 18.52% (5/27) | 37.04% (10/27) | +18.52 pts | 100.00% | 100.00% |
| Observatory kelp | 42 | 6.67% (1/15) | 0.00% (0/15) | −6.67 pts | 20.00% | no detection |
| Observatory kelp | 7 | 6.67% (1/15) | 0.00% (0/15) | −6.67 pts | 50.00% | no detection |
| Observatory kelp | 2024 | 6.67% (1/15) | 6.67% (1/15) | 0.00 pts | 20.00% | 50.00% |
| Red-sea camouflage | all | 0.00% (0/38) | 0.00% (0/38) | 0.00 pts | 0.00% | 0.00% or none |

The reef-exit clip carries 128 of the 208 reference boxes and both arms' precision there is above
93%, so the matched-point comparison is dominated by one clip. Mimic reappearance, the clip whose
matches T-019 lost in every seed at confidence 0.50, reverses in two seeds once the threshold is
matched, and the supplemented arm matches no observatory-kelp box in two seeds where the control
matches one. Nothing matched in the 38-frame camouflage clip at any matched threshold.

## Tracking and forecast-ready histories

ByteTrack is replayed on each fit's own detection stream at its selected threshold, with the
audited tracker, forecast and camera settings unchanged, and again at the fixed 0.10 floor that
T-017 and T-019 used. Each replay applies the audited per-clip camera policy and leaves the
tracker, forecast and camera settings untouched, so the detection floor is its only knob. The
replay harness first reproduces T-017's committed video-only replay exactly: 128 matched
instances, 71 matched forecast-ready histories and 208 reference instances. The replay records
tracking and forecast counts only: the mantle-motion audit needs a reliable camera reference on
every marked frame, a raised floor withdraws it on some frames, and that audit feeds neither the
tracker nor the forecast gate.
[Mantle and camera audit](../tools/annotate/field-v1/verification/tracking-audit.json) ·
[T-017 replay](../tools/annotate/field-v1/verification/hard-clips-replay-video-only.json) ·
[Harness audit](../tools/annotate/field-v1/verification/hard-clips-matched-precision-report.json)

| Seed | Arm | Floor | Matched instances | Matched forecast-ready histories | Detections at or above the tracker's 0.50 gate |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Video only | 0.50 selected | 105 | 56 | 118 |
| 42 | Video plus hard clips | 0.32 selected | 18 | 0 | 11 |
| 7 | Video only | 0.50 selected | 112 | 57 | 121 |
| 7 | Video plus hard clips | 0.43 selected | 82 | 0 | 69 |
| 2024 | Video only | 0.49 selected | 106 | 57 | 119 |
| 2024 | Video plus hard clips | 0.31 selected | 101 | 3 | 50 |
| 42 | Video only | 0.10 | 128 | 71 | 118 |
| 42 | Video plus hard clips | 0.10 | 22 | 0 | 11 |
| 7 | Video only | 0.10 | 128 | 71 | 121 |
| 7 | Video plus hard clips | 0.10 | 104 | 4 | 69 |
| 2024 | Video only | 0.10 | 127 | 71 | 119 |
| 2024 | Video plus hard clips | 0.10 | 117 | 66 | 50 |

The gate column is the mechanism, and it is a calibration fact rather than a threshold choice:
the audited tracker promotes a track only from detections at or above its `high_confidence` of
0.50, and the supplemented fits emit 11, 69 and 50 such detections across the whole development
split against 118, 121 and 119 for the control. Holding box precision equal lowers the
supplemented arm's display threshold rather than raising its confidences, so the track-confirmation
supply stays an order of magnitude smaller and the forecast-ready histories do not come back. Under
seed 2024 the pooled insufficient-history suppressions rise from 50 at the 0.10 floor to 96 at the
selected 0.31 floor as the histories fall from 66 to 3. Under seed 42 the histories are zero at
both floors, so that seed's history loss is not a floor artefact at all.

## Verdict

The supplemented arm's box-level shortfall does not survive precision matching as a property of
the recipe. Once each fit is at its reference precision, recall gaps are −2.40, −11.06 and +2.89
points under seeds 42, 7 and 2024, against −48.07, −24.04 and −29.33 points at the fixed
confidence 0.50, and the sign flips under seed 2024, where the supplemented arm matches six more
boxes than the control at slightly higher precision. Under the alternative closest-precision rule
the same seeds give −6.25, −17.31 and +3.36 points, so the reversal is not an artefact of the
selection rule. The fixed confidence levels were comparing different calibration states, exactly
as T-019 suspected.

The forecast-ready history shortfall does survive. At each fit's matched threshold the supplemented
arm keeps 0, 0 and 3 histories against 56, 57 and 57, and at the audited 0.10 floor it keeps 0, 4
and 66 against 71, 71 and 71, so the collapse is present in every seed and is only partly a floor
artefact. The cause is measurable and is not detection quality: at equal precision the supplemented
arm reaches that precision by lowering its threshold to 0.32, 0.43 and 0.31 while emitting 11, 69
and 50 detections at or above the tracker's 0.50 high-confidence gate, against 118, 121 and 119 for
the control. A deployment that held precision equal and kept the audited tracker gates would get
comparable boxes and far fewer usable tracks.

Two limits bound this reading. Three fits per arm still bound a direction rather than a size, and
seed 2024 shows the recall gap can change sign, so the 2.40- and 11.06-point losses under seeds 42
and 7 are single samples from a wide distribution and should not be quoted as recipe properties.
And the thresholds are selected on 252 development frames in four recording groups; they have not
been evaluated on the two reserved test groups, so their transfer is unverified.

## Split reservation

Training used the single `furvus-tci-ethogram-pilot` group plus the three hard-clip groups, all
disjoint from the seven field-v1 groups, and the fits are unchanged from T-019. Threshold selection
and every operating-point row read only the four development groups
`commons-an-octopus-is-visiting-00384-49520`, `commons-kora27-red-sea`,
`commons-mimic-octopus-video` and `commons-octopus-vulgaris-5919`. The ByteTrack replays read the
same four development assets. Zero frames from the reserved groups
`commons-noaa-wk215-deep-sea-octopuses` and `figshare-34021392` are scored, replayed or selected
on. [Split record](../tools/annotate/field-v1/verification/hard-clips-matched-precision-report.json)
· [Field-v1 split](../tools/annotate/field-v1/verification/split.json)

## Reproduce

Build the RF-DETR environment as its own directory, because `transformers==5.4.0` is not in the
lockfile and `uv sync` prunes it from the project `.venv`.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/compare_matched_precision.py
cohort=artifacts/field-v1
source=artifacts/seed-variance   # T-019's output directory, six selected checkpoints
out=artifacts/matched-precision

for seed in 42 7 2024; do
  for arm in video-only video-plus-hard-clips; do
    artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" \
      --output "$out" rescore --arm "$arm" --seed "$seed" \
      --checkpoint "$source/seed-$seed/$arm/training/weights/best.pt"
  done
done
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" \
  --output "$out" grid
# The selected thresholds the grid wrote: 0.50/0.32, 0.50/0.43 and 0.49/0.31 for control,
# supplement under seeds 42, 7 and 2024.
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" --output "$out" \
  replay --arm video-only --seed 42 --confidence 0.50
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" --output "$out" \
  replay --arm video-plus-hard-clips --seed 42 --confidence 0.32
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" --output "$out" \
  replay --arm video-only --seed 7 --confidence 0.50
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" --output "$out" \
  replay --arm video-plus-hard-clips --seed 7 --confidence 0.43
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" --output "$out" \
  replay --arm video-only --seed 2024 --confidence 0.49
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" --output "$out" \
  replay --arm video-plus-hard-clips --seed 2024 --confidence 0.31
for seed in 42 7 2024; do
  for arm in video-only video-plus-hard-clips; do
    artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" \
      --output "$out" replay --arm "$arm" --seed "$seed" --confidence 0.10 --label fixed-0.10
  done
done
# Against a local T-017 output directory that still holds both arms' training/weights.
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" \
  --output "$out" replay-audit --arm video-only --confidence 0.10 \
  --checkpoint artifacts/hard-clips-ablation/video-only/training/weights/best.pt \
  --reference tools/annotate/field-v1/verification/hard-clips-replay-video-only.json
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --source "$source" \
  --output "$out" report
make check
```

The `grid` command writes the selected thresholds to `analysis.json`, and `report` refuses to run
unless every fit matches the committed T-019 weights, checkpoint and observations, rebuilt its own
development scores, and was replayed at the threshold it selected.

## Follow-ups

Two gaps need separate work and are not filed yet.

- **Replay the matched-precision streams with the tracker gates rescaled.** The audited ByteTrack
  configuration gates track confirmation at confidence 0.50 and association at 0.10, both set for a
  detector run at a 0.10 floor, so a matched-precision replay starves the confirmation stage. Done
  when: both arms are replayed at their matched thresholds with the tracker's high and low gates
  moved with the display threshold, and the report states whether the 0, 0 and 3 forecast-ready
  histories against 56, 57 and 57 recover, and whether matched instances move with them. Verify:
  record the resolved tracker options per replay, matched instances, forecast-ready histories,
  suppression counts by reason, per-clip values, and both operating points; keep the 270-update
  budget and the reserved test groups untouched. Depends on: T-025.
  [Evidence](../tools/annotate/field-v1/verification/hard-clips-matched-precision-report.json)
- **Calibrate the supplemented arm's confidences.** At equal precision the supplemented fits emit
  11, 69 and 50 detections at or above 0.50 against 118, 121 and 119, and need thresholds of 0.32,
  0.43 and 0.31 to reach the control's precision. Done when: a fitted confidence transform, or an
  equivalent per-arm threshold normalisation, puts both arms' high-confidence supply in the same
  range, and the report states whether box recall and forecast-ready histories match at equal
  precision with the audited gates. Verify: record the fitted transform and its fit split, the
  gate-level detection supply, precision and recall at the matched points, and the replay counts;
  keep the field-v1 test groups reserved and say whether the transform was fitted on development
  recordings only. Depends on: T-025.
  [Evidence](../tools/annotate/field-v1/verification/hard-clips-matched-precision-curves.json)
