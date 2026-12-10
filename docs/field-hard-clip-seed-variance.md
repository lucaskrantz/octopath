# Seed variance in the hard-clip ablation

Read the T-017 hard-clip ablation as a range, not a point. The supplemented recipe did not
improve either operating point under any of three process seeds, and it selected an earlier
development checkpoint in every seed, but the headline numbers do not survive the seed change.
Recall at confidence 0.50 was 4.81% under seed 42, 32.69% under seed 7 and 24.04% under seed
2024, against 52.88%, 56.73% and 53.37% for the video-only control, so the "collapse" is a range
of 10 to 68 matched boxes rather than a property of the recipe. The confidence-0.10 camouflage
gain appears only under seed 42, and the confidence-0.10 empty-frame false-positive increase
reverses under seed 7. What repeats in every seed is the direction at confidence 0.50, the
loss of every mimic-reappearance match, and the early checkpoint selection.
[T-017 ablation](field-hard-clips.md) · [Per-seed metrics](../tools/annotate/field-v1/verification/hard-clips-seed-variance-report.json)

## Design

Each T-017 arm is fitted once under each of three process seeds, 42 from T-017's own run
followed by 7 and 2024, for six fits. Nothing else changes: the cohort is rebuilt through the
T-017 runner's own `prepare` path and matches the committed
[cohort](../tools/annotate/field-v1/verification/hard-clips-seed-variance-cohort.json) byte for
byte (`cmp`, sha256 `5ed11194…`), both arms start from the same SHA-256-pinned RF-DETR Nano COCO
weights `d8d6b9ee…`, and both arms spend exactly 270 optimizer updates, 30 epochs of nine
minibatches against 15 epochs of 18 at batch four with the DINOv2 encoder frozen, AdamW at
0.0001. Only the process seed differs between the three fits of an arm. Development scoring is
the unchanged T-012 evaluator over the same 252 reviewed frames and 44 explicit negatives at
confidence 0.50 and 0.10 with IoU 0.50.

## Which knob the seed moves

RF-DETR's `train` accepts a `seed` option and this trainer never applies it in a single process:
`libreyolo/training/trainer.py` reseeds only when `torchrun` set up distributed ranks, and the
study passes `workers=0`, so the worker initialiser never runs. A three-epoch probe runs the
video-only recipe three ways and shows which knob matters. Holding the process seed at 42 and
changing the trainer option from 42 to 7 leaves every epoch metric identical
(`train/loss` 5.6517, 5.5890, 5.7032) and the state-dict tensor digest identical. Holding the
trainer option at 42 and changing the process seed to 7 moves epoch 1 already (`train/loss`
5.6921) and changes the tensor digest. The process RNG state seeded in `compare_detectors.fit_rf`
is therefore the control point, and it is what the three seeds vary.
[Probe record](../tools/annotate/field-v1/verification/hard-clips-seed-variance-report.json)

Checkpoint `sha256` is not a content hash of the weights on this instrument: the saved payload
embeds the run's own absolute dataset and project paths, so two byte-identical fits written to
different output directories hash differently. Four control fits at seed 42 record four
different file hashes, `970845a0…` in T-014, `3b15304d…` in T-017, `81e4d5c0…` in T-020 and
`76a93346…` here, with the same validator AP50 of 64.87%, the same AP50–95 of 47.87%, the same
development AP50 of 71.08% and the same selected epoch 30 each time. The overlay-free repeat
reaches the same conclusion.
[T-018](../tickets/T-018-remove-broadcast-overlays-from-hard-clips.md) ·
[T-020 metrics](../tools/annotate/field-v1/verification/empty-intervals-report.json)

Seed 42 is the instrument check, and it holds at weight level rather than file level. Against
T-017's still-present `best.pt` and `last.pt` for both arms, all 466 tensors of `model`,
`train_model` and `ema` compare equal, as do the loss, the optimizer state and the RNG state; the
only differing fields are `config.data` and `config.project`. Every development score, per-clip
score and observation hash is also identical, so seed 42 reproduces T-017's fit exactly and a
state-dict digest is a trustworthy identity for the other seeds. The digest of the selected
weights differs between all three seeds for both arms.

| Arm | Seed | Selected epoch | State-dict digest of the selected weights, first 16 hex digits |
| --- | ---: | ---: | --- |
| Video only | 42 | 30 / 30 | `1d8b3431a645d4e5…` |
| Video only | 7 | 28 / 30 | `82443c324e328eed…` |
| Video only | 2024 | 13 / 30 | `f69dd1cce9939522…` |
| Video plus hard clips | 42 | 6 / 15 | `d7be72d99fc3d805…` |
| Video plus hard clips | 7 | 7 / 15 | `3729ea6838dba0eb…` |
| Video plus hard clips | 2024 | 6 / 15 | `b57313ea1d7554cc…` |

## Development results

| Metric | Video only 42 | Video plus hard clips 42 | Video only 7 | Video plus hard clips 7 | Video only 2024 | Video plus hard clips 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AP50 | 71.08% | 67.08% | 71.88% | 69.38% | 69.08% | 68.72% |
| AP50–95 | 50.93% | 47.12% | 51.30% | 51.15% | 52.53% | 50.88% |
| Precision at 0.50 | 93.22% | 90.91% | 97.52% | 98.55% | 93.28% | 100.00% |
| Recall at 0.50 | 52.88% (110/208) | 4.81% (10/208) | 56.73% (118/208) | 32.69% (68/208) | 53.37% (111/208) | 24.04% (50/208) |
| False positives on 44 empty frames at 0.50 | 1 | 0 | 0 | 0 | 2 | 0 |
| Small boxes matched at 0.50 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.50 | 0/22 | 0/22 | 0/22 | 0/22 | 0/22 | 0/22 |
| Precision at 0.10 | 41.53% | 31.31% | 40.00% | 38.11% | 40.22% | 29.04% |
| Recall at 0.10 | 73.08% (152/208) | 74.52% (155/208) | 73.08% (152/208) | 71.63% (149/208) | 70.19% (146/208) | 71.63% (149/208) |
| False positives on 44 empty frames at 0.10 | 37 | 58 | 55 | 34 | 43 | 58 |
| Small boxes matched at 0.10 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.10 | 1/22 | 4/22 | 2/22 | 0/22 | 1/22 | 0/22 |
| Validator AP50 at the selected epoch | 64.87% | 60.92% | 65.07% | 65.46% | 60.09% | 60.27% |

The small stratum holds three boxes and no fit matched one, so it carries no evidence either
way. At confidence 0.50 almost all of the loss sits in reef-exit under every seed, 103, 110 and
105 control matches against 10, 68 and 50. Mimic-reappearance matches disappear in every seed,
6, 7 and 5 against 0, and the single observatory-kelp match also disappears, so those two losses
are stable consequences of the supplement rather than of the seed. At 0.10 the campaign's extra
camouflage matches came from red-sea-camouflage under seed 42 alone, four against one, and the
other seeds give none against two and one.

## Spread across seeds

| Metric | Control min | median | max | range | Supplemented min | median | max | range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AP50 | 69.08% | 71.08% | 71.88% | 2.81% | 67.08% | 68.72% | 69.38% | 2.30% |
| AP50–95 | 50.93% | 51.30% | 52.53% | 1.60% | 47.12% | 50.88% | 51.15% | 4.03% |
| Precision at 0.50 | 93.22% | 93.28% | 97.52% | 4.30% | 90.91% | 98.55% | 100.00% | 9.09% |
| Recall at 0.50 | 52.88% | 53.37% | 56.73% | 3.85% | 4.81% | 24.04% | 32.69% | 27.88% |
| Matched boxes at 0.50 | 110 | 111 | 118 | 8 | 10 | 50 | 68 | 58 |
| False positives on empty frames at 0.50 | 0 | 1 | 2 | 2 | 0 | 0 | 0 | 0 |
| Precision at 0.10 | 40.00% | 40.22% | 41.53% | 1.53% | 29.04% | 31.31% | 38.11% | 9.06% |
| Recall at 0.10 | 70.19% | 73.08% | 73.08% | 2.88% | 71.63% | 71.63% | 74.52% | 2.88% |
| Matched boxes at 0.10 | 146 | 152 | 152 | 6 | 149 | 149 | 155 | 6 |
| False positives on empty frames at 0.10 | 37 | 43 | 55 | 18 | 34 | 58 | 58 | 24 |
| Camouflaged boxes matched at 0.10 | 1 | 1 | 2 | 1 | 0 | 0 | 4 | 4 |
| Development checkpoint epoch | 13 | 28 | 30 | 17 | 6 | 6 | 7 | 1 |

The control is stable at confidence 0.50: its recall moves by 3.85 points and its matched-box
count by eight across seeds. The supplemented arm moves by 27.88 points and 58 boxes, seven
times the control's spread, so a single supplemented fit cannot pin its own operating point.
Its checkpoint selection is the tightest quantity in the table, 6, 7 and 6 of 15 epochs against
13, 28 and 30 for the control.

## Verdict

The confidence-0.50 recall collapse does not recur under every seed. It holds at seed 42, 10
matches against 110, and at seed 2024, 50 against 111, but not at seed 7, where 68 matches is
above half of the control's 118. The direction does recur: the supplemented arm matches fewer
boxes than the control in every seed, losing 91%, 42% and 55% of them, and it never exceeds 58%
of the control's count.

The early development checkpoint selection does recur: the supplemented arm selects epoch 6, 7
and 6 of 15 while the control selects 30, 28 and 13 of 30. Checkpoint selection is therefore a
property of the supplement and the schedule, not of the seed, which supports T-017's reading of
the mechanism.

The confidence-0.10 camouflage gain does not survive the seed change. It appears under seed 42
only, four matched camouflage boxes against one; seeds 7 and 2024 give zero matched camouflage
boxes against two and one for the control. The empty-frame false-positive increase at 0.10 does
not survive either, since it inverts under seed 7, 34 against 55, and the two seeds that show it
add 21 and 15. What does repeat at 0.10 is lower precision in every seed, by 10.22, 1.89 and
11.18 points, with recall moving by +3, −3 and +3 boxes, so the supplemented arm spends the same
recall with less precise confidences rather than finding more of anything.

The video-only recipe holds the confidence-0.50 operating point in direction and not in
magnitude. Under every seed it matches far more boxes at 0.50, and the supplement's AP50–95
differs by only 0.15 and 1.65 points in the two later seeds, 51.15% and 50.88% against 51.30% and
52.53%, while it still loses matched boxes. The supported recipe decision is therefore
unchanged but narrower: these 38 frames did not improve detection at either reported operating
point under any seed, and the epoch-6 selection is systematic, while the 4.81% figure and the
0.10 camouflage and empty-frame deltas are one sample from a wide distribution and should not be
quoted as recipe properties. Three fits per arm bounds the direction of an effect, not its size;
the 0.50 spread of 58 matched boxes is the number to carry forward.

## Split reservation

Training used the single `furvus-tci-ethogram-pilot` group plus the three hard-clip groups, which
are disjoint from all seven field-v1 groups. Checkpoint selection used the 23 prepared images
from the four development groups. Dense scoring read the benchmark's development assets only.
Zero frames belonging to the reserved test groups `commons-noaa-wk215-deep-sea-octopuses` and
`figshare-34021392` appear in either training arm or in any operating-point row, and the
supplemented export carries no test split. [Split record](../tools/annotate/field-v1/verification/hard-clips-seed-variance-report.json)
· [Field-v1 split](../tools/annotate/field-v1/verification/split.json)

## Reproduce

Build the RF-DETR environment as its own directory, because `transformers==5.4.0` is not in the
lockfile and `uv sync` prunes it from the project `.venv`.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/ablate_seed_variance.py
cohort=artifacts/field-v1
out=artifacts/seed-variance
weights=artifacts/pretrained/rf-detr-nano.pth

artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" prepare --corpus data
cmp "$out/cohort.json" tools/annotate/field-v1/verification/hard-clips-ablation-cohort.json
for seed in 42 7 2024; do
  for arm in video-only video-plus-hard-clips; do
    artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" run \
      --arm "$arm" --seed "$seed" --checkpoint "$weights"
  done
done
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" probe \
  --checkpoint "$weights"
# Against a local T-017 output directory that still holds both arms' training/weights.
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" compare \
  --reference artifacts/hard-clips-ablation
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" report
make check
```

The `compare` command additionally checks seed 42 against a local T-017 output directory
tensor by tensor, and the `report` command requires it: it re-verifies the frozen benchmark,
both exports, the checkpoint hashes and digests, the resolved trainer options, the matched
optimizer-update budget, the development scores, the split reservation, the distinct seed fits
and the probe before writing.

## Follow-ups

Two gaps need separate work and are not filed yet.

- **Bound seed variance in the overlay-free hard-clip arm.** T-018's 37-frame paint-out cohort
  reports a 34.13% confidence-0.50 recall against 52.88%, and this study shows what a single fit
  can hide. Done when: both overlay-free arms are fitted under at least three process seeds and
  the report states whether the 18.75-point confidence-0.50 gap, the four camouflaged matches and
  the tracking shortfall survive, with per-seed values and spread. Verify: record every process
  seed, selected epoch, state-dict digest, AP50, AP50–95, precision and recall at confidence 0.50
  and 0.10, empty-frame false positives, small and camouflage matches, and matched tracking
  instances at the 270-update budget. Depends on: T-018, T-019.
  [Evidence](field-hard-clip-overlays.md)
- **Compare the detector arms at matched precision across seeds.** The supplemented arm's 0.50
  operating point moves across a 58-box range because the threshold sits on a steep confidence
  cliff, so a fixed confidence compares different calibration states rather than different
  detectors. Done when: both arms report precision-matched operating points, or a
  development-selected threshold, under at least three process seeds alongside the fixed
  thresholds. Verify: record each seed's precision-recall curve, the selected threshold, and the
  true/false-positive counts and empty-frame false positives at that threshold. Depends on:
  T-019. [Evidence](../tools/annotate/field-v1/verification/hard-clips-seed-variance-report.json)

`compare_detectors.fit_rf` and `train_rf` now accept an optional seed, defaulting to the pinned
42, so future ablations can repeat with the runner above instead of a new study script.
