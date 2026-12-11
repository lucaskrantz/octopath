# Seed variance on the overlay-free hard-clip arm

Read the overlay-free arm as a range. Under T-021's `final-epoch` rule the arm's
confidence-0.50 recall gap to the video-only control **survives the seed change in every seed**
and is larger than the single fit suggested: 48.56%, 47.60% and 38.94% (101, 99 and 81 of 208
boxes) against 52.88%, 55.29% and 54.81% (110, 115 and 114), so the deficit is 9, 16 and 33
matched boxes with a 24-box range. The confidence-0.10 camouflage gain does **not** survive: it
is absent at every seed under this rule, 0 matched camouflage boxes against 1, 2 and 1 for the
control, and zero in all six supplemented fits of this study. The ByteTrack forecast-ready history
shortfall survives in direction but not in size, 66 histories against 71, 68 and 66, so the arm
never exceeds the control and ties it once. The 540-update advantage T-021 reported **does not survive
the seed change**: at seed 42 the doubled budget reaches 115 boxes and 72 histories against the
same seed's 110 and 71, but at seeds 7 and 2024 it reaches 97 and 104 boxes against 115 and 114,
and 66 and 66 histories against 68 and 66.
[T-021 rule](field-checkpoint-selection.md) · [T-018 overlay-free arm](field-hard-clip-overlays.md) ·
[T-019 seed method](field-hard-clip-seed-variance.md) ·
[Per-seed metrics](../tools/annotate/field-v1/verification/overlay-free-seed-variance-report.json)

## Design

The control and the overlay-free hard-clip arm are each fitted under three process seeds, 42, 7
and 2024 — the same three T-019 used — and scored at the checkpoint ending each fit's own last
scheduled epoch, which is the rule T-021 resolved. The control runs 30 epochs of nine
minibatches and the supplement 15 epochs of 18, so both spend exactly 270 optimizer updates at
batch four, and no development-selected checkpoint is consulted for the comparison. Nine fits
were trained: the three matched pairs, plus the supplement on the control's 30-epoch schedule
(30 epochs × 18 minibatches = 540 updates) under the same three seeds, which is T-021's labelled
equal-schedule convention and is not a matched-update comparison.

Nothing else varies. The cohort is the committed T-018 overlay-free one, rebuilt through its own
`prepare` path and compared byte for byte against
[the committed JSON](../tools/annotate/field-v1/verification/hard-clips-overlay-cohort.json)
(`cmp`, sha256 `d0625704…`): 37 overlay-free hard frames from three recording groups, added to
the 37-frame video-only training export to make a 74-frame augmented export, with the same 23
development images used for checkpoint selection in every fit. Every fit starts from the same
SHA-256-pinned RF-DETR Nano COCO weights `d8d6b9ee…` at 384 pixels with the DINOv2 encoder
frozen, AdamW at 0.0001, `patience` equal to the epoch budget so no fit can stop early, and
`workers=0`. Development scoring is the unchanged T-012 evaluator over the same 252 reviewed
frames and 44 explicit negatives at confidence 0.50 and 0.10 with IoU 0.50, and the ByteTrack
replay uses the audited per-clip camera policy from T-013.

## Which knob the seed moves

The three seeds move the fit, and the per-epoch validation trajectory says so directly. In the
control the first epoch already differs under every seed — `train/loss` 5.6517, 5.6921 and
5.5881, validator mAP50 34.666%, 35.154% and 34.674% — and in the supplement 6.6148, 6.2036 and
6.6838 with mAP50 35.545%, 44.030% and 40.715%. Every arm reports three distinct trajectories and
three distinct final weight digests, and the report refuses to write if any two fits of an arm
share a trajectory or end at identical weights.

| Arm | Seed | Selected epoch | Validator AP50 at the selected epoch | Final-epoch weight digest (first 16 hex digits) |
| --- | ---: | ---: | ---: | --- |
| Video only | 42 | 30 / 30 | 64.87% | `1d8b3431a645d4e5` |
| Video only | 7 | 28 / 30 | 65.07% | `663400cf1ff5e433` |
| Video only | 2024 | 13 / 30 | 60.09% | `52ec7eeb7b1bb5aa` |
| Video + 37 overlay-free hard frames | 42 | 5 / 15 | 60.59% | `0374254f194b9070` |
| Video + 37 overlay-free hard frames | 7 | 4 / 15 | 58.00% | `42a94628406247ee` |
| Video + 37 overlay-free hard frames | 2024 | 5 / 15 | 59.68% | `1e3b66086d90e1ae` |
| Video + 37 overlay-free hard frames, equal schedule | 42 | 5 / 30 | — | `7b5a58fd8dbbd0c6` |
| Video + 37 overlay-free hard frames, equal schedule | 7 | 4 / 30 | — | `b1e4dbd97e17b407` |
| Video + 37 overlay-free hard frames, equal schedule | 2024 | 5 / 30 | — | `f4c61d80a94cc5a7` |

Each digest is the SHA-256 of every tensor name, shape and float64 payload in the checkpoint's
`model` group, so it identifies the weights rather than the file. Checkpoint file `sha256` is not
a content hash on this instrument: the payload embeds the run's absolute dataset and project
paths, so byte-identical fits written to different directories hash differently. That is why the
seeds are compared by trajectory and by weight digest, never by checkpoint file bytes. As in
T-019, the trainer's own `seed` option is inert in a single process — libreyolo 1.6 applies it
only under `torchrun` — so each fit passes its seed to `compare_detectors.fit_rf`, which reseeds
`random`, numpy and torch before model construction; that process RNG stream is the control point
the three seeds vary. The evidence that it works is the divergent first epoch above, which no
other input differs at.

## Instrument check

Seed 42 is the fit T-021 published, and all three of its fits reproduce here exactly. The control
reaches the same final-epoch weight digest `1d8b3431a645d4e5…`, the same development AP50 71.08%
and AP50–95 50.93%, the same 110 of 208 boxes at confidence 0.50, the same per-clip records and
the same observation hash as T-021's `video-only-matched-30`; the supplement reaches
`0374254f194b9070…` with 101 boxes and 48.56%, matching `video-plus-hard-clips-matched-15`; and
the 540-update fit reaches `7b5a58fd8dbbd0c6…` with 115 boxes and 72 forecast-ready histories,
matching `video-plus-hard-clips-equal-30`. Only the checkpoint file hashes differ, for the path
reason above. The report refuses to write unless all three match at metric, per-clip and
observation level.

The two later seeds also reproduce T-019's control fits, which were fitted by a different study
for a different arm. Control seed 7 selects epoch 28 with digest `82443c324e328eed…` and validator
AP50 65.07%, and control seed 2024 epoch 13 with `f69dd1cce9939522…` and 60.09% — the same three
values T-019 recorded for its own control at those seeds. Nine fits, one cohort, and the two
control seeds land on T-019's numbers at weight level, so the instrument is steady across studies
and not just within this one.

## Development results

Every number scores the same 252 reviewed development frames, including the 44 explicit
negatives, at confidence 0.50 and 0.10 with IoU 0.50, on the checkpoint at each fit's own last
scheduled epoch.

| Metric | Control 42 | Supplement 42 | Control 7 | Supplement 7 | Control 2024 | Supplement 2024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AP50 | 71.08% | 66.93% | 71.81% | 66.80% | 70.63% | 64.59% |
| AP50–95 | 50.93% | 43.41% | 50.59% | 40.33% | 51.81% | 42.36% |
| Precision at 0.50 | 93.22% | 100.00% | 96.64% | 99.00% | 98.28% | 98.78% |
| Recall at 0.50 | 52.88% (110/208) | 48.56% (101/208) | 55.29% (115/208) | 47.60% (99/208) | 54.81% (114/208) | 38.94% (81/208) |
| False positives on 44 empty frames at 0.50 | 1 | 0 | 0 | 0 | 0 | 0 |
| Small boxes matched at 0.50 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.50 | 0/22 | 0/22 | 0/22 | 0/22 | 0/22 | 0/22 |
| Precision at 0.10 | 41.53% | 30.08% | 41.55% | 21.29% | 38.74% | 24.39% |
| Recall at 0.10 | 73.08% (152/208) | 68.27% (142/208) | 72.12% (150/208) | 74.52% (155/208) | 71.15% (148/208) | 72.12% (150/208) |
| False positives on 44 empty frames at 0.10 | 37 | 54 | 44 | 75 | 53 | 82 |
| Small boxes matched at 0.10 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.10 | 1/22 | 0/22 | 2/22 | 0/22 | 1/22 | 0/22 |
| Validator AP50 at the selected epoch | 64.87% | 60.59% | 65.07% | 58.00% | 60.09% | 59.68% |

The small stratum holds three boxes and no fit in this series matched one, so it carries no
evidence either way. The confidence-0.50 loss sits in the same two recordings in every seed:
reef-exit falls 103 → 101, 108 → 96 and 107 → 79, and mimic-reappearance 6 → 0, 7 → 3 and 6 → 2,
while the single observatory-kelp box that two of the controls match disappears and
red-sea-camouflage has nothing at 0.50 in any arm. Per-clip AP50 moves the other way in
mimic-reappearance under every seed, 46.87% → 54.76%, 52.43% → 73.05% and 43.81% → 67.42%, even
as the box count there falls; the arm ranks that recording better while keeping fewer boxes above
the threshold.

At confidence 0.10 the pattern is as stable as at 0.50 and points the other way. Precision is
lower than the control in every seed by 11.45, 20.26 and 14.35 points, the empty-frame false
positives are higher in every seed by 17, 31 and 29, and the recall difference changes sign,
−4.81, +2.40 and +0.96 points, so the supplemented fits buy no recall they did not already have
while emitting far more low-confidence boxes. The camouflage matches are zero in all three seeds
against one, two and one.

## Spread across seeds

Every row is a three-seed sample: minimum, median, maximum and range. The `delta` column is the
supplement minus the same seed's control, which is the number a recipe decision actually rests
on.

| Metric | Control min / median / max | range | Supplement min / median / max | range | Delta min / median / max | range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AP50 (%) | 70.63 / 71.08 / 71.81 | 1.18 | 64.59 / 66.80 / 66.93 | 2.34 | −6.04 / −5.00 / −4.15 | 1.89 |
| AP50–95 (%) | 50.59 / 50.93 / 51.81 | 1.22 | 40.33 / 42.36 / 43.41 | 3.08 | −10.26 / −9.45 / −7.51 | 2.74 |
| Precision at 0.50 (%) | 93.22 / 96.64 / 98.28 | 5.06 | 98.78 / 99.00 / 100.00 | 1.22 | +0.50 / +2.36 / +6.78 | 6.28 |
| Recall at 0.50 (%) | 52.88 / 54.81 / 55.29 | 2.40 | 38.94 / 47.60 / 48.56 | 9.62 | −15.87 / −7.69 / −4.33 | 11.54 |
| Matched boxes at 0.50 | 110 / 114 / 115 | 5 | 81 / 99 / 101 | 20 | −33 / −16 / −9 | 24 |
| False positives on empty frames at 0.50 | 0 / 0 / 1 | 1 | 0 / 0 / 0 | 0 | −1 / 0 / 0 | 1 |
| Precision at 0.10 (%) | 38.74 / 41.53 / 41.55 | 2.81 | 21.29 / 24.39 / 30.08 | 8.79 | −20.26 / −14.35 / −11.45 | 8.81 |
| Recall at 0.10 (%) | 71.15 / 72.12 / 73.08 | 1.92 | 68.27 / 72.12 / 74.52 | 6.25 | −4.81 / +0.96 / +2.40 | 7.21 |
| Matched boxes at 0.10 | 148 / 150 / 152 | 4 | 142 / 150 / 155 | 13 | −10 / +2 / +5 | 15 |
| False positives on empty frames at 0.10 | 37 / 44 / 53 | 16 | 54 / 75 / 82 | 28 | +17 / +29 / +31 | 14 |
| Camouflaged boxes matched at 0.10 | 1 / 1 / 2 | 1 | 0 / 0 / 0 | 0 | −2 / −1 / −1 | 1 |
| Matched tracking instances | 123 / 125 / 128 | 5 | 117 / 117 / 117 | 0 | −11 / −8 / −6 | 5 |
| Matched forecast-ready histories | 66 / 68 / 71 | 5 | 66 / 66 / 66 | 0 | −5 / −2 / 0 | 5 |
| Development checkpoint epoch (control of 30, supplement of 15) | 13 / 28 / 30 | 17 | 4 / 5 / 5 | 1 | — | — |

The control is stable at confidence 0.50 for a single fit, five boxes across seeds; the
supplemented arm spans twenty, four times as wide, so the gap a single fit reports is a sample
from a 24-box range. It also means T-021's nine-box figure is the *narrowest* of the three: two
of the three seeds put the arm further behind, not closer. Both arms are tighter at 0.10 than at
0.50 in recall, but only the supplemented arm is wider in precision there, 8.79 against 1.22
points, and its empty-frame false positives climb with every seed as the control's do, so the
difference is a level shift of about a score of boxes rather than a seed artefact.

## Tracking continuity

ByteTrack replays the four development recordings under the audited per-clip camera policy from
T-013 with the tracking audit's own instrument, so every column is measured the same way.

| Fit | Seed | Matched instances | Matched forecast-ready histories | Suppression reasons |
| --- | ---: | ---: | ---: | --- |
| Video only | 42 | 128 | 71 | 12 camera-unreliable, 50 insufficient-history, 8 unconfirmed, 32 lost |
| Video only | 7 | 125 | 68 | 13 camera-unreliable, 50 insufficient-history, 3 unconfirmed, 32 lost |
| Video only | 2024 | 123 | 66 | 12 camera-unreliable, 50 insufficient-history, 2 unconfirmed, 32 lost |
| Video + 37 overlay-free hard frames, 270 updates | 42 | 117 | 66 | 3 camera-unreliable, 50 insufficient-history, 20 lost |
| Video + 37 overlay-free hard frames, 270 updates | 7 | 117 | 66 | 6 camera-unreliable, 50 insufficient-history, 1 unconfirmed, 20 lost |
| Video + 37 overlay-free hard frames, 270 updates | 2024 | 117 | 66 | 5 camera-unreliable, 50 insufficient-history, 1 unconfirmed, 20 lost |
| Video + 37 overlay-free hard frames, 540 updates | 42 | 123 | 72 | 6 camera-unreliable, 50 insufficient-history, 3 unconfirmed, 20 lost |
| Video + 37 overlay-free hard frames, 540 updates | 7 | 117 | 66 | 4 camera-unreliable, 50 insufficient-history, 3 unconfirmed, 20 lost |
| Video + 37 overlay-free hard frames, 540 updates | 2024 | 117 | 66 | 5 camera-unreliable, 50 insufficient-history, 2 unconfirmed, 20 lost |

The supplemented fit is pinned at **exactly 117 instances and 66 forecast-ready histories under
every seed at the matched budget**, while its confidence-0.50 box count moves across a 20-box span
in the same three fits. ByteTrack's association absorbs the box-level variation and the tracker
output is a property of the supplement and the budget, not of the seed. The control is the side
that moves, 128, 125 and 123 instances and 71, 68 and 66 histories, so the shortfall narrows with
the seed: −11, −8 and −6 instances and −5, −2 and 0 histories. At seed 2024 the two fits match the
same 66 forecast-ready histories, so the history gap is not universal; what holds in every seed
is that the supplemented arm never exceeds the control, and that its shortfall against the
control comes from reef-exit, 117 instances against 122, 119 and 117, with mimic-reappearance
contributing 0 against 6 in every seed.

## The equal-schedule arm at 540 updates

Reported separately, as T-021 did for its equal-schedule rerun: the supplement runs the control's
30-epoch schedule at 18 minibatches, so it spends 540 optimizer updates against the control's 270
and this is not a matched-update comparison. It is read as a bound on what the missing updates
were worth, per seed.

| Metric | Control 7 at 270 | Supplement 7 at 540 | Control 42 at 270 | Supplement 42 at 540 | Control 2024 at 270 | Supplement 2024 at 540 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AP50 | 71.81% | 67.93% | 71.08% | 67.83% | 70.63% | 66.92% |
| AP50–95 | 50.59% | 37.90% | 50.93% | 41.32% | 51.81% | 37.28% |
| Precision at 0.50 | 96.64% | 97.00% | 93.22% | 97.46% | 98.28% | 98.11% |
| Recall at 0.50 | 55.29% (115/208) | 46.63% (97/208) | 52.88% (110/208) | 55.29% (115/208) | 54.81% (114/208) | 50.00% (104/208) |
| False positives on 44 empty frames at 0.50 | 0 | 1 | 1 | 0 | 0 | 0 |
| Precision at 0.10 | 41.55% | 34.97% | 41.53% | 37.37% | 38.74% | 35.52% |
| Recall at 0.10 | 72.12% (150/208) | 72.12% (150/208) | 73.08% (152/208) | 69.71% (145/208) | 71.15% (148/208) | 70.19% (146/208) |
| False positives on 44 empty frames at 0.10 | 44 | 43 | 37 | 25 | 53 | 45 |
| Camouflaged boxes matched at 0.10 | 2/22 | 0/22 | 1/22 | 0/22 | 1/22 | 0/22 |
| Matched tracking instances | 125 | 117 | 128 | 123 | 123 | 117 |
| Matched forecast-ready histories | 68 | 66 | 71 | 72 | 66 | 66 |

Doubling the budget buys boxes only sometimes: +14 at seed 42 (101 → 115, passing the same-seed
control 110), −2 at seed 7 (99 → 97 against 115) and +23 at seed 2024 (81 → 104 against 114). It
buys forecast-ready histories only once, 66 → 72 at seed 42, and 66 → 66 at seeds 7 and 2024,
where the same-seed controls sit at 68 and 66. T-021's reading — that the overlay-free residual
is a training-budget effect that a 30-epoch schedule removes — holds for the fit it measured and
not as a property of the recipe: two of three seeds still trail the control at 540 updates. What
does survive is the rank-quality cost: AP50–95 falls further under every seed, to 37.28–41.32%
against the control's 50.59–51.81%, and no camouflage box is matched at 0.10 in any of the nine
supplemented fits measured here.

## Verdict

The confidence-0.50 recall gap survives the seed change and is wider than the published fit. The
supplemented arm matches fewer boxes than its own control in all three seeds, 101 against 110, 99
against 115 and 81 against 114, a 24-box range with a median of −16, and it is worse on AP50,
AP50–95, confidence-0.10 precision and confidence-0.10 empty-frame false positives in every
seed. T-021's −9 boxes is therefore a lower bound on the deficit, not an estimate of it. The
support for the recipe decision is strengthened: these 37 frames cost boxes at the matched budget
under every seed measured, the arm ends at or below the control in every recording, and in
mimic-reappearance it keeps no box at all at seed 42 and two or three at the other two seeds
against six, seven and six.

The confidence-0.10 camouflage gain does not survive. T-018's four extra camouflage matches came
from one published checkpoint, and at T-021's final-epoch rule the arm matches no camouflage box
at 0.10 in any of the six matched-budget fits or the three 540-update fits, against one, two and
one for the control. This is not a seed-size question: nine fits under three seeds and two
budgets give a point estimate of zero. The associated confidence-0.10 behaviour does survive and
is consistently adverse — lower precision by 11.45, 20.26 and 14.35 points and 17, 31 and 29 more
empty-frame false positives — so the arm spends its low-confidence budget on false boxes in every
seed.

The forecast-ready history shortfall survives in direction but not in size. The supplemented fit
reports 66 forecast-ready histories under all three seeds while the control reports 71, 68 and 66,
so the shortfall is −5, −2 and 0 and the two tie at seed 2024. Because the supplemented tracker
output does not move at all while its box count spans 20, the shortfall is a property of the
supplement and the budget, and it is bounded by the control's own spread of five histories: at
three seeds this study can say the arm never exceeds the control, not that it always trails it.

The 540-update advantage does not survive. It reproduces exactly at seed 42 — 115 boxes and 72
histories against the same seed's 110 and 71, both matching T-021 — and it disappears at the
other two seeds, 97 and 104 boxes against 115 and 114, and 66 and 66 histories against 68 and 66.
A recipe decision cannot rest on the doubling: the same 540 updates give −18, +5 and −10 boxes
against the same-seed control, a 23-box range, and only one of three seeds clears it.

The supported recipe decision is unchanged and now carries a seed bound: keep the reviewed
overlay-free hard frames out of the default training set. The residual is not a coverage effect
that more training reliably repairs, the confidence-0.10 camouflage and empty-frame behaviour is
worse in every seed, and the one number that favoured the arm at 540 updates is a single-seed
artefact. Three fits per arm bounds the direction of an effect, not its size, and the 0.50 box
count's 20-box span on the supplemented side is the number to carry forward.

## Cohort rebuild, duplicates, rights and split reservation

The cohort was rebuilt from its committed JSON through the T-018 `prepare` path and compared byte
for byte, reproducing at sha256 `d0625704…` in a run that re-decoded every reviewed source frame,
re-applied the overlay rule, re-checked every recorded frame hash and re-ran the duplicate audit
over all 1,154 field-v1 frames. The duplicate audit reports no recording-group overlap, no exact
duplicate and no near-duplicate at the five-bit threshold; the overlay-free frames come 16 bits
from the nearest field-v1 frame, and the within-clip minimum strides are 26, 116 and 55 frames.

The rights check re-read the corpus manifest for every supplement frame: all 37 are
training-permitted and licence-verified, no supplement frame or recording group belongs to the
field-v1 split, and the supplemented export contains the frozen train and development splits
only.
The test groups stay reserved: `commons-noaa-wk215-deep-sea-octopuses` and
`figshare-34021392` contribute zero images to any of the nine training arms, the 23 development
images used for checkpoint selection are byte-identical in every arm, and every operating-point
row comes from the benchmark's development assets.

## Reproduce

Build the RF-DETR environment as its own directory, because `transformers==5.4.0` is not in the
lockfile and `uv sync` prunes it from the project `.venv`.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/ablate_overlay_free_seed_variance.py
cohort=/Users/lucas/PythonProjects/octopath-artifacts/field-v1
corpus=/Users/lucas/PythonProjects/octopath/data
out=artifacts/overlay-free-seed-variance
weights=/Users/lucas/PythonProjects/octopath-artifacts/pretrained/rf-detr-nano.pth

artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" prepare \
  --corpus "$corpus"
# `prepare` rebuilds the committed cohort and fails unless cohort.json matches byte for byte.
for seed in 42 7 2024; do
  for fit in video-only video-plus-hard-clips; do
    artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" run \
      --fit "$fit-seed-$seed" --checkpoint "$weights"
  done
done
for seed in 42 7 2024; do
  artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" run \
    --fit "video-plus-hard-clips-equal-30-seed-$seed" --checkpoint "$weights"
done
for fit in video-only-seed-42 video-plus-hard-clips-seed-42 video-only-seed-7 \
  video-plus-hard-clips-seed-7 video-only-seed-2024 video-plus-hard-clips-seed-2024 \
  video-plus-hard-clips-equal-30-seed-42 video-plus-hard-clips-equal-30-seed-7 \
  video-plus-hard-clips-equal-30-seed-2024; do
  artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" replay \
    --fit "$fit"
done
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" report \
  --equal-seeds 42 7 2024
make check
```

`run` fits one arm at one schedule under one process seed and records the resolved schedule, the
selected and final epoch, the optimizer-update counts, the per-epoch validation trajectory, the
per-group weight digests of both checkpoints, then scores the final-epoch checkpoint. `replay`
names the checkpoint it replays and refuses to run if the weights changed. `report` re-verifies
the cohort rebuild, every training export, the resolved trainer options, the declared update
budget, the checkpoint hashes behind every score and replay, the seed-42 reproduction of T-021's
three fits, the distinct trajectories and final weights per seed, the test-group reservation and
the matched update count before writing. The three matched-update pairs trained in 545, 408 and
511 s (control) and 336, 497 and 433 s (supplement), the three 540-update fits in 1460, 1125 and
1216 s, each ByteTrack replay in 1.3 to 6.4 minutes, and the cohort rebuild in 96 s, on an Apple M3 with
the host otherwise idle except for one replay running alongside a fit.

## Follow-ups

Three gaps need separate work and are proposed, not filed.

- **Score a video-only control at the 540-update budget under the same seeds.** The equal-schedule
  arm compares 540 updates against a 270-update control and its pass at confidence 0.50 is
  seed-specific, so the budget question this study bounds is still open. Done when: the control is
  trained for 60 epochs of nine minibatches under at least three process seeds, scored at its
  final checkpoint, and compared with the 540-update overlay-free arm at the same update count and
  the same seeds. Verify: record both schedules, the selected and final epoch, weight digests,
  every operating point, empty-frame false positives, camouflage matches, and ByteTrack matched
  instances and forecast-ready histories per seed, with the spread. Depends on: T-021, T-022.
  [Evidence](field-overlay-free-seed-variance.md)
- **Compare the two arms at matched precision under the same three seeds.** T-025 shows the
  box-level gap disappears at matched precision on T-019's selected checkpoints, but the
  final-epoch checkpoints and the seed spread have not been rescored that way, and the
  supplemented arm is less precise at 0.10 than the control in every seed here. Done when: both arms report a
  development-selected threshold alongside 0.50 and 0.10 under at least three process seeds at
  the final epoch, with the precision-recall curve the threshold was selected from. Verify: record
  each seed's curve, threshold, true and false positives and empty-frame false positives at all
  three operating points. Depends on: T-022, T-025. [Evidence](field-matched-precision.md)
- **Widen the seed sample before quoting the gap's size.** The confidence-0.50 box count spans 20
  on the supplemented side and 5 on the control across three seeds, so three fits bound the
  direction of the gap but not its magnitude, and the median −16 is an order statistic of three
  samples. Done when: the matched-budget pair is refitted under at least six process seeds and the
  report gives the distribution of the paired difference rather than its range. Verify: record the
  per-seed trajectory, digests, operating points and tracker counts, and state the confidence
  interval or the full ordered set. Depends on: T-022. [Evidence](field-overlay-free-seed-variance.md)
