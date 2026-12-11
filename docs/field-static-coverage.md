# Static-camera training coverage for the bait-camera failure

The corpus cannot supply field static-camera coverage, and the nearest available deployment-like
field material **hurts**: adding 23 reviewed held-view seabed frames from two NOAA ROV recording
groups drops development AP50 from **71.08% to 34.91%** at the same 270 optimizer updates, and the
held-out recording falls with it, **1.19% to 0.34%**. No stratum improves. The conclusion is not
that static coverage is useless — it is that this corpus has no footage that resembles the
deployment view closely enough to test that hypothesis, and the audit below says why in detail.
[T-027 final test](field-test-gates.md) · [T-021 rule](field-checkpoint-selection.md) ·
[Per-arm report](../tools/annotate/field-v1/verification/static-coverage-report.json) ·
[Review evidence](../tools/annotate/evidence/static-coverage-report.json)

## What the corpus holds

30 of the 73 acquired videos carry `camera_mode: static`, in 21 recording groups. Three of those
groups are the field-v1 split itself (`commons-octopus-vulgaris-5919` = reef-exit,
`commons-an-octopus-is-visiting-00384-49520` = observatory-kelp, `figshare-34021392` = the bait
camera) and stay reserved. The other **18 groups / 27 assets** are disjoint from every field-v1
group and carry `training` in their permitted uses — they are the pool this ticket was written
against.

Every one of them is laboratory, aquarium or macro footage. All 18 are rejected, each with its
reason, in the [review evidence](../tools/annotate/evidence/static-coverage-report.json)
(`corpus_audit.rejected_groups`): ten are laboratory behavioural or physiological rigs (arm-kinematics
tank, striped-octopus PVC shelter, puzzle tank, four mirror-self-recognition tanks, isopod
consumption trays, projection-stimulus trials at five figshare records, circular contrast tank), two
are aquaria, one is an ultrasound scan of suckers, one is a macro close-up of an egg cluster with no
separable animal outline, and six of them are below the usable resolution bar (640×480, 720×576 or
854×480) on top of their content. Reviewed frames were decoded and inspected for the ambiguous ones
rather than judged from metadata alone: `figshare-29494452` frame 200 is a bare glass tank with a
plastic pipe and burned-in captions, `commons-plos-0134152-striped-octopus` frame 40 is a
teacher-raised animal on artificial gravel, and `commons-eggs-of-giant-pacific-octopus` frames 0, 30,
90, 150, 180 and 300 show eggs filling the frame.

The only field footage outside field-v1 that shows a held view of a natural seabed is the NOAA Ocean
Exploration ROV set. One of its six clips (`commons-noaa-new-octopus-speci-deep-waters`) is 640×360
and rejected on resolution; `wk215` is the reserved brooding test group; `graneledone-flees` and
`flapjack` were the T-018 training clips; and `graneledone-seafloor` is a single admissible
frame before the ROV closes in and the captions begin. That leaves `very-deep-ghostlike` (1,281
frames of a held station over one animal on sediment) as the only clip that can carry a cohort —
which is why the result below is measured on ROV held views, not on a bolted static camera.

## Design

The comparison keeps the frozen recipe and the matched-update budget. The control arm is the
unchanged 37-image video-only training export. The supplemented arm adds 23 reviewed frames from
two training recording groups, and a third recording group is held out of every fit and used only
for the untouched per-clip read.

| Arm | Training images | Minibatches/epoch | Epochs | Optimizer updates |
| --- | ---: | ---: | ---: | ---: |
| Video only | 37 | 37 // 4 = 9 | 30 | 270 |
| Video + 23 static-view frames | 60 | 60 // 4 = 15 | 18 | 270 |

Both arms score the checkpoint saved at the end of their own last scheduled epoch
(`training/weights/last.pt`), which is [T-021's rule](field-checkpoint-selection.md); no
development-selected checkpoint is consulted for the comparison. Batch 4, 384 px, DINOv2 encoder
frozen, AdamW at 1e-4, `patience` equal to the epoch budget, process seed 42, `workers=0`, same
SHA-256-pinned RF-DETR Nano initializer.

| Item | Value |
| --- | --- |
| Training groups | `commons-noaa-very-deep-ghostli--moana-2016` (22 frames), `commons-noaa-graneledone-boreo-ca-seafloor` (1 frame) |
| Held-out group | `commons-noaa-flapjack-octopus-seafloor` (9 frames, 1.3%–43.9% box area) |
| Review evidence | `tools/annotate/evidence/static-coverage-report.json`, SHA-256 `3c33e603ae38c9e1…` |
| Cohort | `verification/static-coverage-cohort.json`, SHA-256 `c4d0b3b2e6dbbadc…` |
| Training-export fingerprints | control `121b19057f7bea14…250e6ce1`, supplemented `7ab1ef5438ded8a6…a117796a2e6` |
| Benchmark / split fingerprints | `0ab35cee…a36d04e163962aa1660da1c4e3c20` / `7bffe11f07ba1671…bb0381d53` |
| Control weight digests (`model`/`train_model`/`ema`) | `1d8b3431a645d4e5…` / `f1808706389ff5d1…` / `1d8b3431a645d4e5…` |
| Supplemented weight digests | `2c207c1ce96f90da…` / `344dac032048e3e4…` / `2c207c1ce96f90da…` |
| Optimizer updates recorded in both saved payloads (`ema_updates`) | 270 and 270 |

The control's weight digests are the ones T-021 and T-022 published for the seed-42 control, so the
recipe scored here is the recipe those studies published. Checkpoint file `sha256` is not a content
hash on this instrument: the payload embeds the run's absolute dataset and project paths, so the two
arms are compared by weight-group digest and by metrics, never by file bytes.

## Instrument check before any supplemented number

The control had to reproduce the published development instrument exactly before the supplemented
arm's numbers were read. It does, at quality and at weight level.

| Check | Published | Reproduced |
| --- | ---: | ---: |
| AP50 (252 reviewed development frames) | 71.08% | 71.08% |
| AP50–95 | 50.93% | 50.93% |
| Precision at 0.50 | 93.22% | 93.22% |
| Recall at 0.50 | 52.88% (110/208) | 52.88% (110/208) |
| Weight digests | `1d8b3431…` / `f1808706…` / `1d8b3431…` | identical |
| Validator AP50 at the selected epoch (30 of 30) | 64.87% | 64.87% |

`report` refuses to write unless the two arms agree on the scored rows, the inference configuration
and the benchmark provenance, and unless each fit's final checkpoint hash is the one that was
scored and each fit spent exactly 270 updates.

## Results

Every development number scores the same 252 reviewed development frames, including the 44 explicit
negatives, at confidence 0.50 and 0.10 with IoU 0.50. The held-out column scores the nine reviewed
frames of `commons-noaa-flapjack-octopus-seafloor` with the same evaluator.

| Metric | Video only | Video + 23 static-view frames | Delta |
| --- | ---: | ---: | ---: |
| Development AP50 | 71.08% | 34.91% | **−36.17** |
| Development AP50–95 | 50.93% | 25.03% | **−25.90** |
| Precision at 0.50 | 93.22% | 100.00% | +6.78 |
| Recall at 0.50 | 52.88% (110/208) | 0.48% (1/208) | **−52.40** |
| Matched boxes at 0.50 | 110 | 1 | −109 |
| False positives on 44 empty frames at 0.50 | 1 | 0 | −1 |
| Precision at 0.10 | 41.53% | 16.17% | −25.36 |
| Recall at 0.10 | 73.08% (152/208) | 54.81% (114/208) | −18.27 |
| False positives on 44 empty frames at 0.10 | 37 | 93 | +56 |
| Small boxes (≤1% area) matched at 0.50 | 0/3 | 0/3 | 0 |
| Small boxes matched at 0.10 | 0/3 | 0/3 | 0 |
| Camouflage boxes matched at 0.50 | 0/22 | 0/22 | 0 |
| Camouflage boxes matched at 0.10 | 1/22 | 0/22 | −1 |
| Held-out AP50 (bait-like ROV clip) | 1.19% | 0.34% | **−0.85** |
| Held-out AP50–95 | 0.24% | 0.06% | −0.18 |
| Held-out matched at 0.50 | 0 of 9 | 0 of 9 | 0 |
| Held-out false positives at 0.50 / 0.10 | 7 / 12 | 0 / 34 | −7 / +22 |

Per-clip development AP50 falls in three of the four recordings and moves in red-sea-camouflage
only where neither arm matches a box at 0.50: reef-exit 95.42% → 60.14% (103 → 1 matched boxes),
observatory-kelp 26.59% → 6.66% (1 → 0), mimic-reappearance 46.87% → 19.92% (6 → 0) and
red-sea-camouflage 6.97% → 11.76% (0 → 0). The confidence-0.50 loss is therefore concentrated in
reef-exit, the development recording closest to the supplement's held seabed view
([per-clip records](../tools/annotate/field-v1/verification/static-coverage-report.json)).

## Verdict

No. The held-out static-view recording does not improve — it falls from 1.19% to 0.34% AP50, with
no box matched at 0.50 in either arm and the control's single 0.10 match (1 of 9) gone in the
supplement — and development performance
collapses: AP50 −36.17 points, AP50–95 −25.90, and the confidence-0.50 operating point effectively
switches off, 110 matched boxes down to one, exactly the calibration shift T-021 and T-022 measured
for the empty-interval arm. The supplement keeps its precision at 0.50 only because it stops
emitting boxes. At 0.10 it emits more low-confidence boxes than the control (93 empty-frame false
positives against 37) and matches fewer true ones (114 against 152). The small stratum is 0/3 in
both arms, so this study adds no small-object evidence either way; the held-out references bottom
out at 1.3% area, above the 1% small threshold.

Two limits keep this from being a verdict on static-camera coverage itself. First, the cohort is
not a static camera: it is a deep-sea ROV holding station, which is the closest deployment-like
field view the corpus has but still a moving vehicle, and the review records that deviation.
Second, both training clips carry a publisher watermark band that no review box touches; no frame
was painted, so the complement adds an out-of-domain element the control does not have. What the
measurement establishes is narrower and still useful: the frozen recipe at a matched 270-update
budget cannot absorb 23 extra field frames from a different recording, camera and depth without
losing most of its development quality — a convergence cost far larger than the 5.00 AP50 points
T-021 measured for the overlay-free hard-clip arm, measured here on a cohort whose subjects sit on
natural sediment rather than on reef — and the deployment-like held-out clip is not rescued by it. The hypothesis
that static-camera training coverage would fix the bait camera therefore remains **untested**,
because the footage needed to test it does not exist in this corpus outside the reserved split.

## Seeds

Only process seed 42 was fitted. The run had already reached its wall-clock budget when the seed-42
pair finished (the two fits took 398 s and 497 s, the cohort build 240 s, development scoring 83 s
of CPU plus model load), so the second seed was not run and the report deliberately reports a single
fit per arm. T-022 is the reason this is stated rather than glossed: a single-seed difference of this
size is far outside the seed spread those studies measured (development AP50 spans 1.18 points
across three seeds for the control and 2.34 for a supplemented arm), so the direction of the
development loss is not a seed artefact, but its size is one fit's estimate and a second seed would
have bounded it. The held-out difference (−0.85 points on a 9-frame reference set) is within the
noise a single seed can produce and is reported as an observation, not an effect.

## Cohort rebuild, duplicates, rights and isolation

`prepare` re-decoded all 32 reviewed frames, re-hashed them, re-checked every box against the
recorded overlay rectangles and re-ran the duplicate audit over all 1,154 decoded field-v1 frames
(725 train, 257 val, 172 test; the test partition is read for integrity only). It reports zero
recording-group overlaps, zero exact duplicates and zero near-duplicates at the five-bit perceptual
threshold; the minimum cross-clip perceptual distance is 14 bits and the minimum within-clip stride
between admitted frames is 20 frames. The two training groups and the held-out group are disjoint
from each other and from all seven field-v1 groups, the held-out group contributes no frame to either
fit, and its frames informed neither the cohort nor the schedules. All 32 frames are
licence-verified and training-permitted, none belongs to the field-v1 split, and the supplemented
export contains the frozen train and development partitions only.

## Reproduce

```bash
UV_PROJECT_ENVIRONMENT="$PWD/artifacts/rfdetr-env" \
  uv sync --locked --extra ml --extra rfdetr --extra evaluation

runner=tools/annotate/field-v1/ablate_static_coverage.py
dataset=/Users/lucas/PythonProjects/octopath-artifacts/field-v1
corpus=/Users/lucas/PythonProjects/octopath/data
weights=/Users/lucas/PythonProjects/octopath-artifacts/pretrained/rf-detr-nano.pth
out=artifacts/static-coverage

artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --output "$out" prepare \
  --corpus "$corpus"
for arm in video-only video-plus-static-coverage; do
  artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --output "$out" fit \
    --arm "$arm" --seed 42 --checkpoint "$weights"
  artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --output "$out" heldout \
    --arm "$arm" --seed 42 --corpus "$corpus"
done
artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --output "$out" report --seeds 42
make check
```

`prepare` rebuilds the reviewed cohort and fails unless the evidence file, the frame hashes, the
overlay clearance, the rights and group-isolation checks and the 270-update arithmetic all hold.
`fit` trains one arm at its own schedule, records the resolved schedule, the selected and final
epoch, the update count and the per-group weight digests of the checkpoint, then scores development.
`heldout` scores the reserved recording group at the fit's final-epoch checkpoint with the unchanged
evaluator and refuses if a referenced frame changed since the cohort build. `report` re-verifies the
cohort, both exports, the resolved options, the matched update budget, the two arms' shared scored
rows and the nine-frame held-out reference set before writing
`verification/static-coverage-report.json`.

## Follow-ups

Proposed, not filed.

- **Acquire field static-camera footage that resembles the bait camera.** The corpus has no static
  BRUV material outside the reserved split, so this ticket's hypothesis is untestable as written.
  Done when: at least two training-permitted static-camera deployments with natural substrata and
  small, distant subjects are acquired and reviewed, and a cohort from one is fitted and scored
  against a held-out recording from another under the matched 270-update budget. Verify: rights,
  overlay and group-isolation audits, the duplicate check against every decoded field-v1 frame,
  both arms' weight digests and every operating point. Depends on: T-033, T-027.
  [Evidence](field-static-coverage.md)
- **Bound the supplement's development cost across seeds.** This study fitted one seed because its
  wall-clock budget ran out after the seed-42 pair; the −36.17-point development AP50 loss is far
  outside the known seed spread but its size is one fit's estimate. Done when: both arms are refitted
  under at least three process seeds at the same schedules and the report states the per-seed
  operating points and the spread. Verify: record the resolved schedule, the selected and final
  epoch, weight digests, every operating point and the held-out per-clip AP50 per seed. Depends on:
  T-033, T-022. [Evidence](field-static-coverage.md)
- **Re-derive the corpus's camera modes for training use.** Six of the nine field clips that can
  supply deployment-like views are labelled `moving` because the review classified the vehicle, not
  the view, so cohort builders have to re-inspect them by hand. Done when: the reviewed camera-mode
  record states, per asset, whether the camera holds station at any interval and where those
  intervals are. Verify: the recorded intervals and the reviewed frames that support them. Depends
  on: T-013. [Evidence](camera-modes.md)
