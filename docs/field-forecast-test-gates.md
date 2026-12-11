# Deployed forecast error and coverage on the reserved field-v1 test groups

The forecast gate is **unmeasurable on the reserved field-v1 test split at the final-test detector
quality. Zero of 28 eligible origins produced a deployed two-second forecast across 83 reserved
requests**, so deployed ADE, FDE, per-step coverage and mean radius are null at all ten horizons.
The suppression census is complete and it is the result: **5 requests were excluded by camera
(all `initial_frame`, all on brooding aggregation) and 50 by insufficient reviewed history**, and of
the 28 eligible bait-camera origins **25 had no detection at IoU 0.50 above the 0.10 confidence
floor, 2 had a detection without a confirmed match and 1 was still in identity warmup**. The calibration pool is one assigned independent group
(commons-mimic-octopus-video), four short of the configured five, and it contributed zero origins,
so every radius is null at the configured 90% nominal coverage regardless of the origin count. The
T-027 detector and tracker gate reproduces exactly before any forecast number is read: mAP@0.50
29.66%, IDF1 13.62%, 35 of 443 matched instances and no matched forecast-ready history, at identical
checkpoint weight digests.
[Forecast gate report](../tools/annotate/field-v1/verification/forecast-test-gates.json) ·
[Origin ledger](../tools/annotate/field-v1/verification/forecast-test-origins.json)

## The gate is reproduced before any forecast number is read

The final-test detector of [T-027](field-test-gates.md) is refitted once from the frozen recipe in
this ticket's worktree, and the runner refuses to open a forecast stage unless the development
instrument check passes inside that fit and the reserved-test detection and tracking records equal
the committed T-027 verification files field by field. Everything below is attributable to that
detector.

| Reproduction check | T-027 recorded | This run | Verdict |
| --- | --- | --- | --- |
| Development instrument AP50 (checked inside the fit, before any test frame) | 71.08% | 71.08% | reproduced |
| Training-export fingerprint | `121b1905…117796a2e6` | `121b1905…117796a2e6` | reproduced |
| Weight digests `model` / `model`-`ema` | `1d8b3431…c4e7f0` | `1d8b3431…c4e7f0` | reproduced |
| Weight digest `train_model` | `f1808706…d2ecd4e` | `f1808706…d2ecd4e` | reproduced |
| Checkpoint file SHA-256 | `c499c818…f316885b3` | `19c7e2a7…e3f01dd09` | differs |
| Detection AP50 / AP50–95 | 29.66% / 15.48% | 29.66% / 15.48% | reproduced |
| Detection AP50 per recording | 11.93% / 77.80% | 11.93% / 77.80% | reproduced |
| Reviewed rows, observations, coverage, ignored ambiguous detections | 172 rows, 22 ignored | identical records | reproduced |
| Duplicate and rights checks | 0 duplicates, rights verified | identical records | reproduced |
| IDF1 / HOTA / DetA / AssA | 13.62% / 25.40% / 9.90% / 71.02% | identical to 15 digits | reproduced |
| Matched instances / matched forecast-ready histories | 35 of 443 / 0 | 35 of 443 / 0 | reproduced |
| Tracker suppression counts | 70 insufficient history, 31 lost, 7 unconfirmed, 3 camera-unreliable | identical | reproduced |
| Camera policy and tracker settings | `auto`, ByteTrack 0.50 / 0.10 | identical | reproduced |

The checkpoint **file** SHA-256 is the one recorded value that does not reproduce: the serialized
container bytes are not stable across fits, while the content digests of all three weight groups are
identical and every downstream record — development instrument, test detection, test tracking — is
equal to T-027's. Two independent refits in this worktree (832 s and 411 s) wrote files hashing
`8ba5e472…6f97e245a310` and `19c7e2a7…e3f01dd09`, both with T-027's weight digests and identical
scores, and the whole forecast stage replayed from the second fit produced a byte-identical origin
ledger (`f1eb8c1e…2434188b5`) and forecast records. The weight digests, not the file hash, are the
content identity, so this is a recorded observation rather than a gate:
`detector_gate.checks.checkpoint_weights_identical_to_t027_control` passes and
`detector_gate.observations.checkpoint_file_sha256_reproduced` is false.

## Folds, camera policy and the forecaster

The forecast folds, camera modes and configuration are the published T-015 ones, re-derived and
refused if they move; only the detector is swapped for T-027's.

| Fold | Recording groups | Purpose |
| --- | --- | --- |
| Train | `furvus-tci-ethogram-pilot` | Residual GRU windows (oracle histories) |
| Selection | `commons-an-octopus-is-visiting-00384-49520`, `commons-kora27-red-sea`, `commons-octopus-vulgaris-5919` | Velocity window, model selection, tracker operating point |
| Calibration | `commons-mimic-octopus-video` | Empirical radial calibration pool |
| Test | `commons-noaa-wk215-deep-sea-octopuses`, `figshare-34021392` | Deployed error and coverage, spent once |

Development clips keep their audited per-clip modes (reef-exit stabilized, observatory-kelp static,
red-sea-camouflage stabilized, mimic-reappearance stabilized) and the training clip stays
stabilized. The reserved test clips run the camera policy T-027 pre-registered before any test
inference, `auto`, which the pipeline resolves to a fixed source reference for the static bait
camera and to adaptive registration for brooding aggregation. The pipeline runs the configured 0.10
detection floor and 0.50 ByteTrack confirmation.

Selection on the final-test detector reproduces the published decision: the 0.8-second velocity
window wins (normalized deployed ADE 0.1288 against 0.1454 at 0.4 s and 0.1318 at 1.2 s), and
**constant velocity is selected** because the residual GRU improves paired moving ADE by only 3.70%
against the required 10%. The stationarity caveat of T-015 repeats: the selection cohort has no
paired stationary origin, so the stationary non-inferiority leg is null. The GRU was fitted on 59
training windows (56 with scored targets, best epoch 41 of 56) and its checkpoint is byte-identical
to T-015's, `9a7c5766…0ec576d3c10`, because oracle training windows do not depend on the detector.
The recorded epoch-41 validation loss differs from T-015's in the fifth decimal (0.069659 against
0.069681); the selected epoch, the saved checkpoint and the selected model are unchanged.

## The origin ledger on the reserved test groups

A request is the first reviewed unambiguous observation for an identity and then the first such
observation at least 0.2 s after its previous request, so the ledger is detector-independent and
reproduces T-015's per-clip request counts exactly: 35 on brooding aggregation, 48 on bait camera.

| Primary reason | Bait camera | Brooding aggregation | Total |
| --- | ---: | ---: | ---: |
| Requests | 48 | 35 | 83 |
| Camera exclusions (before history) | 0 | 5 | 5 |
| — `initial_frame` | 0 | 5 | 5 |
| Insufficient reviewed history | 20 | 30 | 50 |
| **Eligible origins (reviewed history ready)** | 28 | 0 | 28 |
| — missing detection at IoU 0.50 above the 0.10 confidence floor | 25 | 0 | 25 |
| — detection without a confirmed match | 2 | 0 | 2 |
| — identity warmup (association younger than 2.0 s) | 1 | 0 | 1 |
| **Deployed forecasts issued** | 0 | 0 | 0 |

Camera exclusions and insufficient-history suppressions are counted separately and they are
disjoint: a request excluded by an unreliable camera reference never reaches the history test, and a
request with too little reviewed history never reaches the tracker. Against T-015 the only change is
one bait-camera request that used to be a missing detection and is now an identity-warmup
suppression — the final-test detector finds one more instance than the T-012 checkpoint did, and
that instance's association is too young to forecast.

The tracker's own suppression census, scored over confirmed track records rather than requests,
agrees on the outcome and counts a different population: 70 insufficient-history, 31 lost, 7
unconfirmed and 3 camera-unreliable track records, and 0 of 111 reviewed track records carry a
two-second history at the configured operating point. Both instruments say the same thing, so the
gap is supply, not accounting.

## Missing targets by horizon

Eligible origins keep shrinking with horizon because reviewed labels end, not because forecasts
fail: 2 of the 28 eligible origins have no 0.2 s target and 20 have no 2.0 s target.

| Horizon (s) | Eligible origins | Eligible without target | Reviewed targets | Deployed forecasts | Missing forecasts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 28 | 2 | 26 | 0 | 26 |
| 0.4 | 28 | 4 | 24 | 0 | 24 |
| 0.6 | 28 | 6 | 22 | 0 | 22 |
| 0.8 | 28 | 8 | 20 | 0 | 20 |
| 1.0 | 28 | 10 | 18 | 0 | 18 |
| 1.2 | 28 | 12 | 16 | 0 | 16 |
| 1.4 | 28 | 14 | 14 | 0 | 14 |
| 1.6 | 28 | 16 | 12 | 0 | 12 |
| 1.8 | 28 | 18 | 10 | 0 | 10 |
| 2.0 | 28 | 20 | 8 | 0 | 8 |

The eight reviewed two-second bait-camera targets are the same eight T-015 recorded from reviewed
labels; none of them is reached by a deployed history.

## Calibration pool and null radii

The calibration pool rules are applied as configured: five independent groups, 30 residuals per
horizon, 90% nominal marginal coverage, and a null radius wherever either threshold is unmet. The
pool is one assigned group, contributing zero origins, because all nine mimic-reappearance requests
were excluded by an unreliable camera reference under their audited stabilization mode (6
`insufficient_background_match`, 2 `reference_warmup`, 1 `initial_frame`).

| Horizon (s) | Samples | Independent groups | Group shortfall | Sample shortfall | Radius | Reason for null |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0.2 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 0.4 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 0.6 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 0.8 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 1.0 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 1.2 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 1.4 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 1.6 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 1.8 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |
| 2.0 | 0 | 0 | 5 | 30 | null | 0 of 30 residuals; 0 of 5 groups |

`calibration.status` is `unavailable`, `calibration.radii_normalized` is ten nulls, and the pool's
assignment is four groups short before any residual is counted. The calibration fingerprint
`dda78ceb…3bc0e1edecb` is recorded in the report and recomputed from the stored pool by the
`report` command, which fails if the radii, the per-horizon counts or the digest move.

## Deployed error, per-step coverage and mean radius

All five quantities the ticket asks for are null, and each null has a stated cause rather than a
silent zero. Deployed ADE and FDE are null at every horizon because no eligible origin produced a
forecast; per-step empirical coverage and mean radius are null for that reason and independently
because no radius exists.

| Horizon (s) | Deployed ADE | Deployed FDE | Ready origins | Scored target pairs | Radius | Mean radius | Marginal coverage |
| ---: | --- | --- | ---: | ---: | --- | --- | --- |
| 0.2 | null | null | 0 | 0 | null | null | null |
| 0.4 | null | null | 0 | 0 | null | null | null |
| 0.6 | null | null | 0 | 0 | null | null | null |
| 0.8 | null | null | 0 | 0 | null | null | null |
| 1.0 | null | null | 0 | 0 | null | null | null |
| 1.2 | null | null | 0 | 0 | null | null | null |
| 1.4 | null | null | 0 | 0 | null | null | null |
| 1.6 | null | null | 0 | 0 | null | null | null |
| 1.8 | null | null | 0 | 0 | null | null | null |
| 2.0 | null | null | 0 | 0 | null | null | null |

The paired oracle counterpart is null too, because pairing substitutes reviewed boxes only for
histories a deployed run actually produced. The paired ADE/FDE and constant-velocity gaps the
protocol requests therefore have no sample on test, and reporting any number over a handful of
manufactured origins would misstate the instrument.

Replaying the same detections and tracker under T-015's metadata-derived test modes instead of the
pre-registered `auto` policy (bait static, brooding stabilized) returns the identical census — 83
requests, 5 camera exclusions, 50 insufficient histories, 28 eligible, 0 deployed — so the verdict
is not an artifact of the camera-policy choice.

## What did not enter the run

| Contribution | Count |
| --- | --- |
| Test images in the training export | 0 |
| Test images in the development export used for checkpoint selection | 0 |
| Test recording groups overlapping training groups | 0 |
| Test origins in forecaster selection | 0 |
| Test residuals in the calibration pool | 0 |
| Thresholds tuned on test frames | 0 |
| Camera modes chosen on test performance | 0 |

The detector fit reads `images/train` only (37 images from Furvus eyebrow) and the instrument check
reads `images/val` (23 development images); the prepared export's 10-image `images/test` sampling is
never read. The forecaster is selected on the three development selection groups and calibrated on
the one development calibration group, both fixed by the published seed-42 partition that the runner
re-derives and refuses to move. The operating points are the configured 0.50 tracker and 0.10
detector confidences, and the test camera policy was committed in
[the T-027 pre-registration record](../tools/annotate/field-v1/verification/final-test-camera-policy.json)
before the first reserved-test inference pass. The duplicate check compares every training image
with every decoded test frame (0 exact duplicates, minimum perceptual distance 22 bits against a
5-bit threshold) and the rights check re-reads the corpus manifest for both test recordings.

## Verdict

**The deployed forecast gate is unmeasurable on field-v1 test at this detector and tracker
quality.** Detection does not supply forecast-ready histories: 25 of the 28 eligible bait-camera
origins have no detection at IoU 0.50 above the 0.10 confidence floor, the fleet of
brooding-aggregation instances is matched by confirmed tracks 31 times but never sustains a
two-second observation history, and 50 further requests never reach eligibility because the
reviewed labels are too short. Even a detector that supplied origins would not make the coverage
number reportable, because the split assigns one calibration group against a configured minimum of
five. Nothing here licenses a forecast-error figure on the reserved split, and none is reported.

## Reproduce

```bash
UV_PROJECT_ENVIRONMENT="$PWD/artifacts/rfdetr-env" uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/forecast_test_gates.py
dataset=/Users/lucas/PythonProjects/octopath-artifacts/field-v1
weights=/Users/lucas/PythonProjects/octopath-artifacts/pretrained/rf-detr-nano.pth
out=artifacts/forecast-test

# 1. Refit the frozen T-027 recipe, check the development instrument, score test, replay the tracker.
artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --detector-run "$out/final-test" \
  --output "$out" gate --checkpoint "$weights"

# 2. Refuse unless the gate reproduces, then run detection, tracking, selection, calibration and test.
artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --detector-run "$out/final-test" \
  --output "$out" forecast

# 3. Re-verify the run, reproduce the calibration digest and write the committed verification files.
artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --detector-run "$out/final-test" \
  --output "$out" report

make check
```

`gate` fits for 832 s and 411 s in two runs on an Apple M3 with other agents running, then scores for
about a minute; `forecast` takes about a minute once the detector streams are cached, and `report`
seconds. A spent fit is reused rather than refitted, so the reserved split cannot be spent twice. No
command writes to the installed benchmark, the corpus or the pretrained checkpoint.

## Follow-ups

The reserved split is spent, so none of these can be selected on field-v1 test performance. They are
proposed, not filed.

- **Give the forecast stage deployment-like origin supply before the next reserved split.** The
  detector misses 25 of 28 eligible bait-camera origins above the 0.10 confidence floor at IoU 0.50
  and no brooding track sustains two seconds of observation, so the forecast gate has no test
  coverage. Done when: a development-selected confidence and tracker configuration yields deployed
  forecast-ready histories on the development recordings at the configured operating point. Verify:
  per-recording gate counts, matched forecast-ready histories on development, and the unchanged
  tracker backend. Depends on:
  T-027, T-013. [Evidence](field-forecasts.md)
- **Extend the calibration pool to the configured five independent groups.** The seed-42 split
  assigns one calibration group, four short of the minimum, and it contributed no residual, so radii
  and coverage stay null even if origins appear. Done when: a calibration pool of at least five
  independent recording groups with 30 residuals per horizon exists under a pre-registered partition
  that keeps those groups out of selection and test. Verify: per-horizon group and sample counts,
  the emitted radii, and the partition proof. Depends on: T-010, T-015. [Evidence](evaluation.md)
- **Measure deployment-like forecast supply and coverage on a fresh reserved split.** Field-v1 test
  can never be used again for selection. Done when: the forecast gate is measured once on a
  field-v2 reserved split with a detector, tracker and calibration that were all fixed before
  scoring. Verify: deployed ADE/FDE by horizon, per-step marginal coverage with mean radius, and the
  suppression breakdown. Depends on: T-010, T-027, T-028. [Evidence](field-test-gates.md)
- **Record the checkpoint container-hash instability in the detector reports.** The refitted control
  reproduces T-027's weight digests but not its checkpoint file SHA-256, so a file hash cannot serve
  as the reproduction contract. Done when: the detector reports state weight digests as the
  reproduction contract and mark the file hash as run-local. Verify: the report text and a refit
  comparison. Depends on: T-021, T-027. [Evidence](field-test-gates.md)
