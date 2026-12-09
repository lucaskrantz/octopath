# Field-v1 forecast benchmark

Constant velocity with a **0.8-second velocity window** won baseline selection on the three development groups. The residual GRU improved paired moving ADE by **1.28%** over constant velocity, below the required **10%**. The cohort had no paired stationary origins with a 2.0-second target, so the stationary tolerance could not be established. On the reserved test recordings the selected model issued **0 of 83** requested matched forecasts. All test deployment errors and calibration radii are null. [Run report](../tools/annotate/field-v1/verification/forecast-benchmark.json) · [Requested origins](../tools/annotate/field-v1/verification/forecast-origins.json)

## Development selection

RF-DETR Nano and ByteTrack supplied 14 paired origins, all from reef-exit. Those origins contributed 95 scored horizon points and five 2.0-second targets. The five origins with final targets were moving. The other nine could contribute shorter-horizon errors and had unknown final motion. For comparison, the T-008 pilot supplied zero ready matched histories across all 57 requests on the four development groups.

| Forecaster | Paired oracle ADE | Deployed ADE | ADE increase | Paired oracle FDE at 2 s | Deployed FDE at 2 s | FDE increase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stationary | 371.6 px | 379.1 px | 7.5 px | 790.8 px | 803.4 px | 12.7 px |
| Constant velocity | 251.1 px | 274.5 px | 23.4 px | 608.6 px | 708.8 px | 100.2 px |
| Kalman | 330.3 px | 348.0 px | 17.6 px | 714.2 px | 760.9 px | 46.7 px |
| Residual GRU | 245.5 px | 259.7 px | 14.2 px | 610.6 px | 700.5 px | 89.9 px |

Selection ranks baselines on normalized deployed ADE. The GRU must also beat constant velocity on paired moving origins and satisfy the configured 5% ADE tolerance against the best baseline on the overall and stationary cohorts. The GRU trained on 56 usable reviewed histories from Furvus eyebrow, and used 20 reviewed histories from the selection fold for checkpoint validation. Its lowest validation loss came at epoch 41 of 56. [Forecast configuration](../configs/forecast.yaml) · [Selection protocol](evaluation.md)

## Availability and reserved test

| Fold and recording | Requested | Reviewed history ready | Matched runtime history ready |
| --- | ---: | ---: | ---: |
| Selection · Reef exit | 26 | 15 | 14 |
| Selection · Observatory kelp | 15 | 7 | 0 |
| Selection · Red Sea camouflage | 7 | 0 | 0 |
| Calibration · Mimic reappearance | 9 | 0 | 0 |
| Test · Brooding aggregation | 35 | 0 | 0 |
| Test · Bait camera | 48 | 28 | 0 |

All 35 brooding requests were excluded by camera warmup or insufficient reviewed history. On bait camera, 20 requests had insufficient reviewed history, 26 had no detection at IoU 0.50 and two had a detection without a confirmed match. No eligible request reached the identity warmup gate on test. The origin ledger records the primary reason, reference and matched track when available. It also distinguishes a ready history from a later missing target.

On all scoreable reviewed bait-camera histories, constant velocity had **109.9 px ADE** across 170 targets and **276.4 px FDE** on the eight 2.0-second targets. All eight final targets were moving, with 145.2 px moving ADE. The report gives the counts and errors at each 0.2-second step, including null deployed errors and paired gaps when the deployed sample count is zero. [Per-group and per-horizon results](../tools/annotate/field-v1/verification/forecast-benchmark.json)

## Calibration and causality

The seed-42 split reserved mimic reappearance for calibration and kept the two final-test groups separate from training and forecaster selection. Mimic yielded zero residuals at every horizon. The calibration pool had one group overall and zero contributing groups at every step. The configured minima are five contributing groups and 30 residuals per step. Radii and empirical test coverage are null at all ten steps. The earlier RF-DETR checkpoint selection used all four development groups, including mimic. This run establishes no independent end-to-end calibration for that detector and forecaster. When available, empirical coverage measures each horizon separately. Joint coverage of the predicted path requires a separate measurement. [Calibration record](../tools/annotate/field-v1/verification/forecast-benchmark.json)

A request is the first reviewed unambiguous observation for an identity, then the first such observation at least 0.2 seconds after its previous request. The collector runs the detector, ByteTrack and camera estimator in decoded presentation order. The runtime history uses current and earlier measured track observations, with a full two-second warmup after association. The paired oracle substitutes reviewed boxes for the past track measurements and uses the same camera transforms, origin time and future target mask. Future labels supply targets after collection. The replay checks every saved history against its origin timestamp, and the synthetic prefix test verifies that extending the video changes target coverage while preserving the earlier runtime history.

Development uses the audited per-clip modes. The fixed bait camera keeps the source reference, and the moving brooding ROV and Furvus training footage use stabilization. RF-DETR uses the existing 0.10 pipeline detection floor and ByteTrack starts tracks at 0.50. [Camera verification](camera-modes.md) · [Field tracking audit](field-tracking.md)

## Reproduce

Install the frozen field-v1 data and use the exact T-008 and T-012 best checkpoints recorded in the run report. Those checkpoints are local training artifacts. The original training recipes and hashes are in the detector reports. [Field-v1 installation](../tools/annotate/field-v1/README.md#reproduce) · [Pilot checkpoint](detector-pilot.md#reproduce-the-training-run) · [RF-DETR checkpoint](field-detectors.md#reproduce)

```bash
uv sync --locked --extra ml --extra evaluation
uv pip install --python .venv/bin/python 'transformers==5.4.0'
.venv/bin/python tools/annotate/field-v1/benchmark_forecasts.py \
  --dataset data/field-v1 \
  --pilot-checkpoint artifacts/detector/best.pt \
  --rf-checkpoint artifacts/rfdetr-field/training/weights/best.pt \
  --output artifacts/field-forecasts
make check
```

The runner writes the GRU checkpoint and epoch history, then freezes the selection before replaying calibration and test. The report includes resolved settings, checkpoint and manifest fingerprints, and dependency versions. The origin ledger has one entry for each requested frame and identity.
