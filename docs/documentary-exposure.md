# Longer documentary training widened the AP50 gap

Keep the 37-image control. With the same 120 training images as [T-044](documentary-comparison.md),
raising the budget from 270 to 900 updates **lowered development AP50 by another 20.25
percentage points**. The gap to the control grew from 20.62 to 40.87 points. Recall recovered
6.73 of the 50.00 points lost, leaving a 43.27-point gap. All 14 additional matches came
from reef exit. Precision fell from 90.00% to 48.81%, and false detections on empty frames
rose from zero to seven.

This single-seed diagnostic changes exposure and compute together. Thirty epochs gave the
two training sets the same number of passes. The 37-image control drops one incomplete
batch per epoch, so individual image counts can differ. The result rules out a simple
recovery at this budget for this run. It cannot establish why performance fell or predict
what an independently curated pool will do. T-044 remains the matched-update comparison.

## Development scores

Columns show control, nine-epoch supplement and 30-epoch supplement in that order.
AP50 integrates the ranked detections. Precision, recall, matches and empty-frame false
detections use confidence 0.30 and IoU 0.50. A dash means no predictions.

| Recording | AP50 (%) | Precision (%) | Recall (%) | Matches | Empty FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 71.86 / 51.24 / 30.99 | 83.97 / 90.00 / 48.81 | 62.98 / 12.98 / 19.71 | 131 / 27 / 41 | 7 / 0 / 7 |
| Reef exit | 96.59 / 76.24 / 47.62 | 98.33 / 90.00 / 55.41 | 92.19 / 21.09 / 32.03 | 118 / 27 / 41 | 0 / 0 / 0 |
| Observatory kelp | 23.31 / 8.88 / 13.52 | 31.25 / — / 0.00 | 33.33 / 0.00 / 0.00 | 5 / 0 / 0 | 4 / 0 / 3 |
| Red Sea camouflage | 5.67 / 4.46 / 5.90 | 0.00 / — / 0.00 | 0.00 / 0.00 / 0.00 | 0 / 0 / 0 | 0 / 0 / 0 |
| Mimic reappearance | 46.80 / 28.55 / 9.88 | 72.73 / — / 0.00 | 29.63 / 0.00 / 0.00 | 8 / 0 / 0 | 3 / 0 / 4 |

## Compute and verification

| Fit | Epochs × batches | Updates | Fit seconds | Final checkpoint SHA-256 prefix |
| --- | ---: | ---: | ---: | --- |
| Video control | 30 × 9 | 270 | 1,659.6 | `00dfa9cbb5b8` |
| Documentary, original | 9 × 30 | 270 | 1,441.6 | `815081541554` |
| Documentary, longer | 30 × 30 | 900 | 4,667.7 | `1fbb3724f188` |

The new fit used 630 extra updates (3.33× total) and took 53.8 minutes longer than the
nine-epoch fit. Only the longer fit ran anew. The [pre-registration](https://github.com/lucaskrantz/octopath/commit/6fecb2355a2d5263b8a41957fd7d3f97992e3a49bfb2fc1af0a6a1ead080a9ae)
fixed the final checkpoint and scoring rule before training. The [report](../tools/annotate/video-v1/verification/exposure.json)
records full checkpoint, model, training model, EMA and score hashes. Checkpoint EMA counts
verify all three budgets.

The Linux archives reproduced the T-044 report. The longer fit used seed 42, four CPU
threads, the same RF-DETR Nano initialization, 37 original and 83 documentary images,
and the same 23 validation images. Apart from paths and schedule length, resolved trainer
settings matched. All three score ledgers cover 257 decoded frames, 252 reviewed rows,
208 boxes and 44 explicit negatives from four field-v1 development recordings.
The split manifests exclude all five reserved groups from the run. The existing
[duplicate audit](../tools/annotate/video-v1/verification/duplicate-audit.json) covers both
benchmarks with a minimum distance of 12 bits. No reserved media was reopened. Documentary
source IDs and frame similarity checks cannot exclude all shared production provenance.

## Reproduction

Use the original Linux artifact paths and a fresh output directory. The report command
can be repeated on the same fit. Two builds produced identical bytes. Fresh fit files may
embed different paths, so compare tensor digests separately.

```bash
export PYTHONPATH=$PWD/src
v=tools/annotate/video-v1
root=../T-042/artifacts
archive=../T-044/artifacts
out=artifacts/experiment
py=$root/rfdetr-env/bin/python
"$py" "$v/exposure.py" "$root" "$archive" "$out"
"$py" "$v/exposure_report.py" "$root" "$archive" "$out"
cmp "$out/exposure.json" "$v/verification/exposure.json"
```
