# Documentary training reduced field development AP50 by 20.62 points

Keep the 37-image RF-DETR Nano recipe. After 270 optimizer updates the documentary
supplement scored **51.24% AP50** against **71.86%** for the control. AP50 fell on
every recording. At the registered confidence of 0.30 and IoU of 0.50, the supplement
found only 27 of 208 boxes, all on reef exit. Its higher precision came with a
50 percentage point drop in recall.

## Development results

Each pair shows control → supplement. Empty FP counts detections on the 44 reviewed
empty frames. A dash means no predictions and therefore undefined precision.
AP50 integrates the confidence ranking. The other columns use confidence 0.30.

| Recording | AP50 (%) | Precision (%) | Recall (%) | Matches | Empty FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 71.86 → 51.24 | 83.97 → 90.00 | 62.98 → 12.98 | 131 → 27 | 7 → 0 |
| Reef exit | 96.59 → 76.24 | 98.33 → 90.00 | 92.19 → 21.09 | 118 → 27 | 0 → 0 |
| Observatory kelp | 23.31 → 8.88 | 31.25 → — | 33.33 → 0 | 5 → 0 | 4 → 0 |
| Red Sea camouflage | 5.67 → 4.46 | 0 → — | 0 → 0 | 0 → 0 | 0 → 0 |
| Mimic reappearance | 46.80 → 28.55 | 72.73 → — | 29.63 → 0 | 8 → 0 | 3 → 0 |

At 0.50, the supplement emitted no detections while the control matched 119 boxes.
At 0.10, the supplement recovered 147 matches against 154, but produced 1,859 false
positives against 251, including 225 on empty frames against 55. The
[paired report](../tools/annotate/video-v1/verification/report.json) records each
threshold by clip, the export ledger, weight digests and observation hashes.

## What the comparison establishes

The [plan](../tools/annotate/video-v1/verification/plan.md) was
[committed before training](https://github.com/lucaskrantz/octopath/commit/7f155ceaf8449829f0622425242436642304a1b98ed8239a0078858c9048068c).
The known [T-042 control](bruv-cohort-match.md) passed the registered gate on the
same Linux host. The archived training inventory, checkpoint, tensor hashes, scores and
observations were verified. Only the supplement required a new fit.

The [pool](video-cohort-v1.md) rebuilt at fingerprint `1d6207ca…63d`. All 300 decoded
exports matched the T-041 duplicate audit, whose nearest benchmark pair differed by
12 bits. Proportional sampling across 24 scenes selected 38 Social Life, 37 Inside
the Brain, four MBARI and four NOAA frames. The selection matches T-042's supplement
size. Both runs used seed 42, batch four, the same initial weights and 23 validation
images. Both final checkpoints recorded 270 EMA updates, from 30 epochs of nine
batches and nine epochs of 30 batches respectively.

The score ledgers agree on 257 decoded frames, 252 reviewed rows and four development
assets. No reserved media entered training, validation or scoring. The audit used
existing hashes for reserved footage. This run measures one seed and 83 of 300
documentary images. Fewer passes over the original 37 images could explain part of
the loss. [T-045](../tickets/T-045-documentary-exposure.md) tests that possibility.
This result gives no reason to spend field-v2.

## Reproduction on the Linux host

Use the T-041 build environment and the same LibreYOLO 1.6.0 environment as T-042.
The archive must contain the local field-v1 rebuild, publisher checkpoint and
original T-042 control files. Start with fresh pool and experiment paths.

```bash
export PYTHONPATH=$PWD/src
v=tools/annotate/video-v1
archive=../T-042/artifacts
python_rf=$archive/rfdetr-env/bin/python
../T-041/artifacts/venv/bin/python "$v/build.py" --media ../T-041/artifacts/scratch/media --output artifacts/pool
"$python_rf" "$v/compare.py" "$archive" artifacts/pool artifacts/experiment
"$python_rf" "$v/report.py" "$archive" artifacts/pool artifacts/experiment
```

Re-running the last command on the same artifacts should reproduce the report byte
for byte. A fresh fit may change checkpoint file hashes because paths are embedded.
Compare the three tensor digests and reviewed-row fingerprints across fits.
