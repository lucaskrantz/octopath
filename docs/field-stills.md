# Underwater stills ablation on field-v1

Keep the 34-still supplement out of the next default detector training set. At confidence 0.50 it gained 13 matches, while precision fell by 10.1 percentage points and false positives on empty frames increased from one to nine. Both runs missed every small and camouflaged box at that operating point. That follow-up, reviewed clips at hard conditions under a matched optimizer budget, has now been measured and did not help either threshold. [Hard-clip ablation](field-hard-clips.md) · [T-017](../tickets/T-017-test-hard-video-detector-coverage.md)

## Development results

| Metric | Video only | Video plus 34 stills |
| --- | ---: | ---: |
| AP50 | 71.08% | 66.43% |
| AP50–95 | 50.93% | 50.46% |
| Precision at 0.50 | 93.22% | 83.11% |
| Recall at 0.50 | 52.88% (110/208) | 59.13% (123/208) |
| False positives on 44 empty frames at 0.50 | 1 | 9 |
| Small boxes matched at 0.50 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.50 | 0/22 | 0/22 |
| Precision at 0.10 | 41.53% | 20.50% |
| Recall at 0.10 | 73.08% (152/208) | 75.48% (157/208) |
| False positives on 44 empty frames at 0.10 | 37 | 103 |
| Small boxes matched at 0.10 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.10 | 1/22 | 4/22 |

At confidence 0.50, the net gains came from reef-exit (+10 matches) and observatory-kelp (+3). At 0.10 the supplemented run picked up three more camouflaged matches and produced 66 more false positives on empty frames. The small stratum contains only three boxes, so its counts give limited evidence about small-object performance. [Per-clip metrics](../tools/annotate/field-v1/verification/stills-ablation-report.json)

## Cohort

The video-only RF-DETR run used the same 37 prepared frames from Furvus eyebrow as T-012. The second run used those frames plus one boxed training image from each of 34 iNaturalist recording groups. These were all of T-007's underwater boxed candidates with verified training permission. There was no sample expansion. T-007 directly reviewed 48 photographs, boxed 39, recorded two negatives and abstained on seven. The 34 admitted boxes cover a median of 50.6% of the image area, ranging from 9.6% to 100%. The sample favors large, photographer-centred examples. [T-007 review](../tools/annotate/evidence/inat-stills-report.json) · [Versioned cohort and credits](../tools/annotate/field-v1/verification/stills-ablation-cohort.json)

The split, source and prepared-file checks preserved the 23 video images used for checkpoint selection and all reserved test assets and labels. The stills went exclusively into the supplemented training directory. The duplicate audit compared still media and recording-group IDs, decoded pixel hashes and 64-bit DCT perceptual hashes against 1,154 video frames across the three splits. The nearest still-to-video distance was 16 bits, above the existing five-bit duplicate review threshold. The test video pass checked media integrity and duplicate isolation. Scoring used all 252 reviewed frames from the four development recordings, including 44 explicit negatives. [Frozen field-v1 cohort](../tools/annotate/field-v1/README.md)

The manifest retains each photographer's credit, observation, license and recorded permitted uses. The 34 stills comprise four CC BY, 27 CC BY-NC and three CC BY-NC-SA photos. The two training runs and their checkpoints are local experiments. [Dataset usage policy](dataset.md#inaturalist-stills-in-detector-training)

## Training and scoring

Both runs start from the same SHA-256-pinned RF-DETR Nano COCO weights, at 384 pixels with the DINOv2 encoder frozen, AdamW at 0.0001 and batch size four. The runner seeds Python, NumPy and PyTorch with 42 before constructing each model because the single-process LibreYOLO trainer does not seed the process itself. The common schedule allows 30 epochs and stops after ten epochs without an improvement. The best checkpoint is selected by AP50–95 on the same 23 prepared development video images. Both runs completed 30 epochs and selected epochs 30 and 28 for video-only and supplemented training, respectively. The training sets produced nine and 17 minibatches per epoch, or 270 and 510 minibatches over 30 epochs. The comparison measures one fit per arm at the same epoch budget, so it combines the effect of added stills with extra optimization steps. [RF-DETR recipe and checkpoint provenance](field-detectors.md)

Replaying the archived T-012 checkpoint reproduced its observations and scores exactly. The fresh seeded video-only run scored 71.08% AP50 and 50.93% AP50–95, compared with 71.16% and 52.32% for the archived checkpoint. The two fresh seeded fits supply the paired comparison. Dense video scoring uses the T-012 evaluator at confidence 0.50 and 0.10 with IoU 0.50, including small boxes that cover at most 1% of image area and challenge annotations for camouflage. The machine-readable report records changes per clip and overall, with checkpoint and cohort fingerprints. [Paired scoring evidence](../tools/annotate/field-v1/verification/stills-ablation-report.json)

## Reproduce

Install the frozen field-v1 dataset and use the acquired corpus with its per-photograph attribution manifest. Use the original RF-DETR Nano initializer from the T-012 recipe. The archived T-012 checkpoint command verifies the historical scores when that local artifact is available. The cohort can be rebuilt in a fresh output directory and compared byte for byte with the versioned manifest. [Field-v1 installation](../tools/annotate/field-v1/README.md#reproduce) · [RF-DETR setup](field-detectors.md#reproduce)

```bash
uv sync --locked --extra ml --extra evaluation
uv pip install --python .venv/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/ablate_stills.py
cohort=data/field-v1
out=artifacts/stills-ablation
weights=artifacts/pretrained/rf-detr-nano.pth

.venv/bin/python "$runner" --dataset "$cohort" --output "$out" prepare --corpus data
cmp "$out/cohort.json" tools/annotate/field-v1/verification/stills-ablation-cohort.json
.venv/bin/python "$runner" --dataset "$cohort" --output "$out" run \
  --arm video-only --checkpoint "$weights"
.venv/bin/python "$runner" --dataset "$cohort" --output "$out" run \
  --arm video-plus-stills --checkpoint "$weights"
.venv/bin/python "$runner" --dataset "$cohort" --output "$out" replay-reference \
  --checkpoint artifacts/rfdetr-field/training/weights/best.pt
.venv/bin/python "$runner" --dataset "$cohort" --output "$out" report
make check
```
