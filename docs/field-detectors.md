# Field-v1 detector comparison

Carry **RF-DETR Nano at confidence 0.50** into the offline field evaluation. On the frozen development footage it matched 113 of 208 reference boxes with 94.96% precision, up from 52 boxes and 14.48% precision for the field-trained YOLOX-Nano. RF-DETR also reduced false positives on the 44 explicit negative frames from 55 detections to one. The next verification is a tracking replay with RF-DETR on development footage to establish how many matched identities have enough history for a forecast. [Machine-readable comparison](../tools/annotate/field-v1/verification/detector-comparison.json)

## Detection quality

Each row was scored at the input size its checkpoint was trained and deployed at: 416 × 416 for
both YOLOX-Nano checkpoints, 384 × 384 for RF-DETR Nano, the configuration `DetectorConfig`
resolves for each family. The `octopus process` CLI honours the same resolution, so its run on a
field checkpoint and these tables measure one operating point.

| Checkpoint | Input size | AP50 | AP50–95 | Precision at 0.50 | Recall at 0.50 | False positives on negatives at 0.50 | Precision at 0.10 | Recall at 0.10 | False positives on negatives at 0.10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical YOLOX-Nano, T-008 | 416 × 416 | 2.72% | 0.28% | 11.97% | 14.90% | 22 | 1.51% | 17.31% | 416 |
| YOLOX-Nano, field selection | 416 × 416 | 20.66% | 6.15% | 14.48% | 25.00% | 55 | 9.42% | 27.88% | 75 |
| RF-DETR Nano, field selection | 384 × 384 | 71.16% | 52.32% | 94.96% | 54.33% | 1 | 39.02% | 72.60% | 54 |

At confidence 0.50, RF-DETR's 113 matches came from reef-exit (107 of 128) and mimic-reappearance (6 of 27). At 0.10 it also found 11 of 15 observatory instances and 2 of 38 Red Sea instances, with a large increase in false positives. All three checkpoints matched **0 of 3** small boxes and **0 of 22** camouflage boxes at both operating points.

## CPU cost

Each checkpoint ran in a separate process on the same Apple M3 with 24 GiB of unified memory, using PyAV decoding, float32 inference, batch size one, and four PyTorch threads. Timings cover 245 frames after a 12-frame warmup. Decode-plus-inference includes model preprocessing and postprocessing. Peak RSS covers the whole scoring process. The models ran at the input sizes `DetectorConfig` resolves for their families, which is also what `octopus process` uses for a checkpoint of that family. CUDA and accelerated exports remain unmeasured.

| Checkpoint | Model input | Inference p50 / p95 | Decode + inference p50 / p95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Historical YOLOX-Nano, T-008 | 416 × 416 | 33.5 / 34.2 ms | 47.3 / 48.9 ms | 514 MiB |
| YOLOX-Nano, field selection | 416 × 416 | 34.5 / 41.5 ms | 48.8 / 60.4 ms | 516 MiB |
| RF-DETR Nano, field selection | 384 × 384 | 67.1 / 70.2 ms | 81.8 / 85.6 ms | 957 MiB |

## Training runs

| Field candidate | Schedule | Checkpoint selection |
| --- | --- | --- |
| YOLOX-Nano | Batch 4, seed 42, SGD at 0.01, up to 100 epochs with patience 20 | Epoch 20 of 40 completed |
| RF-DETR Nano | Batch 4, seed 42, AdamW at 0.0001, frozen DINOv2 encoder, fixed 384 px, up to 30 epochs with patience 10 | Epoch 23 of 30 completed |

The experiment compares the two fitted recipes on one frozen cohort. The recipes use different optimizers, model sizes and schedules. The checkpoint hashes, resolved trainer settings, per-clip scores and exact data fingerprints are in the [run evidence](../tools/annotate/field-v1/verification/detector-comparison.json).

## Frozen cohort and scoring

Both field runs had the same 37 prepared training images from `furvus-eyebrow-01`, recording group `furvus-tci-ethogram-pilot`. They selected checkpoints by COCO AP50–95 on the same 23 prepared development images from the four development recordings. The historical T-008 checkpoint used a different development split for selection and is shown for context. The dense comparison scored 252 reviewed native frames, including 44 explicit negative frames, out of 257 decoded development frames. The final-test recordings remained reserved. [Frozen field-v1 benchmark](../tools/annotate/field-v1/README.md) · [T-008 training report](detector-pilot.md)

The dense comparison uses score-ranked 101-point AP with up to 100 detections per image, at a confidence floor of 0.01. Precision, recall and false-positive counts use one-to-one matching at IoU 0.50. The 0.50 operating point matches the pilot's high-confidence threshold. The 0.10 point shows the effect of using its low-confidence threshold for all detections. Small boxes cover at most 1% of the native image area. Camouflage recall uses the adjudicated frame ranges.

## License and checkpoint provenance

- YOLOX-Nano used Megvii's original COCO checkpoint from the Apache-2.0 YOLOX project. It is the same SHA-256-pinned initializer used by T-008. [Upstream license](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) · [Checkpoint release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)
- RF-DETR Nano used the Roboflow COCO detection checkpoint published under Apache-2.0. The download matched Roboflow's published MD5 `fb6504cce7fbdc783f7a46991f07639f` and the experiment checks its SHA-256 before training. The backbone uses Apache-2.0 DINOv2 and Transformers code. [RF-DETR checkpoint terms](https://rfdetr.roboflow.com/latest/learn/pretrained/) · [Roboflow checkpoint registry](https://raw.githubusercontent.com/roboflow/rf-detr/develop/src/rfdetr/assets/model_weights.py) · [DINOv2 license](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) · [Transformers license](https://github.com/huggingface/transformers/blob/v5.4.0/LICENSE)
- Both models ran through the pinned LibreYOLO 1.6.0 and PyTorch 2.8.0 runtime. LibreYOLO's library code is MIT. Its bundled notices cover the separately licensed implementations, and PyTorch's license file includes its BSD license and third-party notices. [LibreYOLO licensing](https://www.libreyolo.com/docs/v1.6.0/licensing) · [PyTorch license](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE)
- The only training footage is O'Brien, Lekas and Leite's CC BY 4.0 creator-produced clip. The fine-tuned files are local artifacts derived from the two Apache-2.0 initializers. Retain the upstream notices and the training footage attribution when preparing any distribution. The field-v1 manifest records the separate development and final-test footage terms. [Furvus source and license](https://zenodo.org/records/15863053) · [Field-v1 provenance](../tools/annotate/field-v1/verification/benchmark.json)

## Reproduce

Install the frozen dataset under `data/field-v1` using the [field-v1 runbook](../tools/annotate/field-v1/README.md#reproduce). The experiment installs the locked project first and adds Transformers 5.4.0 to an isolated environment for the RF-DETR backbone.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'
mkdir -p artifacts/pretrained
curl -fL https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth \
  -o artifacts/pretrained/rf-detr-nano.pth

UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv run --no-sync octopus train detector \
  --config configs/detector.yaml --dataset data/field-v1 --output artifacts/yolox-field
artifacts/rfdetr-env/bin/python tools/annotate/field-v1/compare_detectors.py train-rf \
  --dataset data/field-v1 --checkpoint artifacts/pretrained/rf-detr-nano.pth \
  --output artifacts/rfdetr-field

artifacts/rfdetr-env/bin/python tools/annotate/field-v1/compare_detectors.py score \
  --dataset data/field-v1 --family yolox-nano --checkpoint artifacts/yolox-field/best.pt \
  --output artifacts/field-detectors/yolox
artifacts/rfdetr-env/bin/python tools/annotate/field-v1/compare_detectors.py score \
  --dataset data/field-v1 --family rf-detr-nano \
  --checkpoint artifacts/rfdetr-field/training/weights/best.pt \
  --output artifacts/field-detectors/rfdetr
```

To reproduce the historical baseline row, run the YOLOX scoring command with the [T-008 best checkpoint](detector-pilot.md) and a separate output directory. Time each model in a new process after both training runs finish.
