# First YOLOX-Nano detector run

Run `detector-75ca85f91f04228f` fine-tuned the upstream YOLOX-Nano checkpoint on an Apple M3 CPU using the committed detector config, seed 42, 416 × 416 inputs and batches of four. Training stopped after 40 epochs. LibreYOLO selected epoch 20 by validation COCO AP50–95, which was 0.0056. The training command exited successfully and wrote `best.pt`, `last.pt` and `selection.json` in `artifacts/detector`. The [run evidence](detector-pilot.json) records the configuration, dependency versions, data fingerprints and checkpoint SHA-256 hashes.

## Cohort

The [frozen split](../tools/annotate/reviewed/verification/split.json) fingerprint is `9ba6477fee95e1d1698c50a6db923f89423d1ad2c302b840cffa14325043efb6`. The prepared split matched that checked-in record byte for byte. One reviewer, `agent:codex@b3254d6adef6`, signed every label in the cohort.

| Role | Asset | Recording group | Positive frames | Negative frames |
| --- | --- | --- | ---: | ---: |
| Training | `furvus-eyebrow-01` | `furvus-tci-ethogram-pilot` | 37 | 0 |
| Validation and checkpoint selection | `octopus-vulgaris-5919` | `commons-octopus-vulgaris-5919` | 14 | 1 |
| Held-out pilot test | `kinematic-decomposition-and-cla-ents-movie4` | `commons-arm-kinematics` | 6 | 0 |

## Held-out results

The Octopath inference adapter reloaded `best.pt` and ran on the prepared validation and pilot test images independently. The test recording was first scored after checkpoint selection. Precision and recall use score-ranked one-to-one matching at IoU 0.50 and the configured display confidence of 0.50. AP ranks detections from the detector confidence floor of 0.10 with NMS IoU 0.45. The [machine-readable scores](detector-pilot.json) also record the operating point at confidence 0.10.

| Partition | AP50 | AP50–95 | Precision | Recall | True positives | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.0602 | 0.0064 | 14.8% | 28.6% | 4 | 23 | 10 |
| Pilot test | 0.0000 | 0.0000 | 0.0% | 0.0% | 0 | 6 | 6 |

The run verifies that the training, checkpoint and inference paths work on the reviewed footage. The scores quantify agreement with one agent reviewer on two small, separate recordings. Validation also informed checkpoint selection. On the pilot test recording, none of the six reference boxes matched at IoU 0.50. The pilot has no human-reviewed ground truth, so these results cannot establish accuracy against human annotations or performance across underwater footage. The [field-v1 benchmark](../tools/annotate/field-v1/README.md) was outside this run.

## Reproduce the training run

Prepare the [reviewed pilot cohort](annotation.md#first-reviewed-cohort) with seed 42, then run the training command with the locked ML environment.

```bash
uv run --no-sync octopus train detector --config configs/detector.yaml \
  --dataset data/reviewed-pilot --output artifacts/detector
```

To reproduce the table, run [`YoloDetector.detect_image`](../src/octopus/detection/yolo.py) with the committed detector config on each validation and test image listed in the prepared export's `detection.json`. Score the two partitions separately with [`detection_metrics`](../src/octopus/evaluation/detection.py) at the confidence thresholds above.
