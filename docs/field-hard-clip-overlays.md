# Overlay-free hard-clip ablation on field-v1

T-017 measured 38 reviewed hard-clip frames that kept 4.81% recall at confidence 0.50 and no
matched forecast-ready history, but two of those clips carried the publisher's "Ocean
Exploration" broadcast logo in every frame. Painting that logo and the broadcast captions out
of the same cohort, and repeating the matched-optimizer-update fit, changes the size of the
loss without changing its sign: confidence-0.50 recall recovers from 4.81% to 34.13% against
52.88% for the control, precision at 0.50 rises to 97.26%, and tracking recovers almost all of
its continuity, while the confidence-0.10 camouflage matches grow by four and confidence-0.10
recall no longer gains. [T-017 baseline](field-hard-clips.md) · [Paired metrics](../tools/annotate/field-v1/verification/hard-clips-overlay-report.json)

## What changed and what did not

The cohort is the T-017 cohort with the broadcast overlay painted out, so the comparison is
direct. One of the 38 frames is lost to the mask, which changes nothing in the schedule:

| | T-017 | T-018 |
| --- | --- | --- |
| Reviewed frames admitted | 38 | 37 |
| Prepared treatment images | 75 | 74 |
| Minibatches per epoch, treatment | 18 | 18 |
| Epochs, treatment | 15 | 15 |
| Optimizer updates, both arms | 270 | 270 |

The control arm is the T-014 video-only recipe unchanged: 37 prepared Furvus eyebrow frames,
30 epochs of nine minibatches. Both arms start from the same SHA-256-pinned RF-DETR Nano COCO
weights at 384 pixels with the DINOv2 encoder frozen, AdamW at 0.0001, batch four, and Python,
NumPy and PyTorch seeded with 42. The resolved trainer options differ only in `epochs` and
`patience`, 30 against 15, so neither arm can stop early. The control fit reproduces the T-017
control exactly: identical validator AP50 and AP50–95, identical dense development scores and
identical per-clip scores. Its checkpoint file hash differs, because the saved payload embeds
the run's absolute dataset and project paths. [Resolved options](../tools/annotate/field-v1/verification/hard-clips-overlay-report.json)

## Development results

| Metric | Video only | Video + 37 overlay-free hard frames | T-017: video + 38 frames with overlay |
| --- | ---: | ---: | ---: |
| AP50 | 71.08% | 68.04% | 67.08% |
| AP50–95 | 50.93% | 51.37% | 47.12% |
| Precision at 0.50 | 93.22% | 97.26% | 90.91% |
| Recall at 0.50 | 52.88% (110/208) | 34.13% (71/208) | 4.81% (10/208) |
| False positives on 44 empty frames at 0.50 | 1 | 0 | 0 |
| Small boxes matched at 0.50 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.50 | 0/22 | 0/22 | 0/22 |
| Precision at 0.10 | 41.53% | 35.21% | 31.31% |
| Recall at 0.10 | 73.08% (152/208) | 72.12% (150/208) | 74.52% (155/208) |
| False positives on 44 empty frames at 0.10 | 37 | 46 | 58 |
| Small boxes matched at 0.10 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.10 | 1/22 | 5/22 | 4/22 |

Two conclusions survive and two do not.

The confidence-0.50 recall loss survives. It shrinks from 48.08 to 18.75 percentage points,
but 39 development boxes that the control matched are still missed, and the loss is not
explained by overlay features alone. Precision at 0.50 rises by 4.04 points while recall falls,
so the supplemented fit is not simply worse: it moves its detections out of the confidence
band that the 0.50 operating point reads, and it keeps the AP50–95 ranking quality, which is
the one metric this repeat improves. The confidence-0.10 camouflage match gain also survives:
four more camouflaged boxes are matched than by the control, all of them in
red-sea-camouflage, the only development recording that holds camouflaged reference boxes.
What does not survive is the confidence-0.10 total recall gain, which falls from +3
boxes in T-017 to −2 boxes here, and the collapse in tracking continuity.

At confidence 0.50 nearly all of the remaining loss is reef-exit, down 32 matches. The other
three development recordings move by −1, 0 and −6. At 0.10 the camouflage gains are
red-sea-camouflage +4 and the losses are reef-exit −2, observatory-kelp −2 and
mimic-reappearance −2. Per-clip AP50 falls on reef-exit (95.42% to 92.38%), observatory-kelp
(26.59% to 12.10%) and red-sea-camouflage (6.97% to 6.48%) and rises on mimic-reappearance
(46.87% to 55.17%). The small stratum still contains only three boxes, so it gives no usable
small-object evidence either way. [Per-clip deltas](../tools/annotate/field-v1/verification/hard-clips-overlay-report.json)

Checkpoint selection explains the shape of the result. Both supplemented fits peak on the 23
prepared development video images after five or six epochs and are selected there — epoch 5 of
15 here, epoch 6 of 15 in T-017 — while the control peaks at epoch 30. Removing the overlays
did not move the selection epoch, so the early collapse is a property of adding these clips to
this schedule, not of the broadcast graphic.

## Tracking continuity

ByteTrack replays the four development recordings under the audited per-clip camera policy
from T-013, using the tracking audit's own instrument, so all three arms are measured the same
way.

| Recording | Matched instances | Matched forecast-ready histories | Suppression reasons |
| --- | ---: | ---: | --- |
| Reef exit | 122 → 117 (T-017: 22) | 71 → 66 (T-017: 0) | Video only: 3 camera-unreliable, 50 insufficient-history, 3 unconfirmed, 20 lost |
| Observatory kelp | 0 → 0 (T-017: 0) | 0 → 0 (T-017: 0) | Video only: 5 unconfirmed |
| Red Sea camouflage | 0 → 0 (T-017: 0) | 0 → 0 (T-017: 0) | Video only: 1 camera-unreliable |
| Mimic reappearance | 6 → 0 (T-017: 0) | 0 → 0 (T-017: 0) | Video only: 8 camera-unreliable, 12 lost |
| All four | 128 → 117 (T-017: 22) | 71 → 66 (T-017: 0) | Video only: 12 camera-unreliable, 50 insufficient-history, 8 unconfirmed, 32 lost. Overlay-free: 3 camera-unreliable, 50 insufficient-history, 2 unconfirmed, 20 lost |

The catastrophic tracking collapse does not survive overlay removal. With the broadcast graphic
gone the tracker keeps 117 of the control's 128 matched instances and 66 of its 71 matched
forecast-ready histories, where T-017 kept 22 and none. What remains is a reef-exit shortfall of
five instances and five forecast-ready histories, and the mimic-reappearance instances that
T-017 also lost. The overlay-free arm reports three camera-unreliable suppressions against the
control's twelve because the two recordings that supplied most of them, red-sea-camouflage and
mimic-reappearance, form no tracks at all at the tracker's 0.50 confidence in either
supplemented arm; those misses appear as absent track records rather than as suppression.

## Cohort and overlay rule

The three clips are `caribbean-dwarf-octopus-260622` (small animal camouflaged on rubble),
`graneledone-boreopacifica-flees` (pale animal on matching sediment, swimming) and
`flapjack-octopus-seafloor` (small animal resting on a sponge). The review's 38 admitted frames,
its judgments and its boxes are reused unchanged; the overlay audit only describes what is
painted away.

Two clips carry the publisher's logo in every frame and two carry intermittent broadcast
captions. Each overlay rectangle is measured from the decoded frame at native resolution and
painted with the background that surrounds it: the rectangle is replaced by a vertical mirror of
the equal-sized band directly beyond its fill edge, taken from the same frame, logo first and
then captions top to bottom. Nothing is cropped, so the field of view, the frame geometry and
the label coordinate system are unchanged, and no label box is moved.

| Clip | Frames | Overlay | Rectangle (xyxy) | Painted area |
| --- | ---: | --- | --- | --- |
| Caribbean dwarf octopus | 17 | none | — | 0% |
| Graneledone boreopacifica | 8 | logo | 26, 18, 400, 126 | 1.95% |
| Graneledone boreopacifica | 1 of 8 | expedition block, frame 55 | 30, 876, 1324, 1052 | 12.9%, including the logo |
| Flapjack octopus | 12 | logo | 18, 10, 274, 89 | 2.19% |

One admitted frame is excluded rather than repaired. `flapjack-octopus-seafloor` frame 2561
carries a semi-transparent `oceanexplorer.noaa.gov` caption drawn across the top rows of the
labelled animal, whose tall glyphs reach row 519 while the review box ends at row 525. Painting
the caption there would erase labelled pixels and leaving it would keep the one broadcast
feature this study exists to remove, so the frame is out; its measured geometry and the reason
are recorded with the rule. The remaining 37 frames are 17 Caribbean, 8 Graneledone and 12
Flapjack, and their boxes cover a median of 2.09% of image area (0.49% to 55.6%) with six below
the 1% small threshold.

The duplicate audit compares every painted frame's decoded pixel hash and 64-bit DCT perceptual
hash against all 1,154 decoded field-v1 video frames across train, development and test. The
nearest cross-clip distance is 16 bits, above the existing five-bit review threshold, and no
recording group or media hash overlaps. All 37 frames come from sources with `training` in
`permitted_uses` and verified licences, none belongs to a field-v1 recording group, and the
augmented export contains only the frozen train and development splits, so the field-v1 test
groups stay reserved from training and from operating-point selection. [Versioned
cohort](../tools/annotate/field-v1/verification/hard-clips-overlay-cohort.json) · [Overlay
review record](../tools/annotate/evidence/hard-clips-overlay-report.json)

## Reproduce

Build the RF-DETR environment as its own directory, because `transformers==5.4.0` is not in the
lockfile and `uv sync` prunes it from the project `.venv`.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/ablate_hard_clip_overlays.py
cohort=artifacts/field-v1
out=artifacts/hard-clip-overlays
weights=artifacts/pretrained/rf-detr-nano.pth

artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" prepare --corpus data
cmp "$out/cohort.json" tools/annotate/field-v1/verification/hard-clips-overlay-cohort.json
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" run \
  --arm video-only --checkpoint "$weights"
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" run \
  --arm video-plus-hard-clips --checkpoint "$weights"
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" replay \
  --arm video-only
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" replay \
  --arm video-plus-hard-clips
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" report
make check
```

`prepare` decodes each source frame from the read-only corpus, checks its SHA-256 against the
frozen T-017 review, applies the recorded rectangles in the recorded order and checks the
resulting SHA-256 against the overlay review before exporting anything, then runs the duplicate
audit. The cohort is reproducible byte for byte: rebuilding it into a second output directory
and comparing with `cmp` against the committed JSON matches. `report` re-verifies the frozen
benchmark and split manifests, both training exports, the checkpoint hashes and the matched
optimizer-update budget, and fails if the control arm stops reproducing the T-017 control.

## Follow-ups

- **Keep** the reviewed hard clips out of the default detector training set for now, and treat
  an overlay audit as a precondition for any hard-footage supplement: the overlay-free repeat
  still costs 18.75 points of confidence-0.50 recall and five matched forecast-ready histories.
- **T-019** bound seed variance and the early checkpoint selection this repeat reproduces
  (epoch 5 of 15 here, epoch 6 of 15 in T-017, against epoch 30 for the control).
- **T-020** harvest explicit negative intervals so the 46 false positives on empty frames at
  confidence 0.10 are measured against a supplement that contains negatives.

Do not read this report as "the hard clips help once the logo is gone". It measures one cohort,
one seed and one schedule. The supported conclusion is narrower: the broadcast overlay
accounted for most of the confidence-0.50 recall loss and all of the tracking collapse that
T-017 reported, and what is left is a confidence-calibration and checkpoint-selection effect
rather than a coverage one.
