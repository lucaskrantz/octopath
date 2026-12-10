# Hard-clip ablation on field-v1

Keep the reviewed hard clips out of the next default detector training set. At confidence
0.50 the supplemented detector matched 10 of 208 development boxes, down from 110, and no
matched track kept a forecast-ready history. At confidence 0.10 it found three more
camouflaged boxes and 21 more false positives on empty frames. The equal-epoch rerun selected
the same checkpoint and reproduced every score, so the loss is not an artefact of the shorter
schedule. [Follow-ups](#follow-ups) · [Paired metrics](../tools/annotate/field-v1/verification/hard-clips-ablation-report.json)

Overlay-corrected repeat: painting the broadcast logo and captions out of the same cohort keeps
the confidence-0.50 recall loss but restores most tracking continuity. [Overlay-free ablation](field-hard-clip-overlays.md)

## Development results

The control arm is the T-014 video-only recipe: the 37 prepared Furvus eyebrow frames, 30
epochs of nine minibatches. The treatment arm adds 38 reviewed frames from three
training-permitted recording groups and runs 15 epochs of 18 minibatches. Both spend exactly
270 optimizer updates.

| Metric | Video only | Video plus 38 hard frames | Equal-epoch rerun (not matched) |
| --- | ---: | ---: | ---: |
| AP50 | 71.08% | 67.08% | 67.08% |
| AP50–95 | 50.93% | 47.12% | 47.12% |
| Precision at 0.50 | 93.22% | 90.91% | 90.91% |
| Recall at 0.50 | 52.88% (110/208) | 4.81% (10/208) | 4.81% (10/208) |
| False positives on 44 empty frames at 0.50 | 1 | 0 | 0 |
| Small boxes matched at 0.50 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.50 | 0/22 | 0/22 | 0/22 |
| Precision at 0.10 | 41.53% | 31.31% | 31.31% |
| Recall at 0.10 | 73.08% (152/208) | 74.52% (155/208) | 74.52% (155/208) |
| False positives on 44 empty frames at 0.10 | 37 | 58 | 58 |
| Small boxes matched at 0.10 | 0/3 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.10 | 1/22 | 4/22 | 4/22 |

At confidence 0.50 almost all of the loss sits in reef-exit, which fell by 93 matches. The
other three development recordings moved by −1, 0 and −6. At 0.10 the gains came from
red-sea-camouflage (+2) and mimic-reappearance (+5), and reef-exit lost two. The small stratum
still contains only three boxes, so it gives no usable small-object evidence either way.

Checkpoint selection explains the shape of the result. Both supplemented fits peaked on the 23
prepared development video images at epoch 6 and were selected there; the control peaked at
epoch 30. Running the supplemented arm to 30 epochs added 24 epochs without beating epoch 6,
so the secondary arm reproduced the matched-update arm's scores exactly. [Per-clip
deltas](../tools/annotate/field-v1/verification/hard-clips-ablation-report.json)

## Tracking continuity

ByteTrack replays the four development recordings under the audited per-clip camera policy
from T-013, using the tracking audit's own instrument, so both arms are measured the same way.

| Recording | Matched instances | Matched forecast-ready histories | Suppression reasons |
| --- | ---: | ---: | --- |
| Reef exit | 122 → 22 | 71 → 0 | Video only: 3 camera-unreliable, 50 insufficient-history, 3 unconfirmed, 20 lost |
| Observatory kelp | 0 → 0 | 0 → 0 | Video only: 5 unconfirmed |
| Red Sea camouflage | 0 → 0 | 0 → 0 | Video only: 1 camera-unreliable |
| Mimic reappearance | 6 → 0 | 0 → 0 | Video only: 8 camera-unreliable, 12 lost |
| All four | 128 → 22 | 71 → 0 | Video only: 12 camera-unreliable, 50 insufficient-history, 8 unconfirmed, 32 lost. Supplemented: 6 unconfirmed, 22 insufficient-history, 20 lost |

The supplemented arm's 22 matched instances point to a tracker working with far fewer
detections above the 0.50 tracker confidence, not to a tracking-policy change. Every
suppression count it reports is downstream of that shortage, and it produced no
camera-unreliable suppression at all because so few tracks survived to be associated.

## Cohort

The three clips are `caribbean-dwarf-octopus-260622` (small animal camouflaged on rubble),
`graneledone-boreopacifica-flees` (pale animal on matching sediment, swimming) and
`flapjack-octopus-seafloor` (small animal resting on a sponge). Each has `training` in its
source's permitted uses and a recording group disjoint from all seven field-v1 groups, which
excluded `commons-kora27-red-sea` because it *is* the red-sea-camouflage development group.

The review sampled 24 presentation indices per clip, spanning the first to the last decoded
frame, and recorded 72 judgments: 58 boxed and 14 abstentions. Two clips carry the publisher's
"Ocean Exploration" broadcast logo in every frame and one carries intermittent title captions;
14 further frames were excluded because the identity or visible extent was uncertain, or
because a title card or a black tail frame covered the subject. Thirty-eight admitted frames
were the largest count that keeps 270 matched optimizer updates: 17 Caribbean, 8 Graneledone
and 13 Flapjack frames. Their boxes cover a median of 2.08% of image area (0.49% to 55.6%),
with six below the 1% small threshold. No sampled frame is an explicit negative: each animal
stays in view for every usable frame, so empty-interval behaviour is measured on the 44
development negatives, not trained on. [Review record](../tools/annotate/evidence/hard-clips-report.json)

The duplicate audit compared every admitted frame's decoded pixel hash and 64-bit DCT
perceptual hash against all 1,154 decoded field-v1 video frames across train, development and
test. The nearest cross-clip distance was 16 bits, above the existing five-bit review
threshold, and no recording group or media hash overlaps. Within a clip the nearest sampled
pair was four bits apart with a minimum stride of 26 frames, which is expected for a continuous
subject and is recorded rather than rejected. [Versioned cohort](../tools/annotate/field-v1/verification/hard-clips-ablation-cohort.json)

## Training and scoring

Both matched arms start from the same SHA-256-pinned RF-DETR Nano COCO weights, at 384 pixels
with the DINOv2 encoder frozen, AdamW at 0.0001, batch four, and Python, NumPy and PyTorch
seeded with 42. This ablation sets `patience` equal to the epoch budget in both arms, so a
short arm cannot stop early and leave the matched-update claim unearned; the control still
completed all 30 epochs, exactly as in T-014. The control reproduced T-014's video-only
checkpoint scores, operating points and per-clip metrics byte for byte, which confirms that
the instrument and the seeding are deterministic across tickets.

Dense video scoring reuses the T-012 evaluator at confidence 0.50 and 0.10 with IoU 0.50,
including boxes covering at most 1% of image area and the camouflage challenge annotations.
The secondary arm is reported in full but is not a matched comparison: at 30 epochs of 18
minibatches it spends 540 optimizer updates against 270. [Detector recipe](field-detectors.md)
· [Stills ablation](field-stills.md)

## Reproduce

Build the RF-DETR environment as its own directory, because `transformers==5.4.0` is not in the
lockfile and `uv sync` prunes it from the project `.venv`.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/ablate_hard_clips.py
cohort=artifacts/field-v1
out=artifacts/hard-clips-ablation
weights=artifacts/pretrained/rf-detr-nano.pth

artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" prepare --corpus data
cmp "$out/cohort.json" tools/annotate/field-v1/verification/hard-clips-ablation-cohort.json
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

The cohort and report commands re-verify the frozen benchmark and split manifests, the
prepared export, every reviewed frame hash, the projected training and development exports,
the checkpoint hashes, the resolved trainer options, the matched optimizer-update budget and
the replay checkpoints before writing. `--arm video-plus-hard-clips-equal-epochs` adds the
secondary arm with the extra epoch budget.

## Follow-ups

- **T-018** isolates the overlay problem: re-sample the same three clips with the broadcast
  logo and caption regions cropped or masked out, and re-run the matched-update comparison.
- **T-019** separates confidence calibration from coverage: fit the supplemented recipe at a
  lower learning rate, or with checkpoint selection restricted to the video-like epochs, to
  test whether the epoch-6 collapse is a schedule effect rather than a cohort effect.
- **T-020** harvests explicit negative intervals from training-permitted footage so
  empty-frame false positives are measured against a supplement that contains them.

Do not read this report as "hard clips cannot help". It measures one cohort of 38 frames, one
seed and one schedule under a supplement that is half broadcast overlay and has no negatives.
The supported conclusion is narrower: these three clips, added to the video-only recipe, did
not improve this detector at either reported operating point.
