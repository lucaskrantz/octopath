# Empty-interval ablation on field-v1

Do not adopt the 38-frame empty-interval supplement on its own. It removed the false positives
that T-017 could not train away — on the 44 field-v1 development negatives from 1 to 0 at
confidence 0.50 and from 37 to 0 at 0.10, and on 48 held-out empty frames from the same clips
from 22 to 0 and 83 to 1 — but the same checkpoints lost most of the detector. At
0.50 the supplemented arm produced no detection above the threshold and recall fell from 52.88%
to 0. At 0.10 precision rose by 57.4 points while recall fell by 27.9 points. The negative
frames are the first supplement in this series that moved empty-frame false positives, and they
moved them by switching the detector off. [Follow-ups](#follow-ups) · [Paired metrics and
per-frame counts](../tools/annotate/field-v1/verification/empty-intervals-report.json)

## Development results

The control arm is the T-014 video-only recipe: the 37 prepared Furvus eyebrow frames, 30 epochs
of nine minibatches. The treatment arm adds 38 reviewed empty frames from one training-permitted
recording group and runs 15 epochs of 18 minibatches. Both spend exactly 270 optimizer updates
and select their checkpoint on the same 23 prepared development images.

| Metric | Video only | Video plus 38 empty frames |
| --- | ---: | ---: |
| AP50 | 71.08% | 61.45% |
| AP50–95 | 50.93% | 46.90% |
| Precision at 0.50 | 93.22% | no detection above 0.50 |
| Recall at 0.50 | 52.88% (110/208) | 0.00% (0/208) |
| False positives on 44 empty frames at 0.50 | 1 | 0 |
| Small boxes matched at 0.50 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.50 | 0/22 | 0/22 |
| Precision at 0.10 | 41.53% | 98.95% |
| Recall at 0.10 | 73.08% (152/208) | 45.19% (94/208) |
| False positives on 44 empty frames at 0.10 | 37 | 0 |
| Small boxes matched at 0.10 | 0/3 | 0/3 |
| Camouflaged boxes matched at 0.10 | 1/22 | 0/22 |

At confidence 0.50 the whole loss sits in reef-exit, which fell by 103 matches to zero; the other
three development recordings moved by −1, 0 and −6. At 0.10 the losses were spread out: reef-exit
−30, observatory-kelp −10, red-sea-camouflage −4 and mimic-reappearance −14, and the single
camouflaged match disappeared. The small stratum still contains only three boxes, so it gives no
usable small-object evidence either way. [Per-clip deltas](../tools/annotate/field-v1/verification/empty-intervals-report.json)

Checkpoint selection explains the shape of both results. The treatment fit peaked on the 23
prepared development images at epoch 3 with 38.49% mAP50–95 and never beat it in the remaining
twelve epochs (final epoch 37.17%), so the selected checkpoint is the earliest epoch the schedule
offers; its mAP50 peaked separately at epoch 9. The control peaked at epoch 30, exactly as in
T-014 and T-017. The matched-update comparison therefore bundles the cohort with an early
selection, which is the same confound T-019 was opened to separate for the hard-clip cohort.

## Held-out empty frames

The second measurement set is 48 empty frames that were never training negatives: 24 from each
reviewed span, taken at the half-stride midpoints of the same intervals and verified against
recorded frame hashes before every inference. They test whether the supplement generalises past
the exact images it was trained on.

| Measurement set at 0.50 | Video only | Video plus 38 empty frames |
| --- | ---: | ---: |
| Sand and shell-rubble bed, 24 frames | 0 (0.000 per frame) | 0 (0.000 per frame) |
| Coarse gravel and shell rubble, 24 frames | 22 (0.917 per frame) | 0 (0.000 per frame) |
| All 48 frames | 22 (0.458 per frame) | 0 (0.000 per frame) |

| Measurement set at 0.10 | Video only | Video plus 38 empty frames |
| --- | ---: | ---: |
| Sand and shell-rubble bed, 24 frames | 47 (1.958 per frame) | 0 (0.000 per frame) |
| Coarse gravel and shell rubble, 24 frames | 36 (1.500 per frame) | 1 (0.042 per frame) |
| All 48 frames | 83 (1.729 per frame) | 1 (0.021 per frame) |

At 0.50 every control false positive on the held-out set comes from the gravel span, while the
control's single false positive on the 44 development negatives is in observatory-kelp. At 0.10
the control fires on all 48 frames. The supplemented arm fires on one held-out frame in the whole set. This
is the strongest empty-frame control measured on this benchmark so far, and it comes with the
recall collapse in the table above.

## Cohort

The corpus offers very little explicit negative material outside the reserved field-v1 groups.
The audit enumerated 64 video assets in 43 recording groups whose source is verified, carries
`training` in its permitted uses, and whose recording group is disjoint from all four development
groups, both reserved test groups and `commons-kora27-red-sea`. Each was sampled at ten timestamps
across its duration and audited for overlays, lighting and octopus visibility. Sixty-two assets
were rejected: the NOAA deep-sea clips and several Commons and figshare clips carry burned-in
broadcast logos, watermarks, title cards, credit strips or subtitle text; the T-017 clips are
excluded by this ticket; the PLOS, Munich Sealife, Journeyman and CEPH clips are laboratory,
market or aquarium scenes; two clips are macros of arm or sucker tissue; one night dive is lit by
a torch; and in the remaining clips the animal is identifiable in every sampled frame. The audit
of all 64 clips and the reason for each decision are in the review record.
[Review record](../tools/annotate/evidence/empty-intervals-report.json)

One recording group, `figshare-1558261`, supplies two clips where the octopus leaves the visible
area. In `figshare-1558261-beh-3313-supp-ary-video-1` the animal is identifiable up to frame 965,
a cut lands on a sand and shell-rubble bed at frame 968, and frames 970–1156 (38.80–46.24 s) are
empty under a slow camera pan. In `figshare-1558261-beh-3313-supp-ary-video-2` the octopus buries
itself at frames 640–660, a small pink object persists at the burial site so the following
interval is recorded as an abstention, and a cut at frame 1272 opens a static coarse-gravel bed
whose frames 1272–1830 (50.88–73.20 s) are empty. Neither clip carries any burned-in overlay, and
both are natural daylight footage at 640x360.

The review sampled 24 frames from each span at round(first + i*(last-first)/23) and recorded 100
judgments: 48 empty, 27 frames where the animal is visible and 25 abstentions. Continuity was
checked on runs of twelve consecutive decoded frames at the start, middle and end of each span
and across both transitions, not on the sampled frame alone. Thirty-eight of the 48 negatives
enter the training arm, 19 per span at round(i*23/18), which is the largest count that keeps 270
matched optimizer updates: 37 + 38 = 75 prepared images, 18 minibatches per epoch and 15 epochs.
The ten reviewed negatives left out and the 48 held-out frames stay in the record. The exported
label files for the negatives are empty, which is the standard YOLO encoding for a background
image; the pinned loader parses them into zero-row targets (75 images, 38 zero-row negatives,
every positive image unchanged), so background-only training images are representable and were
trained on rather than silently dropped. [Versioned cohort](../tools/annotate/field-v1/verification/empty-intervals-cohort.json)

The duplicate audit compared every admitted negative's decoded pixel hash and 64-bit DCT
perceptual hash against all 1,154 decoded field-v1 video frames across train, development and
test. No recording group or media hash overlaps, no exact duplicate exists and the nearest
cross-clip perceptual distance is 14 bits, above the five-bit review threshold. Within a span the
nearest sampled pair is zero bits apart with minimum strides of 7 and 23 frames: both spans are
near-static, so this is recorded rather than rejected, and it is the main limitation of the
cohort. One recording group and two scenes cannot teach a general "no octopus" prior; they can
only teach the two backgrounds they contain.

## Training and scoring

Both arms start from the same SHA-256-pinned RF-DETR Nano COCO weights, at 384 pixels with the
DINOv2 encoder frozen, AdamW at 0.0001, batch four, and Python, NumPy and PyTorch seeded with 42.
`patience` equals the epoch budget in both arms, so neither can stop early and leave the
matched-update claim unearned. The control completed 30 epochs and the treatment 15, for 270
optimizer updates each.

The control arm reproduced T-017's video-only instrument exactly where determinism was claimed:
the development observations file is the same 83db7e45 fingerprint, the quality, per-clip and
operating-point records are identical, and the selected epoch (30) plus both best COCO metrics
(0.64866849 AP50 and 0.47866190 AP50–95) match. The serialised checkpoint file differs
(81e4d5c0 against T-017's 3b15304d), exactly as T-017's own control differed from T-014's
970845a0: torch checkpoint bytes are not stable across runs, while the detections are. Training
took 488 s against T-017's 344 s because another detector fit was running on the host at the same
time. Dense video scoring reuses the T-012 evaluator at confidence 0.50 and 0.10 with IoU 0.50,
including boxes covering at most 1% of image area and the camouflage challenge annotations.
[Detector recipe](field-detectors.md) · [Hard-clip ablation](field-hard-clips.md)

The test groups stay reserved. The supplemented projection contains only train and val, the
38 extra images exist only in the supplemented training directory, the 23 development images
used for checkpoint selection are byte-identical in both arms, and the duplicate audit read all
1,154 field-v1 frames including the 172 test frames for integrity and duplicate isolation only.
Neither test recording, `field-v1-bait-camera` and `field-v1-brooding-aggregation`, contributes
training images or selection images.

## Reproduce

Build the RF-DETR environment as its own directory, because `transformers==5.4.0` is not in the
lockfile and `uv sync` prunes it from the project `.venv`.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/rfdetr-env uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/ablate_empty_intervals.py
cohort=artifacts/field-v1
corpus=data
out=artifacts/empty-intervals
weights=artifacts/pretrained/rf-detr-nano.pth

artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" prepare \
  --corpus "$corpus"
cmp "$out/cohort.json" tools/annotate/field-v1/verification/empty-intervals-cohort.json
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" run \
  --arm video-only --checkpoint "$weights"
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" run \
  --arm video-plus-empty-frames --checkpoint "$weights"
artifacts/rfdetr-env/bin/python "$runner" --dataset "$cohort" --output "$out" report
make check
```

`measure --arm <arm>` re-runs only the held-out empty-frame pass from an existing checkpoint. The
cohort and report commands re-verify the frozen benchmark and split manifests, the prepared
export, every reviewed frame hash, the sampled review and held-out indices against the recorded
sampling rule, the projected training and development exports, the checkpoint hashes, the
resolved trainer options, the matched optimizer-update budget, the reproducibility of the control
against T-017 and the checkpoint behind every empty-frame measurement before writing.

## Follow-ups

- **Separate the negative cohort from checkpoint selection.** Re-run this ablation with the
  selector pinned to the control's epoch or with the treatment arm trained to 30 epochs, so the
  0.50 recall collapse can be attributed to the negative frames rather than to an epoch-3
  checkpoint.
- **Broaden the negative cohort.** Review octopus-absent footage from sources outside the current
  corpus (unbaited camera deployments, ROV survey transit, empty den intervals) until the cohort
  holds at least twenty independent scenes across three recording groups, then repeat the
  matched-update comparison. Two near-static scenes from one group cannot support a general
  false-positive claim, and the corpus audit shows the present corpus cannot supply more.
- **Record the buried-animal interval as a benchmark case.** The `figshare-1558261` burial at
  frames 640–660 is an explicit presence-uncertain interval; add it to the review vocabulary so
  future harvesting does not have to choose between admitting and discarding it.

Do not read this report as "negatives do not work". It measures 38 near-duplicate background
frames from one recording group, one seed and one schedule, selected at the earliest checkpoint
the schedule produced. The supported conclusion is narrower: this cohort removed the empty-frame
false positives that T-017 could not remove, and it did so by suppressing detection almost
entirely.
