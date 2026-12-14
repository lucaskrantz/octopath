# The BRUV cohort against its own held-out deployment

Training on the T-039 deployment cohort did **not** move detection on its own held-out deployment,
and at the matched 270-update budget it made the field-v1 development recordings much worse. Site
89 stays a hard deployment-domain failure for both arms: the control matches **1 of 46 boxes at
confidence 0.50** (AP50 **0.34%**) and the treatment **0 of 46** (AP50 **0.33%**). On the four
field-v1 development recordings the control reproduces the host instrument at **AP50 71.86%** and
**119/208 boxes at 0.50**, while the treatment scores **AP50 33.18%** and **2/208** at the same
270 updates. The honest direction is **null on the deployment holdout and adverse on development**.
[Pre-registration](../tools/annotate/field-v1/verification/bruv-cohort-preregistration.json) ·
[Machine report](../tools/annotate/field-v1/verification/bruv-cohort-report.json) ·
[T-039 cohort](bruv-cohort-v1.md) · [Checkpoint selection](field-checkpoint-selection.md) ·
[Seed variance](field-overlay-free-seed-variance.md)

## What was compared

Two RF-DETR Nano fits under one recipe: frozen DINOv2 encoder, AdamW at 1e-4, batch four, 384
pixels, process seed 42, `patience` equal to the epoch budget so neither fit can stop early, and
the checkpoint ending each fit's own last scheduled epoch (`training/weights/last.pt`). Both start
from the publisher's SHA-256-pinned COCO weights `d8d6b9ee…`.

| Arm | Training images | Minibatches/epoch | Epochs | Optimizer updates |
| --- | ---: | ---: | ---: | ---: |
| Control | 37 field-v1 prepared images (`furvus-tci-ethogram-pilot`) | 9 | 30 | 270 |
| Treatment | 120 = 37 field images + 83 T-039 cohort frames | 30 | 9 | 270 |

The treatment arithmetic is exact: **37 + 83 = 120 images, 120 // 4 = 30 minibatches per epoch,
and 270 / 30 = 9 epochs**, which is the control's **37 // 4 = 9 minibatches × 30 epochs = 270
updates**. The 23 field-v1 development images are identical in both arms and are used only for the
trainer's own checkpoint selection, never for the reported comparison.

The 83 cohort frames are chosen by a pre-registered, content-blind rule: proportional
largest-remainder allocation over the cohort's seven positive training groups by frozen prepared
frame counts, then an even index stride inside each group's frames ordered by
`(asset_id, frame_index)`. The allocation is 4/6/3/20/30/14/6 for sites 166, 171, 67, EX1603,
EX2103, EX2301 and EX2306. The rule reads no box coordinate, label value, detector score, held-out
frame or site identity beyond the recording-group id already frozen by T-039. Selected-frame
digest: `e7a0edf8fdf5ed8b030e02cd9ec872601ab5df122a98f7ca4dc5484395d57ecc`.

The pre-registered operating point is **confidence 0.30, match IoU 0.50** — the arithmetic midpoint
of the fixed 0.10 and 0.50 thresholds, written into the record and committed at `6877e23` before
any fit or score. Results are also reported at 0.50 and 0.10 with IoU 0.50. IoU 0.50 is used for
AP50 and IoU 0.50:0.95 for AP50–95.

## Instrument check

The control had to land inside the project's three-seed envelope before the treatment was scored.
It did, and it reproduced T-036's Linux-host control metric for metric:

| Metric | Published seed 42 | Declared envelope | This control |
| --- | ---: | ---: | ---: |
| AP50 | 71.08% | 69.08–71.88% | **71.86%** |
| AP50–95 | 50.93% | 50.59–51.81% | **51.37%** |
| Precision at 0.50 | 93.22% | 93.22–98.28% | **95.97%** |
| Matched boxes at 0.50 | 110/208 | 110–119 | **119/208** (57.21%) |

This is outside the published seed-42 value but inside the declared span, and identical to T-036's
measurement on this host (71.86% / 51.37% / 95.97% / 119). The matched-box upper bound of 119 is the
value T-036 already observed here, one above the seed-study maximum of 118. The cause is host-side:
the committed field benchmarks hash decoded-pixel evidence, and this Linux x86-64 host's PyAV
FFmpeg YUV→BGR conversion differs from the freezing Apple M3 host by a median of one grey level. A
Linux-local field-v1 rebuild is used; every clip, source frame range, label fingerprint and split
assignment is identical to the committed benchmark (committed fingerprints `0ab35cee…`, `7bffe11f…`,
`8db1fc6c…`; local `f16b6bd1…`, `9d37d574…`, `9a1d10c3…`).

Weight identity of the two final checkpoints:

| Arm | `model` / `ema` | `train_model` |
| --- | --- | --- |
| Control | `8be27a9a81649f67…` | `5c56a47cd2a7f979…` |
| Treatment | `46ea2c360491fc29…` | `91353d879677c951…` |

The digest is the SHA-256 of every tensor name, shape and float64 payload in the checkpoint's
`model`, `ema` or `train_model` group. Checkpoint file hashes are not content hashes on this
instrument because the payload embeds the run's absolute paths.

## Held-out deployment: site 89

Site 89 is one Tasman Fracture deployment, 46 reviewed positive frames and 46 reference boxes, all
inside the clip's reviewed camouflage interval, four of them small (≤1% of image area) and none
negative. No arm trained on it, selected a frame from it, chose an epoch from it or chose a
threshold from it. The one clip and the aggregate are the same rows.

| Arm | AP50 | AP50–95 | Point | Precision | Recall | Matched | False positives |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Control | 0.34% | 0.07% | 0.30 | 2.00% | 2.17% | 1/46 | 49 |
| Control | 0.34% | 0.07% | 0.50 | 2.50% | 2.17% | 1/46 | 39 |
| Control | 0.34% | 0.07% | 0.10 | 3.57% | 6.52% | 3/46 | 81 |
| Treatment | 0.33% | 0.05% | 0.30 | 0.00% | 0.00% | 0/46 | 60 |
| Treatment | 0.33% | 0.05% | 0.50 | 0.00% | 0.00% | 0/46 | 3 |
| Treatment | 0.33% | 0.05% | 0.10 | 0.93% | 6.52% | 3/46 | 321 |

The small stratum holds four boxes. Neither arm matches one at 0.30 or 0.50; both match 1/4 at
0.10. The camouflage stratum is all 46 boxes: the control matches 1 at 0.30 and 0.50 and 3 at 0.10,
the treatment 0 at 0.30 and 0.50 and 3 at 0.10.

The interval is wide in the only sense that matters: one deployment. The difference at 0.50 is
**−1 matched box** and at 0.30 also −1; at 0.10 the recall is identical at 3/46 but the treatment
emits 321 false positives against 81, so its precision at that point is 0.93% against 3.57%.
Read as a deployment sample, this is a null-to-slightly-negative result, not evidence that the
cohort helps. The control's own failure also confirms the domain gap directly: the frozen
video-only recipe matches one box in 46 on a deep baited deployment even though it scores 71.86%
AP50 on the development recordings.

## Field-v1 development recordings

Every number is on the same 252 reviewed frames, including 44 explicit negatives. Per-clip and
aggregate rows are below; the control reproduces T-036's Linux-host control and the treatment is
the matched-update arm at its final epoch.

| Recording | Arm | AP50 | AP50–95 | P@0.30 | R@0.30 | P@0.50 | R@0.50 | P@0.10 | R@0.10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reef-exit | control | 96.59% | 73.58% | 98.33% | 92.19% | 99.11% | 86.72% (111/128) | 85.52% | 96.88% |
| reef-exit | treatment | 45.64% | 36.12% | 68.18% | 23.44% | 100.00% | 1.56% (2/128) | 10.99% | 96.88% |
| observatory-kelp | control | 23.31% | 11.97% | 31.25% | 33.33% | 33.33% | 6.67% (1/15) | 9.09% | 73.33% |
| observatory-kelp | treatment | 10.05% | 3.85% | 0.00% | 0.00% | — | 0.00% (0/15) | 4.40% | 73.33% |
| red-sea-camouflage | control | 5.67% | 2.21% | 0.00% | 0.00% | 0.00% | 0.00% (0/38) | 3.74% | 10.53% |
| red-sea-camouflage | treatment | 4.73% | 1.16% | — | 0.00% | — | 0.00% (0/38) | 8.33% | 15.79% |
| mimic-reappearance | control | 46.80% | 24.99% | 72.73% | 29.63% | 100.00% | 25.93% (7/27) | 46.88% | 55.56% |
| mimic-reappearance | treatment | 36.50% | 16.59% | 100.00% | 11.11% | — | 0.00% (0/27) | 10.46% | 59.26% |
| **aggregate** | **control** | **71.86%** | **51.37%** | **83.97%** | **62.98% (131/208)** | **95.97%** | **57.21% (119/208)** | **38.02%** | **74.04% (154/208)** |
| **aggregate** | **treatment** | **33.18%** | **23.95%** | **67.35%** | **15.87% (33/208)** | **100.00%** | **0.96% (2/208)** | **9.79%** | **75.48% (157/208)** |

The treatment's final checkpoint is badly calibrated rather than simply less accurate. At 0.10 it
matches **157/208** boxes, three more than the control's 154, but emits **1,446** false positives
against the control's 251, so precision falls from 38.02% to 9.79%. At 0.30 it matches 33 boxes
against 131; at 0.50 only two detections survive above the threshold, both true. The drop is
concentrated in reef-exit, where 111 matched boxes become two, and mimic-reappearance, where seven
become zero; every recording's AP50 falls.

The small stratum cannot adjudicate: three reference boxes in development, and no arm matches one
at any of the three points. The camouflage stratum (22 development boxes) is also thin: control
0/0/1 and treatment 0/0/4 at 0.30/0.50/0.10. The treatment's four camouflage matches at 0.10 come
with the precision collapse above and are not a credible gain.

Why the final epoch is so much worse than the treatment's own best epoch is recorded, not hidden.
The trainer selected epoch 4 for the treatment (update 120 of 270, validator mAP50 48.78%,
mAP50–95 38.82%) and epoch 20 for the control (update 180, validator mAP50 62.43%, mAP50–95
46.50%). The comparison nevertheless scores the **last** checkpoint of each fit, as the
pre-registration and the project's matched-update rule require. The development-selected
treatment checkpoint is not a matched comparison and is not used for any reported number; its
existence shows that the 270-update budget with a larger dataset charges a convergence cost, not
that the cohort contains a signal the final rule missed.

## What the direction is

- **Site 89:** null to slightly negative. 1/46 → 0/46 at confidence 0.50 and 0.30; 3/46 → 3/46 at
  0.10, with the treatment's precision at 0.10 falling to 0.93%. One deployment cannot support a
  population claim in either direction.
- **Field-v1 development:** clearly negative at the matched budget. AP50 falls 38.68 points,
  AP50–95 27.42 points, confidence-0.50 recall from 119/208 to 2/208, and confidence-0.30 recall
  from 131/208 to 33/208. The only number that rises is confidence-0.10 recall, 154 → 157, bought
  with 1,195 extra false positives.
- **Strata:** the small stratum has three development boxes and four site-89 boxes and no arm
  matches more than one of them; it carries no evidence either way. The camouflage stratum is all
  of site 89 and 22 development boxes; the treatment does not improve it at any fixed high
  threshold.

The cohort did not close the deployment-domain gap on its own held-out deployment, and under this
budget it damaged the development behaviour it was added to improve. That is the finding. It does
not prove deployment footage cannot help — only 13 of the 83 selected frames are Tasman baited
deployment frames (the other 70 are NOAA ROV moving-camera frames), the budget is the control's,
and the final-epoch rule lands the treatment before its own selected epoch. Those are reasons the
result is bounded, not reasons to dress it up.

## Isolation and reservations

- Site 89 and the other held-out sites `bruv-tasfracture-site-90`, `bruv-tasfracture-site-62` and
  `bruv-tasfracture-site-205` contributed **zero** frames to training, frame selection, epoch
  choice, threshold choice or checkpoint selection. The treatment's eight training assets and
  seven selected cohort groups are listed in the machine report; no test stem, test asset or
  held-out group appears among them.
- The other three held-out sites have no reviewed clip and no material, so they could not
  contribute even accidentally.
- The treatment projection contains only `images/train` and `images/val`; the 23 development
  images are byte-identical to the control's.
- The reserved field-v2 split was not decoded, labelled, scored or inspected. The only field-v2
  artifact consulted was the committed reservation list's `recording_group_id` and `split` fields,
  by the existing T-039 cohort builder's disjointness check; no field-v2 clip, frame, label or
  score was opened. `field-v2` remains unspent.

## Limits

- One deployment (site 89), 46 frames, 46 boxes. The difference is one box at 0.50 and one at 0.30;
  the interval around that is wide and not estimable from a single deployment.
- One process seed (42). This study bounds a direction, not a seed distribution. T-022 showed the
  supplemented arms can span 20 boxes across three seeds.
- The matched-update rule forces a choice: 37 + 114 = 151 images would need a minibatch count that
  does not divide 270. The treatment uses **83 of the cohort's 114 positive training frames**;
  31 are excluded by the `images // 4 | 270` arithmetic, not by performance. The 35 empty negatives
  are not used, so the supplement is exactly the declared 114-frame domain rather than a
  negative-suppression arm.
- Only 13 of the 83 selected frames are Tasman baited deployment frames; 70 are NOAA ROV footage.
  The cohort is dominated by moving-camera dives, while site 89 is a static baited deployment.
- The final-epoch rule charges the larger dataset a convergence cost: the treatment's best
  validator epoch was 4 of 9 (update 120), not update 270.
- The host is not the freezing machine. The control reproduces T-036's Linux control exactly and
  sits inside the declared seed envelope, but not the published seed-42 values. All numbers are
  from the Linux-local field-v1 rebuild.
- Cohort labels are one visual reviewer's estimates within roughly 10–25 native pixels; the
  camouflaged animals are the hard case. This study inherits that limit unchanged.

## Reproduce

```bash
UV_PROJECT_ENVIRONMENT="$PWD/artifacts/rfdetr-env" \
  uv sync --locked --extra ml --extra rfdetr --extra evaluation

runner=tools/annotate/field-v1/ablate_bruv_cohort.py
weights=artifacts/pretrained/rf-detr-nano.pth
field=artifacts/field-v1
bruv=artifacts/bruv-v1
out=artifacts/bruv-cohort

artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" prepare
artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" preregister
# commit the pre-registration before any fit or score
artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" \
  fit --fit control --checkpoint "$weights"
artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" \
  score --fit control --split development
# the command above refuses to continue unless the control lands inside the declared envelope
artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" \
  score --fit control --split site89
artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" \
  fit --fit treatment --checkpoint "$weights"
artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" \
  score --fit treatment --split development
artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" \
  score --fit treatment --split site89
artifacts/rfdetr-env/bin/python "$runner" --field-v1 "$field" --bruv "$bruv" --output "$out" report
make check
```

On this Linux host the field-v1 dataset is the T-036 structural local rebuild; the committed
installer refuses to rebuild byte-for-byte because of the decoded-pixel drift described above. The
BRUV cohort rebuilds byte-for-byte against its committed manifest. The control fit took 1,660 s and
the treatment 1,544 s on 4 CPU threads; each scoring pass decoded the relevant reviewed frames at
float32.

## Proposed follow-ups

These gaps need separate work; none is filed in this change.

- **Bound the site-89 difference across seeds.** One seed gives a one-box difference. Done when:
  both arms are refitted under at least three process seeds at the same 270-update schedule and the
  report states the per-seed site-89 and development AP50, matched boxes at 0.30/0.50/0.10 and the
  paired spread. Verify: per-seed trajectories, digests, schedules and the site-89 counts. Depends
  on: T-042, T-022. Evidence: this doc and the machine report.
- **Test whether the treatment's deficit is the budget, not the domain.** The treatment selects
  update 120 but is scored at 270. Done when: both arms are refitted at 540 updates (control
  60 × 9, treatment 18 × 30) and scored at the final epoch on site 89 and development. Verify:
  both schedules, update counts, digests and the same metric set. Depends on: T-042, T-021.
  Evidence: the treatment's validator peak at epoch 4 and its final-epoch collapse here.
- **Use all 114 cohort frames.** The matched-update arithmetic excluded 31. Done when: the
  budget is redefined so all 114 cohort frames are trained and both arms are compared at the same
  update count. Verify: the arithmetic and the exact selected-frame count. Depends on: T-042.
  Evidence: this doc's selection section.
