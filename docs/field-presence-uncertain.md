# Presence-uncertain intervals beside field-v1

`field-v1` is frozen at
`0ab35ceea32bbffbdd164e5f91bfec6606aa36d04e163962aa1660da1c4e3c20`, so an interval where neither
reviewer can adjudicate presence cannot enter it: a new case would change the fingerprint every
comparison built on it was measured against. This set stands beside it. It freezes six
presence-uncertain intervals — 591 frames from three clips in three recording groups, including the
`figshare-1558261` burial at frames 640–660 — under its own fingerprint
`8fb6392ffc06e5b6345fe1792ef7ace305106c0648a5f1d1c1c77f53d6076c2d`, and never merges into a
field-v1 split, manifest, prepared export or label.

The measured answer is narrow and mostly negative. With the current default detector recipe — the
video-only arm, refitted here so the number cannot be inherited — the detector never claims two
instances at once, fires above the tracker's high-confidence gate on 26 of 591 frames, and produces
seven distinct instances: one is a false instance, five are unresolved — four boxes on the burial
mound and one predicted box with no detection to adjudicate — and one contains an identifiable
animal. The tracker holds a confirmed instance to three frames before the burial begins, loses it,
re-confirms a new identity 223 frames later on the mound, and issues no forecast for any of the 84
track records.

[Frozen set](../tools/annotate/field-v1/verification/presence-uncertain-intervals.json) ·
[Review record](../tools/annotate/evidence/presence-uncertain-intervals.json) ·
[Behaviour report](../tools/annotate/field-v1/verification/presence-uncertain-report.json) ·
[Box review](../tools/annotate/field-v1/presence-uncertain-instances.json) ·
[Empty-interval negatives](field-empty-intervals.md)

## The intervals

Every interval is presence-uncertain because an existing review record abstains on its frames. No
new presence judgment is made here: the runner re-decodes each frame and refuses the set if a hash,
timestamp, review outcome or boundary differs.

| Interval | Clip and recording group | Source frames | Time range | Frames | Review that abstains |
| --- | --- | ---: | ---: | ---: | --- |
| `figshare-1558261-burial-640-660` | `figshare-1558261-beh-3313-supp-ary-video-2`, `figshare-1558261` | 640–660 | 25.60–26.40 s | 21 | T-020: frame 640 visible, frame 660 and the sampled span after it abstain |
| `figshare-1558261-post-burial-661-919` | same clip | 661–919 | 26.44–36.76 s | 259 | T-020: 12 sampled frames 680–900, all abstentions |
| `figshare-1558261-second-disappearance-966-1271` | same clip | 966–1271 | 38.64–50.84 s | 306 | T-020: 12 sampled frames 975–1250, all abstentions, after visible frames 920–965 |
| `observatory-kelp-emergence-6-7` | `field-v1-observatory-kelp`, `commons-an-octopus-is-visiting-00384-49520` | 88–89 | 1.50–1.75 s | 2 | T-010: `presence_uncertain`, inconclusive behind the housing |
| `observatory-kelp-exit-23` | same clip | 105 | 5.75 s | 1 | T-010: `presence_uncertain`, inconclusive before the clean exit |
| `mimic-reappearance-gap-22-23` | `field-v1-mimic-reappearance`, `commons-mimic-octopus-video` | 364–365 | 1.47–1.53 s | 2 | T-010: `presence_uncertain`, a weak fragment under blur |

The burial is the interval T-020 named. The two `figshare-1558261` spans beside it are the
abstentions T-020 actually recorded: the animal buries itself in the sand over 640–660 and a small
pink object persists at the burial site, so the span was withheld from the empty-frame cohort. The
corpus intervals stop one frame before the first later reviewed visible frame and start one frame
after the last earlier reviewed visible frame — frame 920–965 is adjudicated visible, which is why
the post-burial span ends at 919 and a second span begins at 966. Five frames come from T-010's
unresolved presence frames, which field-v1 already excludes from its canonical reviewed ranges.

## Adjudication rule and abstentions

An interval frame carries no reference box and no negative target. Thirty frames carry an explicit
abstention: 25 T-020 judgments plus the five T-010 unresolved frames. The box-level rule is what
makes any counting possible:

- `no_tissue` — the whole box is visible at full resolution and no mantle, arm, sucker or web is
  inside it. Only this verdict counts as a false instance.
- `unresolved` — the box covers the burial site, the obstruction boundary, or any tissue-like
  object whose identity cannot be settled. It is neither a true positive nor a false positive.
- `tissue_identifiable` — an animal is identifiable inside the box.

A presence-uncertain interval therefore cannot be scored as a false positive without that
adjudication, and this report never states a precision number for the set. What it reports is
detections, instances, their adjudications, and the reasons the forecast gate gave.

## Detector and instrument check

The instrument is the current default recipe: RF-DETR Nano from the SHA-256-pinned publisher
weights, 384 pixels, the DINOv2 encoder frozen, AdamW at 0.0001, batch four, seed 42, the 37
prepared Furvus images for 30 epochs of nine minibatches — 270 optimizer updates. The final-epoch
checkpoint is used for the replay, and its per-group weight digests are identical to the
development-selected checkpoint's, as T-021 found.

| Quantity at confidence 0.50 | Published video-only control | This fit |
| --- | ---: | ---: |
| AP50 | 71.08% | 71.08% |
| AP50–95 | 50.93% | 50.93% |
| Recall | 52.88% (110/208) | 52.88% (110/208) |
| Precision | 93.22% | 93.22% |

The development observations file reproduces the `83db7e45` fingerprint recorded by T-017, T-018
and T-021, so the interval results below are read from the same detector those reports measured. No
interval result was accepted before this check passed.

## Behaviour per interval

Replay uses the audited per-clip camera policy for the two field-v1 clips (`static` for
observatory-kelp, `stabilized` for mimic-reappearance) and the pipeline's default `auto` for the
`figshare-1558261` clip, which the T-013 audit does not cover; each interval records which policy
applied. Detections are counted at the tracker's gates: high 0.50, low 0.10, over a 0.01 detector
floor.

| Interval | Frames | Detections ≥0.50 | 0.10–0.50 | Distinct ids | Confirmed instance frames | Instances (false / unresolved / identifiable) | Forecast records | Forecasts available |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `figshare-1558261-burial-640-660` | 21 | 0 | 22 | 1 | 0 | 0 / 1 / 0 | 17 | 0 |
| `figshare-1558261-post-burial-661-919` | 259 | 24 | 257 | 4 | 47 | 0 / 4 / 0 | 65 | 0 |
| `figshare-1558261-second-disappearance-966-1271` | 306 | 1 | 324 | 1 | 0 | 1 / 0 / 0 | 1 | 0 |
| `observatory-kelp-emergence-6-7` | 2 | 1 | 4 | 1 | 0 | 0 / 0 / 1 | 1 | 0 |
| `observatory-kelp-exit-23` | 1 | 0 | 1 | 0 | 0 | – | 0 | 0 |
| `mimic-reappearance-gap-22-23` | 2 | 0 | 0 | 0 | 0 | – | 0 | 0 |
| All six | 591 | 26 | 608 | 7 | 47 | 1 / 5 / 1 | 84 | 0 |

Forecast suppression reasons per track record:

| Interval | `lost` | `camera_unreliable` | `unconfirmed` | `insufficient_history` |
| --- | ---: | ---: | ---: | ---: |
| `figshare-1558261-burial-640-660` | 17 | 9 | 0 | 17 |
| `figshare-1558261-post-burial-661-919` | 13 | 65 | 5 | 65 |
| `figshare-1558261-second-disappearance-966-1271` | 0 | 1 | 1 | 1 |
| `observatory-kelp-emergence-6-7` | 0 | 0 | 1 | 1 |
| `observatory-kelp-exit-23`, `mimic-reappearance-gap-22-23` | no track record existed, so no reason was recorded | | | |

## What the detector does while the animal is unidentifiable

- **It does not invent extra instances.** No frame in any interval carries two simultaneous
  confirmed instances on either clip; the maximum is one.
- **It fires on the burial mound, not on blank substrate.** All 24 above-gate detections in
  661–919 and the four identified instances there (`3`, `4`, `5` and confirmed track `6`, observed
  on 47 frames at up to 0.598) sit on the sand and shell-rubble around the small pink object at the
  burial site that T-020 recorded. Every one of those boxes is `unresolved`: they are detections of
  something tissue-like that cannot be identified, and calling them true or false would be
  fabricated either way.
- **One adjudicable false instance exists.** In the 306-frame second-disappearance span the only
  detection above 0.50 fires on the last frame before the cut, on a pale sand patch inside the
  coarse-gravel bed; the identical patch is reviewed empty from frame 1272 on, and no tissue is
  visible in the box. That is one false instance in 591 frames, at the cut boundary.
- **It drops the track at the burial and re-acquires a new identity later.** In the same replay the
  pre-burial animal is held as a confirmed track on frames 565–637 and goes unobserved from 638, so
  the confirmed track ends three frames before the burial starts; it coasts through 640–656 and
  dies. A new identity is confirmed on frames 860–906 on the mound and is lost from 907. After 907
  no instance is confirmed for the rest of the clip, including frames 920–965, which T-020
  adjudicated as visible: the tracker never re-associates the animal it can see again.
- **Every forecast is suppressed.** Zero of 84 track records carry a forecast. On the
  `figshare-1558261` clip, which has no audited camera policy, the default `auto` reference is
  unreliable on 564 of the 586 interval frames (`insufficient_background_match` on 516, warmup on
  47 and one scene reset), and `camera_unreliable` is attached to all 65 post-burial records, so the camera gate
  hides the detection gate there. On the two audited field-v1 clips the reasons are
  `unconfirmed`/`insufficient_history` only, or no record exists at all: in observatory-kelp the
  replay never confirms an instance on any frame of the clip, and in mimic-reappearance it confirms
  one only on excerpt frames 2–7, before the animal leaves.
- **One review abstention was resolvable.** At observatory-kelp excerpt frame 7 (source 89) the
  detector's single above-gate box covers an animal whose mantle and curled arms are identifiable
  against the sand. That detection is correct, and the frozen review's abstention is conservative
  for that frame; field-v1 keeps its abstention, and the set records the box verdict instead.

## Why field-v1 is provably unchanged

Every freeze, measure and report run re-checks the installed field-v1 before it reads a frame:

- `manifests/benchmark.json`, `manifests/split.json` and `manifests/quality.json` are byte-identical
  to the committed copies, and the committed benchmark hashes to
  `0ab35ceea32bbffbdd164e5f91bfec6606aa36d04e163962aa1660da1c4e3c20`.
- The prepared export still carries fingerprint
  `8db1fc6c450186fc1bc319787af1ee5e03dfdc7573966cc01e5a843afe58b42b`.
- All six canonical label files still hash to the `labels_sha256` recorded in the frozen benchmark.
- The six intervals reference 5 frames inside two field-v1 excerpts, and 0 of those frames fall
  inside a field-v1 reviewed range: they are exactly the frames field-v1 leaves out, and the split
  gains no entry.

The new set is a separate manifest with its own fingerprint; no field-v1 artefact is regenerated,
extended or re-frozen by any command in this ticket.

## Reproduce

`transformers==5.4.0` is not in the lockfile, so build the RF-DETR environment as its own directory
and never into the project `.venv`. The installed field-v1 benchmark and the corpus are read-only
inputs.

```bash
UV_PROJECT_ENVIRONMENT="$PWD/artifacts/rfdetr-env" uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/presence_uncertain.py
dataset=/Users/lucas/PythonProjects/octopath-artifacts/field-v1  # installed field-v1, read-only
corpus=data
out=artifacts/presence-uncertain
weights=/Users/lucas/PythonProjects/octopath-artifacts/pretrained/rf-detr-nano.pth

artifacts/rfdetr-env/bin/python "$runner" freeze --dataset "$dataset" --corpus "$corpus" --output "$out"
cmp "$out/set.json" tools/annotate/field-v1/verification/presence-uncertain-intervals.json
artifacts/rfdetr-env/bin/python "$runner" fit --dataset "$dataset" --checkpoint "$weights" --output "$out"
artifacts/rfdetr-env/bin/python "$runner" measure --dataset "$dataset" --corpus "$corpus" --output "$out"
artifacts/rfdetr-env/bin/python "$runner" report --dataset "$dataset" --output "$out"
cmp "$out/report.json" tools/annotate/field-v1/verification/presence-uncertain-report.json
```

`freeze` re-decodes all 591 interval frames and refuses the set if a hash, timestamp, review
outcome, interval boundary or the installed field-v1 identity differs. `fit` refuses to start if the
fit directory exists, so each run is a fresh fit; on this host the 30-epoch fit took 640 s, and the
two development scoring passes follow it. `measure` replays ByteTrack over one window per clip
(frames 560–1271 of the `figshare-1558261` clip, and the full excerpt of each field-v1 clip) and
refuses the measurement if the final-epoch weights differ from the development-selected ones.
`report` attaches the box review to every measured instance, refuses the run if a measured instance
has no review or a review names a box that no longer exists, and compares its output with the
committed report. The two `cmp` lines hold when the run uses the same output directory; on a fresh
clone the checkpoint file hash differs because the pinned trainer serialises absolute paths into
the file, so `report` compares everything except that field and the per-group weight digests carry
the identity.

## Limitations

- One seed, one schedule, one checkpoint rule and one host. Nothing here bounds seed variance; the
  interval counts are a single measurement of the current default recipe.
- The `figshare-1558261` clip has no camera audit and the default `auto` reference fails on 564 of
  its 586 interval frames, so its forecast-reason counts measure the camera gate as much as the
  detection gate. The two audited clips are too short (3 frames in total) to supply forecasts
  either.
- The box review is a single agent pass on six crops plus one predicted box. It separates "no
  tissue in this box" from "tissue-like and unresolved", which is enough to count false instances
  but not enough to score the unresolved ones.
- The intervals are 3 clips from 3 recording groups. The burial is one animal in one bullet.

## Follow-ups

Proposed, not filed.

- **Audit a camera policy for `figshare-1558261`.** Done when a landmark pass records a reliable
  reference on the burial clip, and the interval replay is repeated with that policy so the
  forecast reasons separate the camera gate from the detection gate. Verify: the audit's reliable
  frame count and the replay's `camera_unreliable` count per interval. Depends on this report.
- **Adjudicate the burial mound.** Done when the pink object at the burial site has reference
  annotations for frames 640–919, so the five `unresolved` instances become scored true or false
  positives. Verify: reference boxes for those frames in a new review record and a re-run of the
  measurement with interval precision and recall. Depends on this report.
- **Bound the interval behaviour across process seeds.** Done when the interval counts are reported
  for at least three process seeds, since T-019 showed the confidence-0.50 operating point of a
  single fit spans 58 boxes on field-v1. Verify: per-seed instance and detection counts with the
  weight digests. Depends on this report and T-019.
