# The larger-cohort comparison on field-v2: pre-registered, not scored

T-036 pre-registered both arms and fitted the video-only control, but the control failed the
pre-registered instrument check on this Linux x86-64 host: **AP50 71.86% and 119 of 208 boxes at
confidence 0.50 against the published 71.08% and 110**. The reserved field-v2 test groups were
therefore **not decoded, not scored and not spent** — the split remains available for a run whose
control reproduces the published instrument.
[Machine-readable diagnostic](../tools/annotate/field-v2/verification/cohort-arm-instrument-diagnostic.json) ·
[Pre-registration record](../tools/annotate/field-v2/verification/cohort-arm-preregistration.json) ·
[Runner](../tools/annotate/field-v2/measure_cohort.py)

## What was fixed before any fit

The pre-registration commit `c3e9254` fixed the comparison before a single field-v2 frame was
read: both arms run the frozen video-only RF-DETR Nano recipe (batch 4, 384 px, DINOv2 encoder
frozen, AdamW 1e-4, process seed 42, no early stop) at exactly 270 optimizer updates and are
scored at the checkpoint saved at the end of their own schedule (T-021's final-epoch rule). The
control keeps the field-v1 prepared export's 37 images and 30 epochs of 9 minibatches. The
treatment arm adds the T-035 cohort's admitted frames at a 216-image count — 179 cohort frames
plus the control's 37 — which gives 54 minibatches per epoch and 270/54 = 5 epochs. The 179
cohort frames are chosen by a test-blind rule, proportional largest-remainder allocation over the
five admitted video recording groups (15 `atlantic-white-spotted`, 25 `caribbean-dwarf`, 37
`flapjack`, 36 `very-deep`, 66 `figshare-1558261`) with an even index stride inside each group;
the other 34 admitted video frames and all 17 still observations are excluded by the
update-divisibility arithmetic alone.

The pre-registered operating point is confidence 0.50 with one-to-one IoU 0.50 matching — the
pipeline's configured display threshold — with confidence 0.10 also reported. The ByteTrack
camera policy is the pipeline's clip-independent `auto`. Empty-frame false positives are not
reported because the split has no explicit negatives, and the one `static` group is the wholly
occluded and truncated `brooding-macro` track, so its per-clip AP is a fixed-camera presence read
and not static-camera evidence ([T-038](field-v2-benchmark.md)).

## Why the frozen datasets had to be rebuilt here

The committed benchmark installers and the cohort builder recompute decoded-pixel hashes and
refuse to write a dataset unless it reproduces the committed manifest byte for byte. On this host
the PyAV FFmpeg YUV->BGR conversion differs from the Apple M3 host that froze the datasets by a
median of one grey level, so every decoded-pixel hash differs while every clip, source frame
range, label fingerprint, split assignment, camera mode and count is identical. `furvus-eyebrow-01`
frame 0 is recorded as `3284af43…` in the committed review evidence and decodes to `3de598dc…`
here; against the freezing host's saved pilot JPEG the local decode differs by a mean of 1.19 and
a median of 1 grey level. PyAV, OpenCV and the workspace FFmpeg all agree locally, so the drift
is host-side.

The local rebuilds therefore keep the structure and record the divergence:

| Dataset | Committed fingerprint | Local fingerprint | Differing fields |
| --- | --- | --- | --- |
| field-v1 | `0ab35cee…` | `f16b6bd1…` | six excerpt `media_sha256` plus the three derived fingerprints |
| field-v2 | `5c286a00…` | `98d5fdb5…` | five `media_sha256`, three cross-split perceptual distances (16/18/22 → 18/16/20 bits) and the three derived fingerprints |
| cohort-training-v1 | `42589647…` | `db5f8d39…` | the three derived fingerprints only |

Nothing else in any manifest differs, and the 252 reviewed field-v1 development rows fingerprint
identically to T-021 (`dc31f86b…`), which proves the labels and the scoring rows are
platform-independent.

## The control fit

Fitted once on the rebuilt field-v1 prepared export: 30 epochs of 9 minibatches, 270 optimizer
updates, 1,782 s on 4 CPU threads, no early stop, scored at `last.pt`. The schedule, seed,
initialiser hash and resolved trainer options all match the declared recipe.

| Metric | Published (T-021) | This host |
| --- | ---: | ---: |
| AP50 | 71.08% | 71.86% |
| AP50–95 | 50.93% | 51.37% |
| Precision at 0.50 | 93.22% | 95.97% |
| Recall at 0.50 | 52.88% (110/208) | 57.21% (119/208) |
| False positives on 44 empty frames at 0.50 | 1 | 1 |
| Precision at 0.10 | 41.53% | 38.02% |
| Recall at 0.10 | 73.08% (152/208) | 74.04% (154/208) |
| False positives on 44 empty frames at 0.10 | 37 | 55 |
| Per-clip AP50 reef-exit | 95.42% | 96.59% |
| Per-clip AP50 observatory-kelp | 26.59% | 23.31% |
| Per-clip AP50 red-sea-camouflage | 6.97% | 5.67% |
| Per-clip AP50 mimic-reappearance | 46.87% | 46.80% |

Eight of the nine extra confidence-0.50 matches are in `reef-exit` (111 against 103). The
trainer's own validation selected epoch 20 on this host against epoch 30 when the recipe was
published, and its epoch-30 validation AP50 is 63.46% against the published 64.87%. The weight
digests (`8be27a9a…` model/EMA, `5c56a47c…` training model) and the training-export fingerprint
(`72d995ef…`) differ from T-021's; the reviewed rows do not.

## Why this is a host limit rather than a recipe error

The same recipe, seed and schedule produce different weights on different hardware — the project
already documents that its fit is seed-sensitive, not bit-stable. The published three-seed study
fits the same video-only recipe and reports AP50 71.08% with 110 matches at seed 42, 71.88% with
118 at seed 7 and 69.08% with 111 at seed 2024 ([seed variance](field-hard-clip-seed-variance.md)).
This host's seed-42 control, 71.86% and 119, sits at the top of that published envelope, one match
outside it. The deviation is therefore the size of a process-seed change, which is exactly what
the pre-registration's exact-count pass rule cannot tolerate.

The frozen recipe is bit-reproducible on the host that froze it (T-014, T-017, T-018 and T-020
record the same control weights digest `1d8b3431…` four times) but is not cross-host
reproducible, for two independent reasons: the locally rebuilt prepared images differ from the
published ones by about one grey level, and x86 CPU reduction order is not bit-identical to
arm64. Neither can be undone with the inputs available here, because the published prepared JPEGs
and the committed decoded-pixel hashes exist only in artifacts on the freezing host.

## Why the reserved split was not read

The pre-registered pass rule requires identical matched counts (110/208) and the published AP50,
AP50–95, precision and recall at their published precision. That failed, and the runner enforces
the gate mechanically: a failed instrument raises before `run.json` is written, so the `score` and
`replay` commands cannot run for either arm. Scoring the test groups anyway would spend the single
allowed read on a run that cannot be tied to the published control, and the benchmark doc's
single-spend rule has no second reading. The decision was to stop and hand the choice back rather
than spend the split off-instrument.

No field-v2 frame has been decoded by either arm: the control fit read only the field-v1 prepared
export, and no treatment fit was started.

## A development side-read, taken after the decision

Once the decision above was committed (`7c37504`), the treatment arm was fitted too so the owner
would have a development data point. Both arms were fitted on this host under the pre-registered
rule and scored on the field-v1 development split — the same 252 reviewed frames and 44 explicit
negatives the instrument check uses. This is a development read, not the field-v2 gate; no
field-v2 frame was involved, and it does not change the Done-when or the owner question.

| Metric | Video only, 270 updates | Video + cohort, 270 updates |
| --- | ---: | ---: |
| AP50 | 71.86% | 65.35% |
| AP50–95 | 51.37% | 47.67% |
| Precision at 0.50 | 95.97% | 97.80% |
| Recall at 0.50 | 57.21% (119/208) | 42.79% (89/208) |
| False positives on 44 empty frames at 0.50 | 1 | 1 |
| Precision at 0.10 | 38.02% | 15.90% |
| Recall at 0.10 | 74.04% (154/208) | 80.29% (167/208) |
| False positives on 44 empty frames at 0.10 | 55 | 152 |
| Camouflage boxes matched at 0.10 | 1/22 | 9/22 |
| Small boxes matched at 0.50 | 0/3 | 0/3 |
| Per-clip AP50 reef-exit | 96.59% | 94.32% |
| Per-clip AP50 observatory-kelp | 23.31% | 10.47% |
| Per-clip AP50 red-sea-camouflage | 5.67% | 7.11% |
| Per-clip AP50 mimic-reappearance | 46.80% | 31.40% |
| Epoch its own validation selected | 20 of 30 | 3 of 5 |
| Fit wall time | 1,782 s | 1,801 s |

At the matched 270 optimizer updates the cohort arm is **behind** at the configured 0.50 operating
point: 89 matches against 119, AP50 65.35% against 71.86%, and it loses 25 boxes in `reef-exit`.
It is ahead only at the 0.10 confidence threshold's recall, 167 against 154, at a large precision
cost (15.90% against 38.02%) and more empty-frame false positives (152 against 55); it also finds
nine camouflage boxes at 0.10 against one. That is the same pattern T-021 measured for the earlier
supplements: a larger per-epoch cohort converges more slowly under a fixed update budget, so the
matched-update rule charges it for the size. It is a development-only read and does not generalise
to the reserved groups, but it does mean the owner's decision is not one where a null result is
surprising: nothing measured here suggests the cohort lifts the configured operating point.

## How to complete the measurement

Run the same pre-registration on a host that installs the frozen field-v1, field-v2 and
cohort-training-v1 datasets byte for byte — the Apple M3 host that froze them — where the
committed installers pass and the control reproduces T-021. The runner is committed at
[measure_cohort.py](../tools/annotate/field-v2/measure_cohort.py); the diagnostic record lists the
command sequence (`prepare`, two `run`s, four `score`s, two `replay`s, `report`). One caveat for
that run is already recorded: 15 of the 179 treatment frames come from
`commons-atlantic-white-spotted-vember-2026`, one of field-v2's two development groups, so the
**development** read is partly in-sample for the treatment arm. The benchmark doc permits
development use and the reserved test groups are unaffected; no field-v2 development number was
used for training, epoch choice, the operating point or this report.
