# Final-test detection and tracking gates on field-v1

The frozen video-only RF-DETR Nano recipe was fitted once and scored on the two reserved field-v1
test recording groups. Both roadmap targets are missed, by wide margins: **mAP@0.50 is 29.66%
against the 0.75 target, 45.34 points short, and IDF1 is 13.62% against the 0.80 target, 66.38
points short.** The 172 reviewed test frames carry 443 reference boxes and no explicit negatives.
Detection is strongly bimodal: the deep-sea brooding-aggregation recording reaches AP50 77.80%,
while the bait-camera recording reaches 11.93%, and the aggregate is dominated by the 278 bait
boxes. Tracking is detection-bound — association quality is high where detections exist (brooding
AssA 89.86%) — and neither recording yields a matched forecast-ready history.
[Machine-readable report](../tools/annotate/field-v1/verification/final-test-gates-report.json)

## The frozen recipe and the reserved split

One fit, the documented video-only control: 37 prepared training images, 30 epochs of 9
minibatches, 270 optimizer updates, batch 4, 384 px, DINOv2 encoder frozen, AdamW at 1e-4, process
seed 42, no early stop. The scored checkpoint is the one saved at the end of the last scheduled
epoch (`training/weights/last.pt`), the [T-021 final-epoch rule](field-checkpoint-selection.md);
the development-selected `best.pt` is weight-identical to it, so the rule removes the selection
rather than moving it. The fit took 1,062 s on an Apple M3 with one other agent running.

| Item | Value |
| --- | --- |
| Initializer | RF-DETR Nano COCO, SHA-256 `d8d6b9ee…7440d` |
| Resolved trainer options | AdamW 1e-4, weight decay 1e-4, batch 4, imgsz 384, freeze `backbone.encoder`, `epochs` 30, `patience` 30, seed 42, EMA 0.993, no AMP, no multi-scale |
| Schedule | 37 images → 9 minibatches × 30 epochs = 270 optimizer updates |
| Scored checkpoint | `last.pt`, file SHA-256 `c499c818…885b3` |
| Weight digests (`model` / `train_model` / `ema`) | `1d8b3431…c4e7f0` / `f1808706…d2ecd4e` / `1d8b3431…c4e7f0` |
| Benchmark fingerprint | `0ab35cee…a36d04e163962aa1660da1c4e3c20` |
| Split fingerprint | `7bffe11f…bb0381d53` |
| Prepared-label fingerprint | `8db1fc6c…afe58b42b` |
| Training-export fingerprint | `121b1905…117796a2e6` |
| Reviewed rows (test) | 172 frames, 443 reference boxes, 0 explicit negatives |
| Reviewed rows (development) | 252 frames, 208 reference boxes, 44 explicit negatives |

The weight digests and the training-export fingerprint equal T-021's seed-42 control exactly, so
the recipe that was spent on the test split is the recipe the development series published.

## Camera policy fixed before scoring

The two test groups' camera modes were never selected on test performance. The rule is the
pipeline's own default, `auto`, for every test clip — a clip-independent choice that was committed
in [the pre-registration record](../tools/annotate/field-v1/verification/final-test-camera-policy.json)
(`7e2c427a…46e00d4`) before the first reserved-test inference pass; the commit that added it
precedes every test-scoring run in the topic history. The record states what informed the rule
(the shipped `camera.mode` default and the evaluation protocol) and what did not (any test
detection or tracking score, the clips' `camera_mode` metadata and the development groups' audited
per-clip modes). The replayed camera states under `auto` are:

| Test recording | Camera states | Reference changes |
| --- | --- | ---: |
| Bait camera | 136 static, 3 unreliable | 0 |
| Brooding aggregation | 30 stabilized, 3 unreliable | 1 |

The development audit's per-clip modes cover only the four development groups, so they were not
extended to the test footage. No alternative test camera mode was scored, and no threshold moved
after the test numbers existed.

## Instrument check

Before any test frame was scored, the fitted control had to reproduce the published development
instrument exactly. It does, at quality, per-clip, observation-hash and weight level.

| Check | Published | Reproduced |
| --- | ---: | ---: |
| AP50 (252 reviewed development frames) | 71.08% | 71.08% |
| AP50–95 | 50.93% | 50.93% |
| Precision at 0.50 | 93.22% | 93.22% |
| Recall at 0.50 | 52.88% (110/208) | 52.88% (110/208) |
| Same quality, per-clip records and observation hash as T-021 | — | yes |
| Same weight digests as T-021 seed-42 control | — | yes |
| Same training-export fingerprint | — | yes |

The test-scoring command is only reachable after this check passes; `run` raises before decoding a
test frame if any equality fails.

## Detection on the reserved test groups

Scored with the project's score-ranked 101-point interpolated AP, up to 100 detections per frame
from a 0.01 confidence floor, at the configured 0.50 and 0.10 operating points with one-to-one IoU
0.50 matching. The 33 identity-ambiguous reference boxes (all in brooding aggregation, the
unresolved sixth fragment) are excluded from the reference set, and 22 detections that overlap
only that fragment at IoU 0.50 are ignored rather than counted as false positives, mirroring the
tracking instrument's ambiguous-ground-truth rule. Reference counts are the reviewed,
unambiguous boxes. Counting those 22 detections as false positives instead leaves every operating
point unchanged, because all 22 sit below the 0.10 confidence floor, and moves aggregate AP50 from
29.6577% to 29.6567%; the reported verdict does not depend on the ignore rule.

| Metric | Bait camera | Brooding aggregation | Aggregate |
| --- | ---: | ---: | ---: |
| Reviewed frames | 139 | 33 | 172 |
| Explicit negatives | 0 | 0 | 0 |
| Reference boxes | 278 | 165 | 443 |
| Reference small boxes (≤1% area) | 28 | 0 | 28 |
| Reference camouflage boxes | 278 | 0 | 278 |
| AP50 | 11.93% | 77.80% | 29.66% |
| AP50–95 | 5.47% | 45.71% | 15.48% |
| Precision at 0.50 | 9.09% (2/22) | 100.00% (18/18) | 50.00% (20/40) |
| Recall at 0.50 | 0.72% (2/278) | 10.91% (18/165) | 4.51% (20/443) |
| False positives at 0.50 | 20 | 0 | 20 |
| Small boxes matched at 0.50 | 0/28 | — | 0/28 |
| Camouflage boxes matched at 0.50 | 2/278 | — | 2/278 (0.72%) |
| Precision at 0.10 | 17.59% (73/415) | 68.33% (164/240) | 36.18% (237/655) |
| Recall at 0.10 | 26.26% (73/278) | 99.39% (164/165) | 53.50% (237/443) |
| False positives at 0.10 | 342 | 76 | 418 |
| Small boxes matched at 0.10 | 0/28 | — | 0/28 |
| Camouflage boxes matched at 0.10 | 73/278 | — | 73/278 (26.26%) |

Every bait-camera box is also a camouflage box, so the camouflage stratum is that recording. The
28 small boxes are bait-camera edge fragments and none is matched at either operating point. The
reserved test partition contains only positive frames, so the empty-frame false-positive rate
cannot be measured on it and remains a development-only measurement (one false positive at 0.50
and 37 at 0.10 on the 44 development negatives).

## Tracking on the reserved test groups

ByteTrack under the pre-registered `auto` camera policy, scored by TrackEval through the project's
own instrument: HOTA, DetA and AssA averaged over the IoU grid, IDF1, MOTA, identity switches and
fragmentations at IoU 0.50, only observed confirmed tracks, ambiguous-only predictions ignored.

| Metric | Bait camera | Brooding aggregation | Aggregate |
| --- | ---: | ---: | ---: |
| HOTA | 7.52% | 40.27% | 25.40% |
| DetA | 5.54% | 18.05% | 9.90% |
| AssA | 10.20% | 89.86% | 71.02% |
| IDF1 | 2.52% | 31.63% | 13.62% |
| MOTA | −11.51% | 18.79% | −0.23% |
| Identity switches | 0 | 0 | 0 |
| Fragmentations | 2 | 0 | 2 |
| Misses | 274 | 134 | 408 |
| False positives | 36 | 0 | 36 |
| Matched instances | 4 of 278 | 31 of 165 | 35 of 443 (7.90%) |
| Matched forecast-ready histories | 0 | 0 | 0 |

The suppression counts behind the forecast column are 70 insufficient history, 31 lost, 7
unconfirmed and 3 camera-unreliable. No matched track on either recording sustained the
two-second observation history the deployable forecast gate requires, so the reserved test split
supplies zero forecast targets. Association is not the bottleneck: on brooding aggregation AssA is
89.86% while DetA is 18.05%, and the bait-camera replay degrades because only four of its 278
instances are ever matched by a confirmed track.

## The roadmap targets, scored explicitly

| Target | Required | Measured | Verdict | Margin |
| --- | ---: | ---: | --- | ---: |
| mAP@0.50 (AP50) on the reserved test groups | ≥ 0.75 | 0.2966 | **missed** | −0.4534 (45.34 points short) |
| IDF1 (TrackEval, IoU 0.50) | ≥ 0.80 | 0.1362 | **missed** | −0.6638 (66.38 points short) |

Neither target is close, and neither is a rounding question. For the roadmap this means the M6
row cannot move to verified: final-test detection and tracking are now measured rather than
unknown, and they fail. M7's release decision cannot rest on these field gates. The development
series (AP50 71.08% on four development recordings) overstated deployment quality by 41.42 AP50
points, which is the size of the domain shift between the four Commons-derived development
recordings and the two reserved groups.

Two facts limit how the miss should be read, and neither rescues it. First, the aggregate is
dominated by volume: 278 of the 443 reference boxes are bait-camera boxes, so the aggregate is
mostly a statement about that one static BRUV clip. The brooding recording alone clears the AP50
target, 77.80%, and 0.10-confidence recall there is 99.39% at 68.33% precision, so the detector
ranks deep-sea octopuses well but emits low confidences for them; the configured 0.50 operating
point switches off 146 of its 164 true matches. Second, the tracker's association is strong where
detections exist, so a detection or calibration gain would propagate to IDF1. Nothing measured
here suggests a tracking-backend defect.

## Contributions, duplicates and rights

The two test groups supplied nothing to the fit, the checkpoint selection, the thresholds or the
camera policy. The trainer's dataset descriptor names only `images/train` (37 images from
`furvus-eyebrow-01`, recording group `furvus-tci-ethogram-pilot`) and `images/val` (23 development
images); the prepared export's 10-image `images/test` sampling is never read. The test recording
groups `commons-noaa-wk215-deep-sea-octopuses` and `figshare-34021392` appear in neither export, and
the training-export fingerprint is byte-identical to T-021's.

The duplicate check compares every training image with every decoded test frame: exact
decoded-pixel SHA-256 matches 0, perceptual-hash distance 0 at the five-bit threshold, and the
minimum cross-split perceptual distance is 22 bits. The benchmark's own frozen audit records zero
cross-split matches over every decoded benchmark frame and no recording-group overlap. The rights check
re-reads the corpus manifest: both test recordings are licence-verified with evaluation permitted;
brooding aggregation is a public-domain US federal work, and the bait camera's publisher states no
licence, which the corpus carries under the operator's any-licence approval with the dataset note
recorded in the [field-v1 readme](../tools/annotate/field-v1/README.md).

## Reproduce

```bash
UV_PROJECT_ENVIRONMENT="$PWD/artifacts/rfdetr-env" uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

runner=tools/annotate/field-v1/final_test_gates.py
dataset=/Users/lucas/PythonProjects/octopath-artifacts/field-v1
weights=/Users/lucas/PythonProjects/octopath-artifacts/pretrained/rf-detr-nano.pth
out=artifacts/final-test

artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --output "$out" run \
  --checkpoint "$weights"
artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --output "$out" replay
artifacts/rfdetr-env/bin/python "$runner" --dataset "$dataset" --output "$out" report
make check
```

`run` fits the single recipe, scores development, refuses to continue unless the instrument check
passes exactly, and only then scores the test frames. `score` re-scores test from an existing fit,
`replay` re-runs ByteTrack on both test clips under the pre-registered policy, and `report`
re-verifies the schedule, the checkpoint hashes, the fingerprints, the policy, the coverage, the
duplicate and rights checks, and writes
`verification/final-test-scores.json`, `verification/final-test-tracking-replay.json` and
`verification/final-test-gates-report.json`.

## Follow-ups

The reserved split is now spent, so none of these can be selected on field-v1 test performance.
They are proposed, not filed.

- **Freeze a field-v2 benchmark with a fresh reserved test split before the next recipe change.**
  The field-v1 test split cannot be looked at again for selection, so any detector or threshold
  work selected on these numbers would contaminate it. Done when: a new benchmark revision with
  new reserved recording groups exists with its own fingerprints, provenance and reviewed labels,
  and the field-v1 split is recorded as spent in the roadmap. Verify: the new split's duplicate,
  rights and reservation checks, and a written statement of which groups are reserved. Depends on:
  T-010. [Evidence](field-test-gates.md)
- **Measure a development-calibrated confidence threshold against these fixed operating points.**
  The brooding recording matches 18 boxes at 0.50 and 164 at 0.10, so the preset threshold, not
  the ranker, is what switches the operating point off. Done when: a threshold is selected on the
  development split only and reported with the true and false positive counts it yields on the
  development recordings, alongside the already-measured 0.50 and 0.10 test values. Verify: the
  selection curve, the selected threshold, and the test values at that fixed threshold recorded
  without re-selecting. Depends on: T-027, T-025. [Evidence](field-test-gates.md)
- **Give the static bait-camera domain training coverage from training-permitted footage.** The
  recipe trains on one pilot clip and the bait recording, 278 of the 443 test boxes, is a
  different camera, resolution and behaviour. Done when: a training cohort covering static BRUV
  footage is prepared from training-permitted recordings, fitted once under the frozen recipe, and
  scored on development and on the reserved field-v2 split. Verify: cohort provenance and duplicate
  checks, the matched-update schedule, per-recording AP50 and recall, and matched forecast-ready
  histories. Depends on: T-027, T-021. [Evidence](field-test-gates.md)
- **Restore forecast supply on deployment-like footage.** No matched track on either test
  recording reached the two-second history gate (70 insufficient-history, 31 lost, 7 unconfirmed,
  3 camera-unreliable suppressions), so the forecast stage has no test coverage. Done when: a
  development-selected configuration yields matched forecast-ready histories on development at
  the configured confidence, with the per-recording gate counts, before it is measured once on
  field-v2. Verify: the gate counts, the matched histories and the unchanged tracker backend.
  Depends on: T-013, T-027. [Evidence](field-test-gates.md)
