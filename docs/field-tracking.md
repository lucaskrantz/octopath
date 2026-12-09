# Field-v1 tracking and camera audit

Use **ByteTrack** for the next forecast comparison. Both trackers tied on the frozen development cohort with the same YOLOX-Nano detections, so carry forward the existing backend. Use a fixed image reference for the observatory clip, stabilize the reef-exit and moving-camera clips, and suppress forecasts when the reference is unreliable. The reef-exit audit found enough drift to warrant stabilization despite its original camera classification.

The pilot detector matched **31 of 208** reference instances before tracking at the configured high-confidence threshold. Neither tracker added any matches at IoU 0.50 or produced a forecast on a matched track record. Prioritize the [detector comparison](../tickets/T-012-compare-field-detectors.md) before relying on deployed forecast scores. The [machine-readable results](../tools/annotate/field-v1/verification/tracking-audit.json) record the shared detector stream hash, pilot checkpoint, camera settings, and measurements by clip.

## Tracking

The experiment used four field-v1 development recording groups, 257 decoded frames, and 252 reviewed frames. One inference pass supplied the same scored detections to both trackers. For each camera mode, the trackers also received the same camera states. TrackEval used confirmed observed tracks and the frozen labels. HOTA, DetA and AssA are averaged over TrackEval's IoU grid. IDF1, identity switches and recovery use IoU 0.50. [Frozen field-v1 cohort](../tools/annotate/field-v1/README.md)

| Backend with audited camera policy | HOTA | DetA | AssA | IDF1 | ID switches | Misses | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteTrack | 10.89% | 7.82% | 15.25% | 10.23% | 0 | 177 | 367 |
| BoT-SORT | 10.89% | 7.82% | 15.25% | 10.23% | 0 | 177 | 367 |

All 31 matches came from reef-exit. At confidence 0.50, the untracked detector scored 31 true positives, 228 false positives and 177 misses at IoU 0.50. The recovery windows covered one partial physical occlusion in observatory-kelp and one out-of-view reappearance in mimic-reappearance. Neither backend matched the identity in the checked frames on either side of either event, so the two events yield no same-ID recovery comparison.

## Camera reference and forecast history

Codex selected rigid background features on unoverlaid frames, localized repeats by grayscale patch correlation, and visually checked the marks. A separate camera pass masked the full region swept by each landmark plus 24 native pixels on every side, keeping those marks out of the optical-flow fit. Residuals are measured relative to the first marked observation of each landmark in the same reliable reference. The raw and compensated columns use the same pairs. Reliability counts and reference changes come from the standard tracking replay. [Audit point record](../tools/annotate/field-v1/tracking-audit-points.json)

| Clip and selected camera mode | Reliable frames | Reference changes | Landmark pairs | Raw p95 drift | Compensated p95 drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reef exit, stabilized | 147 / 150 | 0 | 12 | 34.3 px | 5.2 px |
| Observatory kelp, fixed | 27 / 27 | 0 | 15 | 0.0 px | 0.0 px |
| Red Sea camouflage, stabilized | 26 / 38 | 3 | 16 | 96.1 px | 47.8 px |
| Mimic reappearance, stabilized | 0 / 42 | 4 | 0 | — | — |

The observatory marks cover the rigid housing on the left side. The Red Sea pass had insufficient background matches and warmup gaps at excerpt frames 0–5, 26–28 and 31–33. Some stabilized Red Sea correspondences still drifted substantially across the uneven reef. The mimic camera sweep blurred the seabed enough to prevent persistent landmark marks, and the estimator reported insufficient background matches on 36 of 42 frames.

The stationary baseline exercised the pipeline's two-second history gate. All modes yielded zero forecast-ready records matched to an octopus at IoU 0.50. A ready history describes the available past observations. Future target coverage is measured in the forecast benchmark.

| Camera policy | Ready histories out of 446 reviewed track records | Ready histories among 31 matched records |
| --- | ---: | ---: |
| Auto on all clips | 149 | 0 |
| Fixed on all clips | 188 | 0 |
| Stabilized on all clips | 185 | 0 |
| Camera manifest with auto for moving footage | 188 | 0 |
| Audited per-clip policy above | 185 | 0 |

## Box centre versus mantle motion

The comparison uses manually marked visible mantle centres and the existing reviewed visible-extent boxes on the same frames, projected into the held-out camera audit's stabilized reef reference. Displacement is from the first to last marked frame. The peak disagreement compares the two displacement vectors from the start of each interval. The points are approximate and the intervals are from one animal.

| Observed movement | Excerpt frames | Mantle displacement | Box-centre displacement | Peak disagreement |
| --- | --- | ---: | ---: | ---: |
| Arms move with a nearly stationary mantle | 10–29 | 12.8 px | 39.8 px | 30.8 px |
| Animal swims out of the frame | 59–79 | 392.4 px | 133.5 px | 267.4 px |

The full visible box followed the arms during the first interval and lagged the mantle during the exit. The current forecast target is the visible box centre, so interpret the motion trail and forecast accordingly.

## Reproduce

Use the [installed field-v1 dataset](../tools/annotate/field-v1/README.md#reproduce) and the [T-008 checkpoint](detector-pilot.md#reproduce-the-training-run). The script checks the frozen label fingerprint and development media hashes, then writes the observations and scores locally.

```bash
uv run --no-sync python tools/annotate/field-v1/track_audit.py \
  --dataset data/field-v1 --checkpoint artifacts/detector/best.pt \
  --output artifacts/field-tracking
```
