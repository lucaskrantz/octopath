# Box propagation for independent review

Use `sparse-lk-box-v2` for offline correction proposals on short, verified
single-animal shots. Keep direct review for longer gaps. The
[annotation pilot](annotation-automation.md) requires at least 80% of positive
references at IoU ≥ 0.50 in **each** set. Forward tracking failed both sets.
No dataset labels, queue records or training admissions changed.

Version 2 checks every decoded frame for [fades](harvest.md#sampling-and-scene-boundaries)
even on clips from older indices. It omits drafts while the view is too
dark to compare. A changed view or a window ending before the comparison
requests correction. Inspect the transition and select separate
verified windows. Scene boundaries and manual exclusions still veto a window.

## Measurements on Apple M3, 2026-12-20

| Reference set | Boxes / frames | Mean positive IoU | Passed / positive | Positive corrections |
| --- | ---: | ---: | ---: | ---: |
| Pilot two frames after reset | 17/28 | 0.605 | 17/26 | 9 |
| Pilot before reset | 6/21 | 0.117 | 3/20 | 17 |
| Social Life held-out interiors | 3/3 | 0.824 | 3/3 | 0 |

The [seven-clip replay](../tools/annotate/video-v1/verification/propagation/pilot.json)
took 107.685 s including hash checks and decode with one OpenCV thread.
It used the same 28 resets (26 positives, one negative and one uncertain)
and scored before reading the next anchor into the tracker. Missing positives
score zero. Neither negative had a box. The uncertain interior is unscored.
There were 13 suspected cuts, two losses and one suspected occlusion.
These are heuristic stops, not adjudicated edits. The previous MIL route
passed 26/26 and 8/20. Neither route qualifies for automatic use.

The [24-frame shot](propagation-references.md) took 0.446 s to predict with
one initialization and no intermediate resets. Raw endpoint IoU was 0.328.
That triggered one identity conflict requiring review of the entire track.
After seeing this drift on the **known endpoint**, I added drift correction
before opening the held-out references. The
[saved drafts](../tools/annotate/video-v1/verification/propagation/drafts.json)
retain raw and adjusted boxes for all 22 interior frames. The
[held-out scores](../tools/annotate/video-v1/verification/propagation/score.json)
were 0.862, 0.754 and 0.856 at clip frames 6, 12 and 17. No misses or
track ID changes occurred on those frames. Nineteen interiors lack targets.
Neither benchmark can establish multi-animal identity break rates.
The pilot measures uncorrected forward drift. Only the documentary window
has a verified second endpoint available for correction.

## Method and limits

The [backend](../src/octopus/annotation/propagation.py) runs on CPU without
a model download. Prior [SAM results](sam-annotation-pilot.md) failed the same
boundary rule. Use a frozen T-057 endpoint pair, its original extraction and
the corresponding selection. The map provides geometry, timeline, graphics
and scene bounds. The selection supplies exclusions, including the manual
347–382 fade break. Neither supplies interior boxes. Known breaks veto the
window. The caller must supply all known exclusions until T-056.

Track up to 120 corners per box at ≤640 px width using forward and backward
Lucas–Kanade flow. Reject inconsistent points and estimate a robust similarity
transform. Stop on large brightness changes, insufficient features, poor
round trips, conflicting motion, jumps or graphic overlap. A stop leaves any
earlier proposals pending review. Missing proposals never imply absence.

When the raw last box overlaps the verified endpoint by at least 0.25 IoU,
distribute its coordinate errors linearly by frame index, checking graphics
again. Below 0.25 retain only raw drafts. Below 0.50 flag the track even if
adjusted. These are engineering heuristics. Neither endpoint agreement nor
an empty correction list approves a draft. T-051 must independently verify
each admitted frame and resolve all conflicts.

## Replay

For byte comparisons against the frozen v1 measurements above, use commit
`0496c2c`. With v2, omit the comparison loop and review any new stops.

Set DATA to the acquired data directory with pilot JPEGs and EXTRACTION to
the [T-057 extraction](propagation-references.md#replay). Use fresh outputs.

```bash
tool=tools/annotate/propagate.py
root=tools/annotate/video-v1/verification
s=$root/references
uv run --no-sync python "$tool" artifacts/pilot.json pilot "$DATA"
uv run --no-sync python "$tool" artifacts/drafts.json predict "$EXTRACTION" "$s/inputs.json" "$s/selection.json"
uv run --no-sync python "$tool" artifacts/score.json score artifacts/drafts.json "$s/reference.json"
for f in pilot drafts score; do cmp "artifacts/$f.json" "$root/propagation/$f.json"; done
make check
```
