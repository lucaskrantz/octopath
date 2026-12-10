# Automated annotation: policy and measured pilot

**Status:** current — operator decisions of 2026-12-06 and hybrid pilot results of 2026-12-08.

The annotation protocol in [annotation.md](annotation.md) describes the review workflow. This
pilot measured how much of that workflow candidate routes could cover. The first dataset able
to run `data prepare` used direct visual review. [Reviewed cohort](annotation.md#first-reviewed-cohort)

## Decisions

1. **An agent may hold `reviewed_by`.** An automated reviewer is an accountable reviewer only when its
   identity and its input are both recorded. Use
   `reviewed_by: "agent:<model-or-agent-id>@<prompt-sha256-prefix>"`, keep the prompt, the response
   and the frame hashes it was produced from as evidence, and never write a human name into that
   field. A human reviewer keeps writing their own name.
2. **`draft` stays the default for machine output.** `reviewed` additionally requires `exhaustive:
   true` and `reviewed_ranges` covering the whole decoded clip, with explicit negatives for frames
   that contain no octopus. `octopus data import` downgrades anything missing those fields to
   `draft`, which is the behaviour we want: a partial machine pass cannot become test ground truth by
   accident.
3. **Test intervals get the strongest review available.** `octopus-agent-spec.md` (line 250) allows
   pseudo-labels to accelerate drafting and forbids using unreviewed pseudo-labels as test ground
   truth. An agent-signed `reviewed` interval is therefore acceptable for training and validation
   once its route is measured, and the test split still needs the most careful pass we have.

## Result

No measured route met the bar for automated draft labels across the clips. The hybrid agreed
with visual references two frames after a reset, but its predictions drifted before the next
anchor. T-004 used direct visual review for draft video labels, and T-007 measures direct visual
review on the iNaturalist stills before deciding how they enter training.

The follow-up SAM 2.1 test also fell short of the boundary requirement on the frozen
pilot and independently reviewed field excerpts. Its 12-frame review timing did not
establish a time saving at comparable quality. [SAM 2.1 pilot results](sam-annotation-pilot.md)

## Pilot method

The December 6 baseline and December 8 hybrid run used an Apple M3 CPU. The cohort has three
`furvus` ethogram clips and four Kora27 Red Sea clips. Each clip contributes four windows of three
consecutive frames, for 84 frames frozen by SHA-256.
[Frame manifest](../tools/annotate/evidence/frames.json)

Codex visually reviewed each window's first frame and, separately, its third frame. The first
frames supply 28 anchor judgments, including one reef view with no visible octopus and one
uncertain reef view. MIL starts from each of the 26 positive anchors, updates on every decoded
frame through the next anchor, then resets from the new judgment. Negative and uncertain anchors
clear the tracker. Updates run with one OpenCV thread and frames at most 640 pixels wide. Output
boxes use the original pixel coordinates. The final window ends at the last sampled frame.

The acceptance rule requires IoU of at least 0.50 on 80% of positive reference frames in each of
two sets. The interior set uses the third frame of every window, whose box the tracker never sees.
The boundary set compares the prediction from the previous window immediately before replacing it
with the next anchor. Missing predictions count as zero IoU on visible octopuses. Predictions on
negative references and uncertain references are counted separately. The interior check measures
short-lag agreement two frames after a reset. The boundary check covers the longer, unsampled gaps.
Both sets use visual estimates from the same annotator. The pilot has no independent ground truth.

With the licensed pilot clips acquired into `data`, run the following using the pilot script.
[Pilot script](../tools/annotate/pilot.py)

```bash
uv run --no-sync python tools/annotate/pilot.py sample
cmp data/pilot/frames.json tools/annotate/evidence/frames.json
uv run --no-sync --with 'transformers>=4.57,<5' python tools/annotate/pilot.py run-owlv2
uv run --no-sync python tools/annotate/pilot.py run-track --seed owlv2 --tracker mil
uv run --no-sync python tools/annotate/pilot.py import-agent --input tools/annotate/evidence/agent-boxes.json
uv run --no-sync python tools/annotate/pilot.py run-hybrid
uv run --no-sync python tools/annotate/pilot.py score
```

## Measurements

Coverage is the fraction of processed frames with a box. Median area is a fraction of the
image. Temporal IoU compares successive scored frames within each sampled window. Hybrid wall
time covers evidence checks, video decoding and tracking. Visual review time was unavailable.

| Route | Frames | Coverage | Boxes/frame | Median box area | Median aspect | Temporal IoU | Wall time | Wall time/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent` (visual review) | 56 | 0.929 | 0.93 | 0.087 | 0.77 | 0.944 | — | — |
| `hybrid` (agent anchors and MIL) | 84 | 0.929 | 0.93 | 0.086 | 0.77 | 0.950 | 196.1 s | 2.33 s |
| `owlv2` (text-prompted detection) | 84 | 0.940 | 3.54 | 0.255 | 0.71 | 0.904 | 17.5 s | 0.21 s |
| `track-mil` (single detector seed per clip) | 84 | 0.857 | 0.86 | 0.311 | 0.68 | 0.989 | 612.7 s | 7.29 s |

| Hybrid comparison | Positive references at IoU ≥ 0.50 | Median IoU | Negative references with a box | Uncertain references |
| --- | ---: | ---: | ---: | ---: |
| Held-out interiors | 26/26 (100%) | 0.923 | 0/1 | 1 |
| Next boundary, before reset | 8/20 (40%) | 0.178 | 1/1 | 0 |

Cross-route agreement uses the highest-ranked box on frames where both routes returned a box.
The `agent` versus `hybrid` row includes the 26 positive anchors copied into the hybrid output.

| Pair | Frames | Median IoU |
| --- | ---: | ---: |
| `agent` vs `hybrid` | 52 | 0.992 |
| `agent` vs `owlv2` | 49 | 0.731 |
| `agent` vs `track-mil` | 44 | 0.127 |
| `hybrid` vs `owlv2` | 73 | 0.747 |
| `hybrid` vs `track-mil` | 66 | 0.129 |
| `owlv2` vs `track-mil` | 69 | 0.392 |

The route named `owlv2` uses `google/owlvit-base-patch32` at threshold 0.01. It returns 3.54 boxes
per frame and fires on bare reef. The `owlv2-base-patch16-ensemble` checkpoint failed to load under
Transformers 4.57. The single-seed MIL baseline has the highest temporal IoU and a median IoU of
0.127 against visual references. Direct visual review yields one box when the octopus is visible
and can record an explicit negative or abstain when the outline is uncertain. Its agreement with
independently reviewed ground truth remains unmeasured.

## Evidence

- Scoring writes `data/pilot/report.json`. The repository keeps a copy of the measured results.
  [Pilot report](../tools/annotate/evidence/pilot-report.json)
- The 56 frame judgments include visual boxes, explicit negatives and abstentions. Running the
  agent import and hybrid commands uses the same judgments.
  [Agent evidence](../tools/annotate/evidence/agent-boxes.json)
