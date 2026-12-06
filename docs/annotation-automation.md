# Automated annotation: policy and measured pilot

**Status:** current — operator decisions of 2026-12-06, plus the first measured route comparison. No
labels have been produced yet and `data prepare` is still blocked.

Every asset in `data/manifests/media.json` is `unannotated`, so preparation, splitting and detector
training cannot run. The annotation protocol in [annotation.md](annotation.md) assumes a person at a
CVAT instance. This document records the decision to automate that work and what the first
measurement actually supports.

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

## What the pilot measured

Run date 2026-12-06 on this machine (Apple M3, CPU). Cohort: the three `furvus` ethogram clips and
the four Kora27 Red Sea clips — 84 frames sampled as four windows of three consecutive frames per
clip, frozen by SHA-256 in [evidence/frames.json](../tools/annotate/evidence/frames.json).
Reproduce with [tools/annotate/pilot.py](../tools/annotate/pilot.py):

```bash
uv run --no-sync python tools/annotate/pilot.py sample
uv run --no-sync --with 'transformers>=4.57,<5' python tools/annotate/pilot.py run-owlv2
uv run --no-sync python tools/annotate/pilot.py run-track --seed owlv2 --tracker mil
uv run --no-sync python tools/annotate/pilot.py import-agent --input data/pilot/agent-boxes.json
uv run --no-sync python tools/annotate/pilot.py score
```

| Route | Frames | Coverage | Boxes/frame | Median box area | Median aspect | Temporal IoU | Wall time/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agent` (boxes judged by eye in an agent session) | 8 | 0.875 | 0.88 | 0.057 | 0.94 | — | not measured |
| `owlv2` (text-prompted zero-shot, per frame) | 84 | 0.94 | 3.54 | 0.255 | 0.71 | 0.904 | 0.21 s |
| `track-mil` (owlv2 seed, propagated over the whole clip) | 84 | 0.857 | 0.86 | 0.311 | 0.68 | 0.989 | 7.29 s |

Cross-route agreement, best box per frame, median IoU:

| Pair | Frames | Median IoU |
| --- | ---: | ---: |
| `agent` vs `owlv2` | 7 | 0.13 |
| `agent` vs `track-mil` | 6 | 0.129 |
| `owlv2` vs `track-mil` | 69 | 0.392 |

Read as:

- **The local detector floods.** `google/owlvit-base-patch32` at threshold 0.01 returns 3.54 boxes
  per frame with a median area of a quarter of the image, and it fires on bare reef. It is a triage
  tool, not a label source. The `owlv2-base-patch16-ensemble` checkpoint will not load under
  transformers 4.57 ("state dictionary … corrupted"), so the ensemble was not tested.
- **Propagation drifts, and slowly.** MIL tracking holds local consistency (temporal IoU 0.989
  between neighbouring samples) while disagreeing with per-frame detection (0.392), which is exactly
  the failure mode of a long single-seed track. It also costs 7.3 s per sampled frame because it
  decodes and updates every frame of a 1080p clip.
- **The agent route makes the tightest boxes and can abstain.** One box per positive frame plus one
  explicit negative on a reef frame where the detector placed boxes; median box area 5.7% of the
  frame versus 25.5%.
- **Nobody has ground truth here.** These are agreement and self-consistency numbers, never accuracy.
  The agent route covers 8 frames from one annotator, and its boxes are visual estimates.

## What follows from it

The measurement does not support any single route as a label source. It supports a hybrid whose
parts are individually verified:

1. An agent proposes and verifies boxes on a sampled frame set (its strength: tight boxes,
   abstention, hard negatives).
2. A local tracker propagates between verified frames within a window (its strength: cheap dense
   coverage), with a re-anchor at every window boundary so drift cannot accumulate across a clip.
3. Re-run this pilot on the hybrid and compare against the same frozen 84 frames before writing any
   label. The acceptance bar is agreement with the agent boxes on window interiors, not with itself.

Open questions the pilot could not answer: how many sampled frames per clip are enough to be
`exhaustive`; whether agent boxes are tight enough for a one-class detector to learn scale from; how
the 1,600 iNaturalist stills should be posed (whole-animal photos, no temporal context); and whether
moving-camera clips (all 1,671 assets currently record `camera_mode: unknown`) need a different route.

## Evidence

- [report.json](../tools/annotate/evidence/pilot-report.json) — the scored route comparison.
- [agent-boxes.json](../tools/annotate/evidence/agent-boxes.json) — the agent route's boxes and its
  explicit negative.
- [frames.json](../tools/annotate/evidence/frames.json) — the frozen cohort with per-frame SHA-256.

These are copies of `data/pilot/`, which is not tracked because `data/` is ignored; regenerate the
whole set with the commands above.
