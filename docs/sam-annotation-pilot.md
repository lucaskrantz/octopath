# SAM 2.1 offline annotation pilot

## Results

Neither SAM route met the 80% IoU rule on both interiors and boundaries. The reviewed-anchor
route passed the interior check in both cohorts. Adding the first YOLOX-Nano checkpoint's
prompts lowered agreement and increased false boxes on empty field frames.

| Cohort | Draft route | Interior IoU ≥ 0.50 | Boundary IoU ≥ 0.50 | False boxes on negatives | No proposal |
| --- | --- | ---: | ---: | ---: | ---: |
| Frozen pilot | SAM + reviewed anchors | 26/26 (100%) | 14/20 (70%) | 0/2 | 9/77 |
| Frozen pilot | SAM + specialist | 10/26 (38%) | 11/20 (55%) | 1/2 | 8/77 |
| Field development | SAM + reviewed anchors | 178/199 (89%) | 4/6 (67%) | 1/43 | 49/253 |
| Field development | SAM + specialist | 147/199 (74%) | 3/6 (50%) | 6/43 | 48/253 |

The specialist supplied 35 prompts from 52 eligible pilot detections and 10 from 175 eligible
field detections. In the field interiors without a same-frame detector prompt, the specialist
route hit 146/190 (77%). Of the nine positive field interiors with same-frame detector
prompts, one reached IoU ≥ 0.50. Across both cohorts, 90 target frames triggered the route
disagreement flag. The reviewed-anchor route flagged 68 fragmented masks and the specialist
route flagged 99.

Both routes hit IoU ≥ 0.50 on all three observed emergence frames after partial occlusion
at the observatory, starting with source frame 92. In the mimic clip, where the octopus
left the view, both first recovered at source frame 367, 67 ms after the start of the
judged reappearance interval. Each matched 9/12 visible frames before the next anchor.

## Timed review results

| Route | Timed review | Visible references at IoU ≥ 0.50 | False boxes on negatives | Accepted proposals | Full-cohort drafting wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 34.6 s | 8/9 | 0/3 | — | — |
| SAM + reviewed anchors | 21.3 s | 8/9 | 0/3 | 1 | 782.3 s |
| SAM + specialist | 23.4 s | 8/9 | 0/3 | 0 | 976.0 s |

Each route covered the same 12 frames, with zero reviewer abstentions. The corrected
outputs reached the same count at IoU ≥ 0.50. The anchor route needed eight new boxes
and the specialist route needed nine. The observed review time was lower with SAM.
The sample is too small to establish a review saving at comparable quality. One reviewer
completed the passes in fixed order, and the timing omitted anchor acquisition.

Both models ran on an Apple M3 CPU with four PyTorch threads. Drafting wall time sums
preparation, model setup, and per-clip model work over all 341 input frames. Adding the
measured review gives 803.6 s for reviewed anchors and 999.3 s for specialist prompts.
The direct total is 34.6 s for the 12-frame sample. These totals have different coverage.
The host slept during the mimic excerpt. The performance-counter measurements exclude
system sleep, and the machine-readable report records the full elapsed command time.
[Machine-readable report](../tools/annotate/evidence/sam-pilot-report.json)

## Method

The pilot compares direct visual review, SAM 2.1 Tiny with reviewed anchors, and the same SAM
route with extra prompts from T-008's first YOLOX-Nano checkpoint. The detector supplies its
highest-confidence box per eligible input frame at confidence ≥ 0.50. Up to five prompts per
clip are evenly spaced by rank among those detections. Detector prompt slots exclude existing
anchors. The offline specialist route can condition on later detections
within the same anchor interval. Shared negative and uncertain anchors reset tracking without
supplying a box. A later detector box can start a new mask within such a segment.
[First detector run](detector-pilot.md) · [SAM 2.1 implementation](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) · [HideAndSeg](https://link.springer.com/article/10.1007/s00227-026-04971-x)

The original cohort uses the 84 hash-checked JPEGs as a sparse sequence with four sampled
windows in each clip. Boundary predictions cross the unsampled gaps in one model step. The
field check uses every decoded frame in the four development excerpts. The reviewed anchors for field come from fixed keyframes in the primary pass. Scores
use the adjudicated labels, which combine primary and independent judgments. The pilot reference judgments come from one annotator.
The three Furvus pilot clips share a recording group with the specialist's training clip.
Reef-exit shares the recording used for T-008 validation.
[Frozen pilot](../tools/annotate/evidence/frames.json) · [Field-v1 reviews](../tools/annotate/field-v1/README.md)

A box encloses all positive-logit mask pixels in source coordinates. A mask with multiple
components of at least four pixels and at least 1% of its area is flagged for review. The
review sheets also flag route disagreements below 0.50 IoU or where one route abstains.
The first anchor of each clip is excluded. On every subsequent anchor frame, the score uses
the incoming prediction recorded before resetting from the reviewed anchor. The original
pilot interior check uses the third frame of each window. Field interiors include every
non-anchor frame. Each route must reach IoU ≥ 0.50 on at least 80% of positive references
in both sets. A missing box scores zero on a visible animal. Negative and uncertain
references have separate counts. The report also isolates interiors with no on-frame
detector prompt and records recovery before the next anchor.

## Timed review

One Codex reviewer judged the same 12 frames in three passes. Each pass had two
six-frame contact sheets with the same layout. The direct pass showed source pixels.
The assisted passes added the route's proposals and review flags. The timer covered
inspection and writing the decisions, including one entry retry on the first direct sheet.
The review order was direct, anchors, then specialist.
Repetition can make later passes faster. The timing covers these judgment sheets and
excludes historical anchor acquisition, model setup, and inference. Full-cohort compute
time is recorded separately. Pilot and field references were withheld from the sheets.
The measured inputs, prompt, and decisions are bound by SHA-256.
[Review prompt](../tools/annotate/sam-review-prompt.txt) · [Timed decisions](../tools/annotate/evidence/sam-timed-review.json)

## Reproduce

Use the acquired source dataset, an installed field-v1 benchmark, and the original
T-008 `best.pt`. The two model checkpoints are checked before inference. Install SAM
in the ticket worktree's environment after syncing the locked project dependencies.
The optional CUDA extension and SAM mask post-processing are disabled for the measured
configuration. The measured run uses CPU inference for both models.
[Field-v1 setup](../tools/annotate/field-v1/README.md) · [Detector checkpoint provenance](detector-pilot.json)

```bash
uv sync --locked --extra ml --extra evaluation
git clone https://github.com/facebookresearch/sam2.git artifacts/sam-setup/sam2
git -C artifacts/sam-setup/sam2 checkout --detach 2b90b9f5ceec907a1c18123530e92e794ad901a4
curl -fL -o artifacts/sam-setup/sam2.1_hiera_tiny.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
uv pip install --no-build-isolation hydra-core==1.3.2 iopath==0.1.10 portalocker==3.2.0
SAM2_BUILD_CUDA=0 uv pip install --no-deps --no-build-isolation -e ./artifacts/sam-setup/sam2

uv run --no-sync python tools/annotate/sam_pilot.py prepare \
  --source data --field data/field-v1 --output artifacts/sam-pilot
uv run --no-sync python tools/annotate/sam_pilot.py run \
  --output artifacts/sam-pilot --sam-checkpoint artifacts/sam-setup/sam2.1_hiera_tiny.pt \
  --detector-checkpoint artifacts/detector/best.pt --device cpu
for route in direct anchors specialist; do
  uv run --no-sync python tools/annotate/sam_review.py sheets \
    --output artifacts/sam-pilot --route "$route"
done
uv run --no-sync python tools/annotate/sam_review.py score \
  --output artifacts/sam-pilot --timed tools/annotate/evidence/sam-timed-review.json \
  --report artifacts/sam-pilot/report.json
```

The example reuses recorded timing only when the rendered sheet hashes match. For a new
timed run, record the reviewer, prompt hash, sheet hashes, UTC start and end times, and
responses using the committed review JSON as the format. The runner also supports `--device mps`
and `--device cuda`. Use `PYTORCH_ENABLE_MPS_FALLBACK=1` for MPS. The measured model and runtime provenance, prompt timestamps,
negative and uncertain counts, recovery windows, and per-route wall times are in the report.
[Machine-readable report](../tools/annotate/evidence/sam-pilot-report.json)
