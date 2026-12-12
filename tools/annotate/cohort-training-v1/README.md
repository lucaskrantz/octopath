# Training cohort v1

A frozen, versioned cohort of reviewed octopus detection frames from field recordings that the
frozen field-v1 recipe never saw. It exists because the recipe under test trains on 37 prepared
images from one pilot clip and scores 29.66% AP50 on the reserved test split, with the 278
bait-camera boxes at 11.93% ([final-test gates](../../../docs/field-test-gates.md)). This cohort is
the data half of that repair; fitting and measuring it is T-036.

| Item | Value |
| --- | --- |
| Cohort version | `cohort-training-v1` |
| Cohort fingerprint | `425896474b9f071a229e152be9e93744c62d365f089ce9f671fcfb7abf73150f` |
| Prepared-dataset fingerprint | `e159b439ed8f43878af979b88ee62a5f79bd5d8d6c1b3e3318afa35ee59e39e0` |
| Split fingerprint | `3ed7ac73eeabbb194d689d06bb5e210b56a6b719c63aa220ae1498b02c9c0bdc` |
| **Video recording groups** | **5** |
| **Admitted video frames** | **213**, one box each, from six clips |
| **Still observations** | **17**, one frame each, reported separately |
| Reviewed frames | 326 (230 admitted, 78 abstentions, 10 negatives) |
| Camera composition | 1 video group measures a static camera, 1 stabilised, 3 moving |
| Sampling | 1.5 Hz, the field-v1 rate, per reviewed clip |

The three counts in bold are the ones that matter and they are never summed in a claim: a single
photograph is an observation, not a recording group. The machine-readable manifests are in
`verification/`: [cohort.json](verification/cohort.json), [rebuild.json](verification/rebuild.json),
[duplicate-audit.json](verification/duplicate-audit.json),
[group-isolation.json](verification/group-isolation.json) and
[rights-audit.json](verification/rights-audit.json). The review itself, with the reviewer, the
sampling rule, every frame's decoded SHA-256, every box's provenance and every abstention, is
[training-cohort-v1-report.json](../evidence/training-cohort-v1-report.json).

## What is in it

| Recording group | Media | Measured camera | Admitted frames | Overlay handling |
| --- | --- | --- | ---: | --- |
| `commons-caribbean-dwarf-octopus-260622` | video | moving | 30 | none present |
| `commons-atlantic-white-spotted-vember-2026` | video | moving | 18 | none present |
| `commons-noaa-flapjack-octopus-seafloor` | video | stabilised | 44 | T-018 logo rule, painted |
| `figshare-1558261` | video, two clips | moving | 78 | none present |
| `commons-noaa-very-deep-ghostli--moana-2016` | video | static | 43 | logo and caption painted |
| 17 `inat-*` observation groups | still | not a recording group | 1 each | none present |

## The group floors are not met from video, and that is the finding

The corpus does **not** supply fifteen field video recording groups, and it does not supply six
static-camera ones. Every training-permitted video group outside the reserved benchmark is either
laboratory, aquarium, market or handling footage, or carries a burned-in overlay drawn across the
animal, or only ever frames its subject as an extreme close-up that fills the frame. Five groups
survive, one of them measures a stationary camera. Seventeen single-frame iNaturalist observations
add camera and substrate variety, and they are reported as observations rather than counted toward
either floor. This is the same corpus finding T-033 reached; the per-group accept/reject record with
its reasons is in the review record's `candidate_audit`.

The six admitted clips hold 5.6 minutes of footage, which is 345 frames at 1.5 Hz before any
abstention — not the 39.6 minutes the ticket's premise attributed to them, which is the total across
all training-permitted assets including laboratories. After the overlay exclusions and the close-up
and empty spans, 213 positive frames are what remains. Reaching 400 would mean admitting frames
whose animal fills the frame or whose overlay is drawn across the label, and this cohort does not.

## Broadcast overlays are painted out, not tolerated

Three admitted clips carry burned-in overlays and all of them are painted before export, using the
geometry and rule T-018 established: each overlay rectangle is replaced by a mirrored copy of an
equal-sized background band from the same frame, and the band is chosen per frame so that it never
reads a labelled box, another overlay or its own rectangle. The per-frame geometry is recorded, and
a frame whose labelled box intersects a painted rectangle is excluded rather than repainted.

| Clip | Overlay | Frames painted | Frames excluded |
| --- | --- | ---: | ---: |
| `flapjack-octopus-seafloor` | broadcast logo, top left | 44 | 0 |
| `very-deep-ghostlike-incirrate-o--moana-2016` | NOAA globe and OKEANOS EXPLORER 2016 caption | 43 | 2 |

The route costs are in `overlay_handling` in the review record. The alternative route — excluding
the affected frames rather than painting them — would have cost all 87 frames and two of the five
video groups, so painting was chosen and the exclusions are the two frames whose box reaches the
caption band. `commons-noaa-new-octopus-speci-deep-waters` was dropped from the previous revision
because its caption is drawn across the animal's label box in 38 of 43 frames: that clip cannot be
painted without erasing animal pixels, and it must not be trained with its watermark, so it is out.

## Box provenance and how far each label was checked

Every admitted frame records how its box was obtained and whether it was re-inspected individually
at native resolution.

| Provenance | Frames | Meaning |
| --- | ---: | --- |
| `eye-native` | 74 | measured by eye on that frame at native resolution with a 50-pixel grid |
| `colour-extent` | 87 | initialised from a per-frame colour or brightness extent measurement |
| `propagated-camera` | 69 | mapped from a nearby eye-native keyframe by the camera estimator |

75 of the 230 admitted frames were re-inspected individually at native 1:1 with a 24-pixel
surround; the rest were inspected in drawn-box contact sheets at 0.5–0.75 scale. The 1:1 pass was
not decorative: it found and forced four corrections, recorded in `box_provenance.corrections` — an
asymmetric extent margin on the two close-approach clips, a relaxed pale-extent threshold on the
deep-sea clip, two re-measured quadrat keyframes, and one frame abstained because its colour extent
merged with a sediment patch. The remaining reduced-scale inspection is the limit of this pass and
is recorded as a limitation, not claimed as native verification.

## How it is built

The review record is the only input. `build.py` copies the reviewed assets out of the acquired
corpus, paints the recorded overlays into a lossless re-encode of each affected clip, writes one
canonical label file and one agent-evidence file per asset, validates the dataset with the project
validator (including the T-003 agent-evidence gate), freezes an all-`train` split, and exports at
1.5 Hz. It refuses to write the cohort unless the result equals the committed manifest.

```bash
# Rebuild and compare with the committed manifest (refuses on any difference)
uv run --no-sync python tools/annotate/cohort-training-v1/build.py \
  --source data --output /tmp/cohort-training-v1

# Re-derive the rights, isolation and duplicate audits from the corpus and the field-v1 benchmark
uv run --no-sync python tools/annotate/cohort-training-v1/audit.py \
  --source data --benchmark /Users/lucas/PythonProjects/octopath-artifacts/field-v1
```

Three independent builds produce the same cohort fingerprint and, for two of them, the same 553
files byte for byte, including the painted media that each build re-encoded independently
([rebuild.json](verification/rebuild.json)).

## Review method

Every clip was first triaged on contact sheets, then reviewed at native resolution with a 100-pixel
coordinate grid. Boxes were placed on keyframes and propagated with the pipeline's own camera
estimator, or measured from a colour extent, and every admitted frame was inspected with the box
drawn on it. One box per confidently identified octopus, covering its visible extent including
arms, clipped at the frame edges. Abstain when the identity or the visible extent is uncertain;
frames with no octopus tissue are explicit negatives. No detector, model output or existing label
was consulted while placing a box.

## Duplicate audit

Every admitted frame was compared with every decoded frame of all six field-v1 benchmark clips
(429 frames): exact decoded-pixel SHA-256 matches 0, matches at the project's five-bit perceptual
threshold 0, and the minimum cross-split perceptual distance is 14 bits. The comparison runs on the
reviewed source pixels; painting only rewrites overlay rectangles inside a frame, so it cannot
introduce a cross-split duplicate.

## Group isolation

No cohort recording group is one of the six frozen field-v1 groups, and none is the pilot group
`furvus-tci-ethogram-pilot`. The reserved set is read from
[the field-v1 benchmark manifest](../../field-v1/verification/benchmark.json) at build time, not
copied by hand, and `build.py` raises if any admitted group appears in it. field-v2 has not landed in
this repository, so its reserved groups cannot be named yet; `audit.py` records
`field_v2_present: false` and re-reads any future `tools/annotate/field-v2` manifest.

## Limitations

- **213 video frames from five groups against a 400-frame, fifteen-group target.** The causes are
  measured above: laboratories excluded, overlays painted or excluded, close-ups and empty spans
  abstained. The cohort is what the corpus honestly supplies.
- **One reviewer.** No independent second pass and no agreement measurement; boxes are visual
  estimates within roughly ten to twenty-five pixels at native resolution.
- **Reduced-scale inspection for 155 frames.** Only 75 were re-inspected at native 1:1. The two
  mask-seeded clips carry the largest residual risk, mitigated by the corrections the 1:1 pass
  forced and by the boxes being visibly tight in the drawn-box sheets.
- **A mirrored fill repeats texture; it does not reconstruct hidden pixels.** Where the band below a
  logo overlapped the animal's edge, the chosen band was shifted so it never reads the label.
- **Stills carry no sequence**, so they cannot contribute tracking or forecast coverage.
