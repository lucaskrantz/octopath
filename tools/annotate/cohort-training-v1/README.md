# Training cohort v1

A frozen, versioned cohort of reviewed octopus detection frames from field recordings that the
frozen field-v1 recipe never saw. It exists because the recipe under test trains on 37 prepared
images from one pilot clip and scores 29.66% AP50 on the reserved test split, with the 278
bait-camera boxes at 11.93% ([final-test gates](../../../docs/field-test-gates.md)). This cohort is
the data half of that repair; fitting and measuring it is T-036.

| Item | Value |
| --- | --- |
| Cohort version | `cohort-training-v1` |
| Cohort fingerprint | `e1219a83d6d1180e548d15a32bdf6c4eb37f4657f2ebb0f51f714e09aafc1eca` |
| Prepared-dataset fingerprint | `cad63e4e13b53c4d2b1b7a5647ee823a1dd373c8b3cbb455ffb3509bff390d6b` |
| Split fingerprint | `091f0ad21363b86cad3d3dbe22c411b1f24053b9dd0ddda028329b1ec464fb8f` |
| Recording groups | 23 — 6 field video groups and 17 iNaturalist observation groups |
| Admitted positive frames | 204, one box each |
| Reviewed frames | 238 (204 positive, 24 abstentions, 10 negatives) |
| Camera composition | 2 video groups measure a static camera, 4 measure a moving one; 17 groups are single-frame stills |
| Sampling | 1.5 Hz, the field-v1 rate, per reviewed clip |

The machine-readable manifests are in `verification/`: [cohort.json](verification/cohort.json),
[rebuild.json](verification/rebuild.json), [duplicate-audit.json](verification/duplicate-audit.json),
[group-isolation.json](verification/group-isolation.json) and
[rights-audit.json](verification/rights-audit.json). The review itself, with the reviewer, the
sampling rule, every frame's decoded SHA-256 and every abstention, is
[training-cohort-v1-report.json](../evidence/training-cohort-v1-report.json).

## What is in it

| Recording group | Media | Measured camera | Prepared frames |
| --- | --- | --- | ---: |
| `commons-caribbean-dwarf-octopus-260622` | video | moving | 30 |
| `commons-atlantic-white-spotted-vember-2026` | video | moving | 18 |
| `commons-noaa-flapjack-octopus-seafloor` | video | stabilised | 23 |
| `figshare-1558261` | video | moving | 31 |
| `commons-noaa-new-octopus-speci-deep-waters` | video | static | 43 |
| `commons-noaa-very-deep-ghostli--moana-2016` | video | static | 42 |
| 17 `inat-*` observation groups | still | static (single frame) | 1 each |

The video groups are the ones that resemble the measured failure: a small camouflaged animal in a
burrow on rubble, a slow pan across reef, a parked ROV over sediment with a small subject at
distance, and a near-stationary quadrat camera on sand. The still observations add camera,
substrate and lighting variety from 17 independent observers, which is what the 1343 available
training-permitted observation groups offer most cheaply.

## How it is built

The review record is the only input. `build.py` copies the reviewed assets out of the acquired
corpus, writes one canonical label file and one agent-evidence file per asset, validates the
dataset with the project validator (including the T-003 agent-evidence gate), freezes an
all-`train` split, and exports at 1.5 Hz. It refuses to write the cohort unless the result equals
the committed manifest.

```bash
# Rebuild and compare with the committed manifest (refuses on any difference)
uv run --no-sync python tools/annotate/cohort-training-v1/build.py \
  --source data --output /tmp/cohort-training-v1

# Re-derive the rights, isolation and duplicate audits from the corpus and the field-v1 benchmark
uv run --no-sync python tools/annotate/cohort-training-v1/audit.py \
  --source data --benchmark /Users/lucas/PythonProjects/octopath-artifacts/field-v1
```

Two independent builds into separate roots produce the same cohort fingerprint and the same 501
files, byte for byte ([rebuild.json](verification/rebuild.json)).

## Review method

Every clip was first triaged on contact sheets at four spread timestamps, then reviewed at native
resolution with a 100-pixel coordinate grid. Boxes were placed on keyframes and propagated with
the pipeline's own camera estimator where the camera moves, or measured from a colour-extent mask
on the three pale- and red-bodied deep-sea clips, and every admitted frame was then inspected as
drawn on its own frame in a sheet covering the box plus margin. One box per confidently identified
octopus, covering its visible extent including arms, clipped at the frame edges. Abstain when the
identity or the visible extent is uncertain; frames with no octopus tissue are explicit negatives.
No detector, model output or existing label was consulted while placing a box.

## Duplicate audit

Every admitted frame was compared with every decoded frame of all six field-v1 benchmark clips
(429 frames): exact decoded-pixel SHA-256 matches 0, matches at the project's five-bit perceptual
threshold 0, and the minimum cross-split perceptual distance is 14 bits
(`figshare-1558261-beh-3313-supp-ary-video-2` frame 0 against `field-v1-mimic-reappearance` frame
26). The distribution is 4 frames at 14, 13 at 16, 34 at 18, 65 at 20, 53 at 22, 24 at 24 and 11
at 26 bits.

## Group isolation

No cohort recording group is one of the six frozen field-v1 groups, and none is the pilot group
`furvus-tci-ethogram-pilot`. The reserved set is read from
[the field-v1 benchmark manifest](../../field-v1/verification/benchmark.json) at build time, not
copied by hand, and `build.py` raises if a reviewed group appears in it. field-v2 has not landed in
this repository, so its reserved groups cannot be named yet; `audit.py` records
`field_v2_present: false` and re-reads any future `tools/annotate/field-v2` manifest.

## Limitations

- **204 frames against a 400-frame target.** The cohort reaches the group floor (23 groups) but not
  the frame target. The binding cost is review throughput: every frame is inspected at native
  resolution and boxed by hand, and the still observations that supply fifteen-plus independent
  groups each cost one review for one frame. The alternative on offer was padding with laboratory
  or aquarium footage, which the ticket forbids. The 204 frames are honest and the shortfall is
  measured, not estimated.
- **Six static-camera groups is met only by counting stills.** Two video groups measure a genuinely
  stationary camera (median inter-frame background displacement 0.087 px and 0.027 px per frame, at
  or below the pipeline's `static_motion_px` of 1.0 px). The other four video groups move. The
  corpus's remaining static-camera footage is laboratory, aquarium and tracking-tank material,
  which the ticket excludes. The 17 still groups have no camera motion by construction.
- **One reviewer.** As in the earlier review passes, there is no independent second pass and no
  agreement measurement. Boxes are visual estimates within roughly ten pixels at native
  resolution.
- **Three clips take box extents from a colour mask.** The pale-bodied and red-bodied deep-sea
  frames were initialised from a hue or brightness mask and then inspected as drawn. A frame whose
  box did not bound the animal would have been corrected or abstained, and one clip whose only
  framed window was an extreme close-up was dropped rather than padded.
- **Stills are single frames.** They carry no sequence, so they cannot contribute tracking or
  forecast coverage; they are detection training only.
- **Two thirds of the video frames come from NOAA deep-sea footage** that carries the same small
  burned-in expedition watermark as the field-v1 test clip, which is why it was admitted rather
  than rejected on overlay grounds.
