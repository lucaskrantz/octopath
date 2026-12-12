# Octopath field benchmark v2

Field benchmark v2 freezes five wild recording groups from the existing corpus on top of the
frozen recipe's original training asset. Two groups are development and three are reserved test.
It is a *new* reservation: field-v1's test split was scored by [T-027](../../../docs/field-test-gates.md) and
its forecast gate by [T-028](../../../docs/field-forecast-test-gates.md), so no honest held-out measurement is
left in field-v1.

The reserved split must be spent exactly once, under the rule in
[the benchmark doc](../../../docs/field-v2-benchmark.md). **No detector has been scored on the three
field-v2 test groups.**

[Source frame ranges and rejected candidates](plan.json) ·
[Frozen benchmark](verification/benchmark.json) · [Frozen split](verification/split.json) ·
[Validator output](verification/quality.json) ·
[Review record](../evidence/field-v2-review.json)

| Role | Excerpt | Source frames | Camera | Field conditions |
| --- | --- | --- | --- | --- |
| Development | `atlantic-walk` | 150–171 | `moving` | One white-spotted octopus crossing pale sand and shell rubble in blue natural light while the diver drifts left |
| Development | `blue-camouflage` | 780–795 | `moving` | One debris-covered octopus on bright sand, dark skin carrying shell and algal fragments, deep blue ambient light |
| Final test | `brooding-macro` | 1500–1511 | `static` | Fixed-camera macro of a brooding female: only her arm web and sucker crowns are separable behind a curtain of egg capsules, occluded and truncated on all 12 frames |
| Final test | `ledge-den` | 960–975 | `moving` | One giant Pacific octopus under a rock ledge in dark torch-lit water, blue-white banded arms and a reddish mantle |
| Final test | `den-macro` | 600–615 | `moving` | One mottled brown octopus in its den behind an out-of-focus pale ledge, large eye and mantle facing the camera, cut by the right frame edge |

| Partition | Recording groups | Frames | Reviewed boxes | Explicit negatives | Unresolved presence | Camera modes | Complete forecast windows |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Train (carried) | 1 | 725 | 725 | 0 | 0 | 1 `moving` | see field-v1 |
| Development | 2 | 38 | 38 | 0 | 0 | 2 `moving`, 0 `static` | 0 |
| Final test | 3 | 44 | 44 | 0 | 0 | 2 `moving`, 1 `static` | 0 |

The benchmark has 807 decoded frames, 82 of them newly reviewed here. The train partition is the
frozen recipe's original training asset, `furvus-eyebrow-01` in `furvus-tci-ethogram-pilot`,
carried byte-for-byte from [the reviewed pilot](../reviewed) with its labels and agent evidence,
exactly as field-v1 carries it. It is not new footage and it is not a candidate for the reserved
split.

**The one `static` group is not static-camera evidence.** `brooding-macro`'s whole track is occluded
and truncated (12 of 12 frames), its box covers 20.34%–23.59% of the frame (median 22.10%) and runs
to the bottom edge on every frame, so the split's static coverage rests on one wholly occluded and
truncated macro track and cannot support a static-camera conclusion; T-036 must not read it as one.
The [static group caveat](../../../docs/field-v2-benchmark.md) states the measured facts, and
`plan.json`'s `static_test_group_caveat` records the same conclusion in machine-readable form.

## Why these five groups

The deployment failure T-027 measured is a fixed-camera, low-light, camouflaged domain at small
object scale, with the bait camera at 11.93% AP50 against 77.80% for the deep-sea brooding clip.
field-v2's reserved groups are chosen for that domain, not for convenience:

- `brooding-macro` is the only recording group outside field-v1 that is both wild footage and
  classified `static` by the [camera-mode audit](../../../docs/camera-modes.md). It puts a fixed
  observer in the reserved split, but it does not put deployment-like static coverage there: all 12
  frames are occluded and truncated, so the group cannot support a static-camera conclusion (see
  [Limits of the measurement](#limits-of-the-measurement)).
- `ledge-den` is a small partly hidden animal under a ledge in torch light, which is the closest
  untrained analogue of the bait camera in this corpus: the visible extent is two sucker-bearing
  arms and a mantle behind rock, not a full silhouette.
- `den-macro` adds a second den scene in field light: the animal is boxable through its eye and
  mantle while the foreground ledge stays out of the box.
- `atlantic-walk` and `blue-camouflage` keep development label-reliable: single animals, clear
  visible extent, natural daylight, no burned-in overlay.

The corpus cannot do better than this, and the next section says why.

## What was rejected and why

`plan.json` records every rejected group with its reason. The static-camera pool is mostly
laboratory, and the wild pool has mostly been spent or trained on.

| Rejection | Groups | Reason |
| --- | ---: | --- |
| Laboratory, aquarium or market static footage | 17 | All 5 `figshare-5951*` stimulus tanks, 4 `figshare-2072*` mirror tanks, `figshare-23574264`, `figshare-29494452`, `figshare-8052482`, both `commons-plos-*` static tanks, `commons-octopus-in-aquarium`, `commons-arm-kinematics`, `commons-plos-0065074-suckers` (ultrasound, no free animal) |
| field-v1 groups | 6 | Four development groups and both reserved test groups are spent or already scored |
| Already trained on | 4 | `commons-caribbean-dwarf-octopus-260622`, `commons-noaa-flapjack-octopus-seafloor`, `commons-noaa-graneledone-boreo-ifica-flees` (T-017/T-018 hard clips), `figshare-1558261` (T-020 empty-interval negatives) |
| Burned-in overlays | 4 | `commons-noaa-graneledone-boreo-ca-seafloor`, `commons-noaa-new-octopus-speci-deep-waters`, `commons-noaa-very-deep-ghostli--moana-2016`, `figshare-4239260` (behaviour annotations) |
| Visible extent not separable | 2 | `commons-hairy-octopus` (inside a sponge), `commons-saltwater-state-park-octopus` (algae-covered tyre rim, diver hands) |

## Duplicates, disjointness and rights

The duplicate audit decodes every benchmark frame and compares exact pixel SHA-256 and a 64-bit
DCT perceptual hash within and across partitions. It records 807 frames, zero cross-split exact
matches and minimum cross-split perceptual distances of 16 (train/val), 18 (train/test) and 22
(val/test) bits against the five-bit rejection threshold. No perceptual hash was degenerate.

The freeze proves disjointness twice in `verification/benchmark.json`:

- Against field-v1: none of field-v1's seven recording groups (four development, two spent test,
  the carried training asset), source assets or source media SHA-256 values appears in field-v2.
- Against prior training, selection and calibration exports: the scan reads the twelve committed
  verification records that name cohort membership (empty-interval and hard-clip training arms,
  the matched-precision pool, checkpoint selection, the field-v1 benchmark and test scores, the
  inference demo) and finds no test recording group, asset ID or source SHA-256. A control run of
  the same check on `commons-caribbean-dwarf-octopus-260622`, which *is* in the hard-clip arms,
  fails as it should.

All five clips are `CC BY`/`CC BY-SA` Wikimedia Commons uploads by five different photographers
(`TropicLens`, `prilfish`, `Laura James`, `John`, `Ericsfr`), each its own recording group, and each
source carries `evaluation` in its permitted uses. field-v2's three test groups come from three
different uploaders, which is what the installer checks now that the whole untrained wild pool sits
inside one Commons source.

## Review and its limits

Single agent review at native resolution (`agent:claude-t034-reviewer`, prompt committed as
[review-prompt.txt](review-prompt.txt)): every excerpt frame was inspected as a full-frame
thumbnail in consecutive order for presence and continuity, and every box keyframe was read off a
one-to-one pixel crop with a labelled coordinate border. Boxes between keyframes are linear
interpolations, as in field-v1, and `reviews/<clip>.json` records the keyframes, the occlusion and
truncation flags, the challenge intervals and the adjudication note. Every judgement is
agent-signed, and `annotations/evidence/<asset>.json` in the frozen dataset stores the prompt, the
raw review response and the SHA-256 of every decoded frame, so an independent reviewer can
re-derive every judgement.

This benchmark has **no blind second reviewer**. field-v1 paired a first pass with a separate blind
session and recorded 151 reviewer disagreements across 429 frames. field-v2's pass is a single
agent session, so the manifest records `review_independence: single agent session; no blind second
reviewer`, no disagreement count exists, and the review record says so instead of reporting a zero.
A blind second pass before the reserved split is spent is the first proposed follow-up in
[T-034](../../../tickets/T-034-field-v2-benchmark.md).

## Limits of the measurement

- The reserved split is 44 frames and 44 boxes in 3 groups. It is a small held-out read and its
  AP50 has wide uncertainty; report it with per-group counts.
- The split contains no explicit negatives (`brooding-macro` is occluded or truncated throughout,
  `ledge-den` keeps the animal in frame), so the empty-frame false-positive rate stays a
  development-only measurement. The corpus's only untrained field empty intervals belong to
  `figshare-1558261`, which is in the T-020 training arms and therefore cannot enter a frozen
  split.
- Every subject is large in frame. The corpus's small-subject camouflage footage
  (`commons-caribbean-dwarf-octopus-260622`) is already in the T-017/T-018 training arms, so
  field-v2 cannot measure the small-object stratum that T-027 found at 0 of 28 matched boxes.
  A small-object read needs new footage.
- Excerpts are under one second, so no complete two-second forecast window exists and field-v2
  cannot score forecasts.
- `brooding-macro`'s boxes are large and truncated by design: the box fills 20.34%–23.59% of the
  frame (median 22.10%), reaches the bottom edge on all 12 frames and the left edge on one, and the
  track is occluded in all 12. That group therefore measures whether a large box lands on the lower
  half of a fixed-camera macro view on one animal, and **it cannot support a static-camera
  conclusion**: it has no empty frame, no deployment-scale subject, no unoccluded outline and no
  second static group, so T-036 must report its per-group AP as a fixed-camera presence read and
  must not cite it as static-camera or BRUV evidence
  ([static group caveat](../../../docs/field-v2-benchmark.md)).

## Reproduce

From the repository root, with the locked dependencies and the acquired corpus available:

```bash
uv run --no-sync python tools/annotate/field-v2/install.py \
  --source data --output /Users/lucas/PythonProjects/octopath-artifacts/field-v2
uv run --no-sync octopus data validate \
  --dataset /Users/lucas/PythonProjects/octopath-artifacts/field-v2 --require-splits
cmp /Users/lucas/PythonProjects/octopath-artifacts/field-v2/manifests/benchmark.json \
  tools/annotate/field-v2/verification/benchmark.json
cmp /Users/lucas/PythonProjects/octopath-artifacts/field-v2/manifests/split.json \
  tools/annotate/field-v2/verification/split.json
cmp /Users/lucas/PythonProjects/octopath-artifacts/field-v2/manifests/quality.json \
  tools/annotate/field-v2/verification/quality.json
```

The installer verifies the source media hashes, writes lossless excerpts of the recorded source
ranges, checks the excerpted pixels and relative presentation timestamps against the originals,
validates the canonical labels and their agent evidence, writes the configured development and
test assignments, runs the validator, exports detection and MOT data and refuses to finish if the
rebuilt manifest differs from the committed one. The installer's fingerprints identify this
benchmark version:

| Item | Value |
| --- | --- |
| Benchmark fingerprint | `5c286a00…b17f372` |
| Split fingerprint | `2438d2eb…764c9c2` |
| Prepared-label fingerprint | `4f697064…f45d400` |
| First-detector split fingerprint (carried) | `9ba6477f…25043efb6` |

Use a fresh destination for each rebuild; the installer refuses an existing directory.
