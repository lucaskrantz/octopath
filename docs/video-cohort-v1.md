# Video cohort v1 and the long-form documentary route

`cohort-video-v1` is a frozen, training-only pool of 300 reviewed octopus frames from 24 scenes in
four long-form video sources. It is the answer to the footage constraint T-039 measured: the field
corpus could not supply fifteen independent recording groups, and survey footage carries too few
octopus minutes. Documentary episodes are curated, so they carry far more octopus per minute, but
they are edits rather than recordings. The cohort therefore treats each scene, not each episode, as
the quasi-recording-group.

[frozen cohort manifest](../tools/annotate/video-v1/verification/cohort.json) ·
[source review and scene classifications](../tools/annotate/video-v1/review.json) ·
[probe log](../tools/annotate/video-v1/verification/probe-log.json) ·
[duplicate audit](../tools/annotate/video-v1/verification/duplicate-audit.json) ·
[tool README](../tools/annotate/video-v1/README.md)

## What was admitted

| Source | URL | Frames | Scenes |
| --- | --- | ---: | ---: |
| `natgeo-social` (National Geographic) | <https://www.youtube.com/watch?v=p0RLERl3TmU> | 140 | 11 |
| `natgeo-inside-brain` (Nat Geo Animals) | <https://www.youtube.com/watch?v=ujH1VmhDQQQ> | 130 | 11 |
| `mbari-garden` (MBARI) | <https://www.youtube.com/watch?v=aZ1RrgtCa4E> | 15 | 1 |
| `noaa-nursery` (NOAA Ocean Exploration) | <https://www.youtube.com/watch?v=qdNIdMUxWyI> | 15 | 1 |

Nine sources were probed. The four admitted sources cleared the 300-frame, 20-scene, 3-source floor;
the five rejected or metadata-only probes are recorded with their reasons in the probe log. The
EVNautilus brooding aggregation is real field footage but its animals are too small to bound
confidently, and the Free Documentary source mixes squid and cuttlefish, the confusion class the
ticket specifically warns against. Neither was admitted.

## Why the scene is the recording group

Each source was cut with ffmpeg's `select='gt(scene,0.28)'` filter and every cut boundary is in
`review.json`: 741 scenes across the five segmented sources. Candidate scenes were inspected as
15-frame native-resolution contact sheets, with boundary frames checked as well as interiors. A
scene was admitted only when the octopus was confidently identified and its visible extent could be
boxed; a caption at the head of a cut, a presenter, a laboratory insert, an animation or a
reef-wide establishing shot was rejected. Non-admitted scenes are classified as
`real_underwater_field`, `laboratory_or_aquarium`, `presenter`, `animation_or_cgi`,
`overlay_contaminated` or `no_octopus` with a reason.

The two NatGeo episodes reuse an opening montage. The duplicate audit hash-scans every admitted
frame against every other cohort scene as well as against the benchmark, and the shared opening was
admitted from only one source. No two cohort scenes share a frame at the five-bit threshold.

## Overlays are painted out, not tolerated

The NatGeo sources carry a yellow channel logo at `[1720, 900, 1840, 1040]`; MBARI carries its bug
at `[1100, 0, 1280, 110]`. Both are painted with T-018's recorded rule: replace the rectangle with a
vertical mirror of the equal-sized background band beyond its fill edge. A frame whose label box
would intersect the painted rectangle is excluded rather than repaired. That removed the frame-
filling `natgeo-inside-brain` s296 close-up and one `s352` frame; no admitted box touches a painted
pixel.

## Duplicate and split audit

Every admitted painted frame was compared with every decoded field-v1 and field-v2 frame: 1,961
benchmark frames, 0 exact matches, 0 matches within five perceptual-hash bits, minimum distance 12
bits. Every cohort scene was compared with every other cohort scene: no pair within five bits. The
whole pool is `train`; no frame is assigned to a reserved benchmark and no scene crosses a split.

## Limits

The pool is a training pool, not a benchmark. Documentary provenance and continuity cannot be
established, so no frame here is evaluation material. One reviewer placed every box, with no
independent second pass; boxes are visual estimates, roughly 25 to 50 native pixels. Non-admitted
scenes were classified from a mid-scene census frame and candidate sheets, not frame by frame.
Extreme close-ups were admitted only where the visible extent stayed clear of the logo.

## Review coverage

Five of nine probes have scene records. Three compilations received metadata checks only,
and the mixed-cephalopod video received a preview only. None of those four contributed frames.
Of 741 classified scenes, 711 carry the broad `no_octopus` rejection code. This means the
reviewer could not confidently identify an animal in the samples. These scenes cannot serve
as verified empty intervals. [T-043](../tickets/T-043-complete-video-census.md) tracks the missing review.

## Reproduce

```bash
# Rebuild the 300-frame cohort and compare with the committed fingerprint
artifacts/venv/bin/python tools/annotate/video-v1/build.py \
  --media artifacts/scratch/media --output /tmp/cohort-video-v1

# Re-derive the benchmark and cross-scene duplicate audit
artifacts/venv/bin/python tools/annotate/video-v1/audit.py \
  --media artifacts/scratch/media \
  --benchmark-v1 /path/to/field-v1 --benchmark-v2 /path/to/field-v2
```

Two independent builds produced the same 605 files byte for byte and the same cohort fingerprint,
`1d6207ca…63d`. The prepared-dataset fingerprint is `80e20e90…545`.
