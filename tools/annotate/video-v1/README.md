# Video cohort v1

`cohort-video-v1` is a frozen training-only pool of 300 reviewed octopus frames from 24 scenes in
four long-form video sources. It exists because the field corpus could not supply enough
independent recording groups and because long-form documentary footage carries far more octopus per
minute than survey or stock footage. The source review and every scene classification are in
[review.json](review.json); the frozen manifest is
[verification/cohort.json](verification/cohort.json).

| Item | Value |
| --- | --- |
| Cohort version | `cohort-video-v1` |
| Cohort fingerprint | `1d6207ca54937510ac0bf26700dd85ea3b2a0fca6550653be3cf818e0cfcf63d` |
| Prepared-dataset fingerprint | `80e20e900c049d3d8f710a6677e9a929c54021c3ab25b30d5bb80b6bd28a8545` |
| Sources with admitted frames | 4 |
| Distinct scenes | 24 |
| Admitted frames | 300, one box each |
| Split | `train` only |
| Overlay handling | NatGeo bug and MBARI bug painted out with T-018's rule |
| Duplicate audit | 0 exact and 0 near matches against 1,961 decoded field-v1 + field-v2 frames; minimum distance 12 bits; no cross-scene near duplicates |

## Sources

| Source | URL | Uploader | Duration | Admitted |
| --- | --- | --- | ---: | ---: |
| `natgeo-social` | <https://www.youtube.com/watch?v=p0RLERl3TmU> | National Geographic | 43:04 | 140 frames / 11 scenes |
| `natgeo-inside-brain` | <https://www.youtube.com/watch?v=ujH1VmhDQQQ> | Nat Geo Animals | 42:30 | 130 frames / 11 scenes |
| `mbari-garden` | <https://www.youtube.com/watch?v=aZ1RrgtCa4E> | MBARI | 10:01 | 15 frames / 1 scene |
| `noaa-nursery` | <https://www.youtube.com/watch?v=qdNIdMUxWyI> | NOAA Ocean Exploration | 1:40 | 15 frames / 1 scene |

Nine sources were probed in total. [verification/probe-log.json](verification/probe-log.json) records
the four admitted plus the five rejected or metadata-only probes, with the reason each was not
carried further. `RHR70lVy79Y` (EVNautilus) is real field footage but its wide brooding aggregation
leaves individual animals too small to bound confidently; `sAYkjkHNCAU` mixes squid and cuttlefish,
the confusion class the ticket warns about. The remaining three were metadata probes of long
compilations that would not add a new scene identity.

## Per-scene counts

| Source | Scene | Frames | Boxes |
| --- | --- | ---: | ---: |
| `mbari-garden` | s000 | 15 | 15 |
| `natgeo-inside-brain` | s041 | 12 | 12 |
| `natgeo-inside-brain` | s042 | 15 | 15 |
| `natgeo-inside-brain` | s044 | 5 | 5 |
| `natgeo-inside-brain` | s188 | 9 | 9 |
| `natgeo-inside-brain` | s237 | 15 | 15 |
| `natgeo-inside-brain` | s246 | 9 | 9 |
| `natgeo-inside-brain` | s252 | 9 | 9 |
| `natgeo-inside-brain` | s264 | 15 | 15 |
| `natgeo-inside-brain` | s268 | 15 | 15 |
| `natgeo-inside-brain` | s307 | 15 | 15 |
| `natgeo-inside-brain` | s352 | 11 | 11 |
| `natgeo-social` | s009 | 11 | 11 |
| `natgeo-social` | s039 | 15 | 15 |
| `natgeo-social` | s082 | 15 | 15 |
| `natgeo-social` | s123 | 15 | 15 |
| `natgeo-social` | s127 | 11 | 11 |
| `natgeo-social` | s130 | 5 | 5 |
| `natgeo-social` | s165 | 15 | 15 |
| `natgeo-social` | s186 | 8 | 8 |
| `natgeo-social` | s200 | 15 | 15 |
| `natgeo-social` | s216 | 15 | 15 |
| `natgeo-social` | s308 | 15 | 15 |
| `noaa-nursery` | s006 | 15 | 15 |

## Method

**Segmentation.** Each source was cut with ffmpeg's `select='gt(scene,0.28)'` scene filter, and the
cut list was turned into half-open scenes. The review record keeps every boundary and every
classification: 339 scenes for `natgeo-social`, 381 for `natgeo-inside-brain`, 4 for
`evn-brooding`, 16 for `noaa-nursery` and 1 for `mbari-garden`, 741 in total. Candidate scenes were
then inspected as 15-frame contact sheets at native resolution; boundaries were checked as well as
interiors so a caption or title card at the head of a cut was not boxed.

**Classification.** Every scene carries one of `real_underwater_field`, `laboratory_or_aquarium`,
`presenter`, `animation_or_cgi`, `overlay_contaminated` or `no_octopus`, with a reason. Rejected
scenes are classified from the mid-scene census frame and the candidate sheets; they are not
claimed to have been reviewed frame by frame. Admitted scenes are the 24 listed above.

**Boxes.** A keyframe box was placed by eye at native resolution and interpolated linearly between
keyframes; the result was rendered on a drawn contact sheet and checked again. All boxes are
visual estimates, roughly 25 to 50 native pixels, and every frame has exactly one box. A frame was
excluded rather than boxed when the animal's extent was not bounded or when the label would have
crossed the burned-in logo.

**Overlays.** The two NatGeo sources carry a yellow National Geographic logo at
`[1720, 900, 1840, 1040]`; the MBARI source carries its bug at `[1100, 0, 1280, 110]`. Each
rectangle is replaced by a vertical mirror of the equal-sized band beyond its fill edge, exactly
T-018's rule, before export. One NatGeo close-up scene (`natgeo-inside-brain` s296) was excluded
because any label box for the frame-filling animal intersects the logo; painting there would erase
labelled pixels. `natgeo-inside-brain` s352 sample 11 was excluded for the same reason.

**Duplicate audit.** Every admitted painted frame was hashed with the project's 64-bit DCT
perceptual hash and compared with every decoded field-v1 and field-v2 frame, and every cohort scene
was compared with every other cohort scene. There are 0 exact matches and 0 matches within five bits
against the 1,961 benchmark frames; the minimum distance is 12 bits. No two cohort scenes share a
frame at five bits. The two NatGeo episodes reuse an opening montage; the shared opening scenes were
not admitted from both sources, so no stock scene is counted twice.

## Review coverage

Five of nine probes have scene records. Three compilations received metadata checks only,
and the mixed-cephalopod video received a preview only. None of those four contributed frames.
Of 741 classified scenes, 711 carry the broad `no_octopus` rejection code. This means the
reviewer could not confidently identify an animal in the samples. These scenes cannot serve
as verified empty intervals. [T-043](../../../tickets/T-043-complete-video-census.md) tracks the missing review.

## Reproduce

The media is not committed. Put the five segmented files (including the rejected EVNautilus clip) in a directory and pass it with
`--media`; their SHA-256 values are in `review.json` and are checked before a frame is exported.

```bash
# Rebuild into a fresh directory and compare with the committed manifest
artifacts/venv/bin/python tools/annotate/video-v1/build.py \
  --media artifacts/scratch/media --output /tmp/cohort-video-v1

# Re-derive the benchmark and cross-scene duplicate audit
artifacts/venv/bin/python tools/annotate/video-v1/audit.py \
  --media artifacts/scratch/media \
  --benchmark-v1 /path/to/field-v1 --benchmark-v2 /path/to/field-v2
```

`build.py` re-decodes every admitted frame from the source media, verifies its decoded SHA-256
against `review.json`, paints the recorded overlays, writes JPEG images and YOLO labels, and fails
unless the result reproduces the committed manifest. Two independent builds into fresh directories
produce the same 605 files byte for byte and the same fingerprint.

## Limits

This is a training pool, not a benchmark. Documentary scenes have unknown provenance and no
continuous recording group, so no frame here is assigned to a reserved evaluation split. The pool
has one reviewer and no independent second pass; the boxes are visual estimates. The non-admitted
scene classifications are a census-level audit, not a frame-by-frame rejection record. Extreme
close-ups (the `natgeo-inside-brain` s268/s296 material) are included only where the visible extent
can be boxed without the logo; s296 is excluded.
