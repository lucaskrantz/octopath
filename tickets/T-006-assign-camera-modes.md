# T-006 — Assign a camera mode to every acquired video

**Status:** open
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/dataset.md — gathered corpus
**Done when:** every video asset in `data/manifests/media.json` records `static`, `moving` or `stabilised` instead of `unknown`, the decision for each clip is recorded with the evidence used (sampled frames, or the source's own description), `docs/dataset.md` says how the call was made, and `data/manifests/quality.json` reports zero errors.
**Verify:** `uv run --no-sync octopus data validate --dataset data --pre-split` exits 0 and `uv run --no-sync python -c "import json; rows=[a for a in json.load(open('data/manifests/media.json'))['media'] if a['media_type']=='video']; print(len(rows), [a['asset_id'] for a in rows if a['camera_mode']=='unknown'])"` prints 73 videos and an empty list.
**Depends on:** none
**Reviewed:** 2026-12-08 — confirm. The pilot measures box propagation on seven clips and leaves camera-mode assignment outstanding.

## Context

All 1,673 acquired assets record `camera_mode: unknown`, and the tracking milestone's camera policy
needs a real value. This is metadata work on footage that is already acquired: no download, no model,
no annotation. It is cheap, it is independent of the annotation route, and it is currently the only
corpus gap that nothing else is waiting on.

The calls are not all obvious - diver footage that pans with the animal is `moving`, a tripod shot of a
den is `static`, and the NOAA ROV footage is `moving` even when it hovers. Where the evidence does not
settle it, record the reasoning for the choice rather than leaving `unknown`, and note the clip in the
ticket if a later reviewer should revisit it.
