# T-006 — Assign a camera mode to every acquired video

**Status:** done
**Claimed:** 2026-12-08
**Completed:** 2026-12-08
**Evidence:** The [per-clip review](../docs/camera-modes.md) records 30 static and 43 moving videos. Acquisition backfilled the existing media manifest without downloading any files. The ticket's manifest check printed `73 []`. Pre-split validation exited 0 with zero errors over all 1,673 assets in `data/manifests/quality.json`. `make check` passed 26 tests.
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/dataset.md — gathered corpus
**Done when:** every video asset in `data/manifests/media.json` records `static`, `moving` or `stabilised` instead of `unknown`, the decision for each clip is recorded with the evidence used (sampled frames, or the source's own description), `docs/dataset.md` says how the call was made, and `data/manifests/quality.json` reports zero errors.
**Verify:** `uv run --no-sync octopus data validate --dataset data --pre-split` exits 0 and `uv run --no-sync python -c "import json; rows=[a for a in json.load(open('data/manifests/media.json'))['media'] if a['media_type']=='video']; print(len(rows), [a['asset_id'] for a in rows if a['camera_mode']=='unknown'])"` prints 73 videos and an empty list.
**Depends on:** none
**Reviewed:** 2026-12-08 — confirm. The pilot measures box propagation on seven clips and leaves camera-mode assignment outstanding.

## Context

At claim time all 1,673 acquired assets recorded `camera_mode: unknown`. The tracking milestone's
camera policy needs a mode for each video. The footage is already acquired, and this work is
independent of the annotation route.

The calls are not all obvious - diver footage that pans with the animal is `moving`, a tripod shot of a
den is `static`, and the NOAA ROV footage is `moving` even when it hovers. Where the evidence does not
settle it, record the reasoning for the choice rather than leaving `unknown`, and note the clip in the
ticket if a later reviewer should revisit it.

## Follow-up review

- Revisit `figshare-9209522-tmos-a-1645633-sm0260` if setup records identify the camera mount.
  The featureless field gives too few landmarks to confirm a static view.
- Revisit `eggs-of-giant-pacific-octopus` if subtle camera drift matters. The visible egg
  clusters hold their position, but the arm repeatedly obscures the background.

## Related tickets

- T-002 **Reviewed:** 2026-12-08 — confirm. Its pilot comparison is independent of the camera-mode metadata.
- T-004 **Reviewed:** 2026-12-08 — confirm. The seven pilot clips have modes and still need draft labels.
- T-005 **Reviewed:** 2026-12-08 — confirm. Exhaustive label review still gates the split.
- T-007 **Reviewed:** 2026-12-08 — confirm. The camera-mode assignments apply to videos. The stills decision remains open.
