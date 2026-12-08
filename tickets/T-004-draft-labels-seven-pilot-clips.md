# T-004 — Write draft labels for the seven pilot clips

**Status:** done
**Claimed:** 2026-12-08
**Completed:** 2026-12-08
**Evidence:** The [seven canonical drafts](../tools/annotate/drafts/labels) contain 78 positive frames and three explicit negatives. Three uncertain frames remain outside the ranges. The [agent evidence](../tools/annotate/drafts/evidence) matches the source videos and frozen frames. Import returned seven labels, the manifest check printed `7 {'draft'}`, and pre-split validation reported seven `unassigned:video:draft` assets and zero errors over all 1,673 assets. `make check` passed 26 tests.
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/annotation-automation.md — direct visual review for draft labels
**Done when:** the three `furvus` ethogram clips and the four `commons-kora27-red-sea` clips have canonical label files in `data/annotations/canonical/`, `data/manifests/media.json` records them as `annotation_status: draft`, each label carries track IDs through the clip plus explicit negative frames where no octopus is visible, and every frame the route did not actually look at is left outside the label rather than guessed. Nothing in the dataset is marked `reviewed`, and `data/manifests/quality.json` reports zero errors.
**Verify:** `uv run --no-sync octopus data validate --dataset data --pre-split` exits 0 and its report counts seven `unassigned:video:draft` assets; `uv run --no-sync python -c "import json; rows=[a for a in json.load(open('data/manifests/media.json'))['media'] if a['asset_id'].startswith(('furvus','krake'))]; print(len(rows), {a['annotation_status'] for a in rows})"` prints seven assets, all `draft`.
**Depends on:** T-002
**Reviewed:** 2026-12-08 — amended. The measured hybrid missed the boundary agreement requirement.

## Context

This is the first ticket that produces labels. Use direct visual review on frames selected for the
draft. Record boxes where the octopus is visible and explicit negatives where it is absent. Leave
uncertain and uninspected frames outside the label. The canonical JSON must pass import and
validation before expanding to more clips.

Keep these labels in `draft` status. T-005 covers exhaustive review and records the reviewed ranges
required to promote a label.

The 490-second `figshare-20341842` clip and the long NOAA dives are deliberately out of this cohort;
they should follow once the route has held up on seven clips, including the one clip
(`krake-...-dscf1592`) whose sampled frame 1833 is a genuine negative the detector boxed anyway.

## Related ticket review

- T-005 **Reviewed:** 2026-12-08 — amended to use the sparse drafts as starting points for exhaustive review.
- T-007 **Reviewed:** 2026-12-08 — confirm. Its still-image sample covers a separate cohort.
