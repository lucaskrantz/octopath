# T-004 — Write draft labels for the seven pilot clips

**Status:** open
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/annotation-automation.md — hybrid route, then draft labels
**Done when:** the three `furvus` ethogram clips and the four `commons-kora27-red-sea` clips have canonical label files in `data/annotations/canonical/`, `data/manifests/media.json` records them as `annotation_status: draft`, each label carries track IDs through the clip plus explicit negative frames where no octopus is visible, and every frame the route did not actually look at is left outside the label rather than guessed. Nothing in the dataset is marked `reviewed`, and `data/manifests/quality.json` reports zero errors.
**Verify:** `uv run --no-sync octopus data validate --dataset data --pre-split` exits 0 and its report counts seven `unassigned:video:draft` assets; `uv run --no-sync python -c "import json; rows=[a for a in json.load(open('data/manifests/media.json'))['media'] if a['asset_id'].startswith(('furvus','krake'))]; print(len(rows), {a['annotation_status'] for a in rows})"` prints seven assets, all `draft`.
**Depends on:** T-002

## Context

This is the first ticket that produces labels. It exists to prove the whole path on a small, already
measured cohort before anything is scaled: route output becomes canonical JSON, the importer accepts it,
validation decodes every frame of every asset and still exits 0.

Draft is the correct status here, not reviewed: the route has been measured against itself, not against
independent labels, and `octopus data import` downgrades a label to draft anyway unless it is
exhaustive with reviewed ranges. Do not fabricate those fields to promote the result - T-005 is the
ticket that earns `reviewed`.

The 490-second `figshare-20341842` clip and the long NOAA dives are deliberately out of this cohort;
they should follow once the route has held up on seven clips, including the one clip
(`krake-...-dscf1592`) whose sampled frame 1833 is a genuine negative the detector boxed anyway.
