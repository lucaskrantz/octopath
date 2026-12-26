# Verify and export a harvest

Use `octopus harvest export` after [keyframe review](keyframe-annotation.md).
This offline step reads source media, extractions and reviewed decisions.
It leaves the queue, raw answers and benchmark directories unchanged.

```bash
uv run --no-sync python -c 'from octopus.datasets.harvest_export import Plan; import json; print(json.dumps(Plan.model_json_schema(), indent=2))' > plan.schema.json
uv run --no-sync octopus harvest export --plan plan.json --output artifacts/harvest-v1
```

The [fixture](../tests/unit/test_harvest_export.py) builds a complete plan.
Use a fresh output directory for each build. Failed verification discards
the staging directory. Relative input paths resolve from the plan's directory.
Keep the plan private with the source paths and review evidence.

## Prepare a version 1 plan

Set `version` to 1. Supply both lists below. List order determines clip IDs
and the fingerprint.

- **reserved** lists every dataset to protect. For each, provide `root` and
  `media_sha256`, the file hash of `manifests/media.json`. Include field-v1
  and field-v2 for the documentary pilot. The exporter checks every registered
  file and decodes all frames across all splits. No model runs. The caller
  must inventory all reservations, since a local build cannot discover
  unlisted datasets.
- **admissions** contains one entry per selected extraction or window.
  Supply the original video path in `media`, extraction directory in `folder`,
  and the published `map_sha256`. Include the [Source](../src/octopus/datasets/manifest.py)
  record with one matching video asset, original file SHA-256, attribution,
  recording group, annotation rights and rights for the chosen `split`.
  Use `train` when recording independence is unknown. Both `val` and `test`
  require `independence_evidence`. A group cannot span splits or overlap a
  reservation.

Each admission needs an independent `inspector`, a written `inspection`
of the full interval including any propagation conflicts, a `graphics_present`
judgment and the list of `exclusions` from selection. The inspector must confirm
the identity after any endpoint correction. Split the selection around unresolved
cuts, fades, graphics or uncertainty. Mark a window `one_visible_track` only
when every native frame has one visible individual with the same identity.
Choose an interior source frame as `origin`. For individual positives,
multiple animals or verified empty frames use `detection_only` with a null
origin. These are the two allowed `continuity` values.

For each selected source frame, generate its native packet with
[packet_for](../src/octopus/annotation/extract.py). Record the following
in `pairs` in strictly increasing order.

1. Copy the source `frame` and SHA-256 of request.json in `request_sha256`.
   Preserve both blind decisions as `a` and `b`, each with `reviewer` and
   the raw JSON string in `response`. Every adjusted box must pass the same
   review. A propagation file cannot substitute for either response.
2. The inspector records `chosen` (a or b) and a per-frame `inspection`.
   If the [comparison](../src/octopus/annotation/worker.py) calls for refinement
   or adjudication, add `adjudication` with the inspector's reviewer ID and
   raw response. It must agree with the chosen answer, including IoU ≥0.85
   for boxes. Otherwise review again. Any abstention or overlap with a
   graphic disqualifies the pair. Only a verified negative yields no boxes.
   The exporter checks distinct IDs and replays packet hashes. The operator
   is responsible for authentic identities and blind delivery.

## Read the export

`manifest.json` binds the split map and six file hashes. `plan.json` retains
the reviews and rights. Join the three task indices to `catalog.json` by
one-based clip ID and original source frame. Its map preserves source and
clip PTS, rational time bases and hashes. Frame rows include the native
annotations, PNG path, PNG checksum and pixel hashes. The final hash in
each list describes the exported pixels. A declared graphic is replaced
with the mirrored band above it. Exclude samples if that band crosses a
box from either reviewer or the adjudicator, another graphic or the frame edge.

| Index | Selection |
| --- | --- |
| detection.json | Within each clip and verdict, keep samples at least 0.5 s apart and more than six perceptual bits from previous selections. |
| tracking.json | Every contiguous reviewed source frame in the window. Track ID 1 is local to the clip. |
| forecast.json | History through the origin and separate, strictly later future frames. Read targets from the future boxes. Never feed those frames to the model. |

Temporal export replays the source prefix to check abrupt cuts and fades,
including darkness that started before extraction. It can be slow on late
windows. These exports provide reviewed samples for downstream preparation.
They do not assign forecasting eligibility or train a model.

`duplicates.json` counts reservation and admission frames. Any exact pixel
repeat among admissions or against reservations fails. Native and painted
frames also undergo a 64-bit DCT hash comparison at Hamming distance ≤6
across admissions and against reservations. Close neighbors within one
admission can remain for temporal tasks. A match aborts publication for
inspection. The check cannot rule out every crop or re-edit.

## Verification on Apple silicon

Run `uv run --no-sync pytest -s tests/unit/test_harvest_export.py -m 'not real'`.
Two fresh builds of the six-frame fixture matched byte for byte, including
the PNGs. The tests also exercise disagreement, abstention, missing evidence,
split leakage, graphic collisions, altered reservations and duplicate footage.
The December 26 review fix adds three regressions for a donor crossing only
reviewer A's, reviewer B's or the adjudicator's box. All three failed before
the fix and now reject the export. Both builds retain the fingerprints below.

| Artifact | Fingerprint or file SHA-256 |
| --- | --- |
| Build | `4719ad431cf45074b2bf19e36b059edc2832c63fdced065583e4e61c73f9690f` |
| Detection | `47c75e65149930ceeaf5f129fb2c24c878bfcb205121617d32debfb04ede8e98` |
| Tracking | `014e2b88a27d58b18826d7a151cd74818ed247d79876f29c609dc6224c8a5eae` |
| Forecast | `070e224761892e32ed10f32660d8e0f807fce9e8933bc7e9fb3613ea5b56d0ce` |

With `OCTOPUS_FIELD_ROOT` pointing to the parent of field-v1 and field-v2,
run `uv run --no-sync pytest -s tests/unit/test_harvest_export.py -m real`.
The same synthetic admission passed against 1,961 decoded reservation frames,
counting shared media in each dataset. No benchmark was scored. This verifies
the admission path. Documentary yield remains for [T-052](../tickets/T-052-documentary-pilot.md).
