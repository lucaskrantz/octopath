# T-001 — Review and import annotations for the three pilot clips

**Status:** superseded
**Superseded by:** T-005
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/status.md — M1 pilot review queue
**Done when:** `data/manifests/media.json` lists all three pilot assets as `reviewed` in the same recording group, each has canonical annotations with exhaustive reviewer-approved frame ranges, and `data/manifests/quality.json` reports zero errors.
**Verify:** Run `uv run --no-sync octopus data import --input data/annotations/incoming --dataset data` and `uv run --no-sync octopus data validate --dataset data --pre-split`. Confirm both exit successfully and the report counts three `unassigned:video:reviewed` assets for the pilot dataset.
**Depends on:** none

## Context

Annotate `furvus-bipedal-04`, `furvus-eyebrow-01`, and `furvus-trumpetfish-06` in an authorized CVAT instance using the [annotation protocol](../docs/annotation.md). Export each clip's XML and `.review.json` sidecar with the actual decoded frame ranges. Review the interpolated boxes and negative intervals before importing.

The pilot clips belong to `furvus-tci-ethogram-pilot`. Keep their validation pre-split while the project acquires and reviews additional independent groups. Record the reviewed asset IDs and validation report location as ticket evidence, and keep source media in the local dataset directory.
