# Octopath field benchmark v1

The benchmark freezes six wild underwater excerpts with their original resolution, every decoded
frame, and their relative presentation timestamps. It assigns four recording groups to
development (`val`) and two to final test. The first detector's Furvus training asset and its
existing label and review evidence are carried into this separate dataset root. The reef-exit
recording already served as validation for the first detector split. Keep final-test recordings
out of training, prompt tuning, threshold selection and calibration.

[Source frame ranges and hashes](plan.json) · [Frozen benchmark](verification/benchmark.json) ·
[Dataset validator output](verification/quality.json)

| Role | Excerpt | Field conditions |
| --- | --- | --- |
| Development | `reef-exit` | Fixed reef view, arm motion, a swim out of frame and empty reef after the last visible arm tip |
| Development | `observatory-kelp` | Fixed observatory camera, empty sand and kelp, partial obstruction behind the housing and kelp, and tissue becoming visible as the octopus emerges |
| Development | `red-sea-camouflage` | Handheld Red Sea reef footage, low-contrast arms below coral, and a crossing fish |
| Development | `mimic-reappearance` | One banded octopus leaves the upper image edge while the camera sweeps, then reappears in the same take |
| Final test | `brooding-aggregation` | Five clearly distinct brooding octopuses, partial edge views, and an unresolved identity for a sixth sucker-bearing fragment |
| Final test | `bait-camera` | Two partly overlapping camouflaged octopuses moving across the seafloor under a fixed bait camera |

| Partition | Recording groups | Frames | Frames with reviewed boxes | Negative frames | Unresolved presence | Review disagreements | Complete moving forecast windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 4 | 257 | 208 | 44 | 5 | 12 | 6 |
| Final test | 2 | 172 | 172 | 0 | 0 | 139 | 8 |

The benchmark has 429 reviewed frames in total. The 139 test disagreements are box-extent
differences in the bait-camera excerpt. Both reviewers found the same two individuals throughout.

## Reproduce

From the repository root, with the locked dependencies and acquired corpus available, run:

```bash
uv run --no-sync python tools/annotate/field-v1/install.py \
  --source data --output data/field-v1
uv run --no-sync octopus data validate --dataset data/field-v1 --require-splits
cmp data/field-v1/manifests/benchmark.json tools/annotate/field-v1/verification/benchmark.json
cmp data/field-v1/manifests/split.json tools/annotate/field-v1/verification/split.json
cmp data/field-v1/manifests/quality.json tools/annotate/field-v1/verification/quality.json
```

The installer verifies the original media hashes, checks lossless excerpt pixels and PTS against
the originals, validates the canonical labels and their agent evidence, and writes the configured
development and test assignments. It also checks SHA-256 for every decoded frame across the
training, development and test partitions, in addition to the generic validator's media and group
checks. Recording provenance remains in the source manifest. Use a fresh destination for each
rebuild. The installer writes detection and MOT exports, including the first detector's training
footage, from the frozen assignment. Its dataset and split fingerprints identify this benchmark
version.

The bait-camera source has no publisher-stated license in the acquisition manifest. Its entry
records the operator's prior approval for local annotation and evaluation. The repository records
the annotations, hashes and source references. The installer reads the acquired originals locally.

## Review and agreement

Codex inspected the indexed, unoverlaid frames and recorded the first visible bounds, identities,
and presence judgments. The reef review also checked the earlier T-005 labels against the excerpt.
A separate Codex session reviewed every frame using the source footage, without access to the first
pass or model output. It checked higher-resolution crops at hard transitions. The adjudicator saw
brief summaries for the two final-test excerpts before writing its first-pass coordinates. The
independent reviewer remained blind to those coordinates.

- [First pass](primary) and [independent pass](independent) store the original review judgments in
  source frame numbers. The former uses coordinates normalized to 0–1000, and the latter uses source
  pixels.
- [Adjudication](reviews) records the final visible-extent boxes and challenge ranges. It resolves
  matching track identities in corresponding track order. The report counts a frame as a reviewer
  disagreement when the reviewers differ on presence or instance count, or when any corresponding
  box has IoU below 0.50. Fine contour and occlusion judgments appear in the review records.
- Between adjacent keyframes, the installer interpolates box edges after both reviews inspect the
  interval. Every source frame has a presence judgment. Frames with unresolved presence are
  explicit in the sidecar and outside the canonical reviewed ranges so they contribute no negative
  targets. The ROV fragment has an identity-ambiguous box. The disputed connecting arm in the bait
  footage is documented with both animal identities retained.

The forecast counts use the existing oracle history and target builder and its default 5 Hz,
two-second configuration. A complete window has all ten future target points. Camera and motion
counts are descriptive for these recordings. The first test partition has two groups and supplies
only positive frames. Its complete forecast windows come from the bait-camera excerpt. The observatory records
partial physical occlusion. The mimic clip records complete loss from the field of view and
reappearance. Exact frame hashing detects decoded duplicates. Recording provenance and visual
review establish which sources may share footage.
