# T-041 — Harvest downloadable video sources into a scene-audited training pool

**Status:** done
**Claimed:** 2026-12-12
**Completed:** 2026-12-12
**Evidence:** The frame target was met. Scene classification covers five of nine probes, leaving four to [T-043](T-043-complete-video-census.md). On 2026-12-14 two fresh dev builds matched across 605 files and the regenerated duplicate audit matched byte for byte. After integrating T-042, `make check` passed 96 tests with one deselected and `tickets check --topic` validated 44 tickets. The frozen [cohort-video-v1 manifest](../tools/annotate/video-v1/verification/cohort.json) holds **300 admitted frames, one box each, from 24 distinct scenes in 4 distinct sources** (11 NatGeo Social Life scenes, 11 Inside the Brain of an Octopus scenes, 1 MBARI Octopus Garden scene and 1 NOAA nursery scene); cohort fingerprint `1d6207ca54937510ac0bf26700dd85ea3b2a0fca6550653be3cf818e0cfcf63d`, prepared-dataset fingerprint `80e20e900c049d3d8f710a6677e9a929c54021c3ab25b30d5bb80b6bd28a8545`. The [review record](../tools/annotate/video-v1/review.json) carries all 741 segmented scenes with classification and reason, the cut boundaries and every admitted frame's timestamp, decoded SHA-256 and box; the [probe log](../tools/annotate/video-v1/verification/probe-log.json) records all nine probed sources (four admitted, five rejected or metadata-only) with URL, title, duration, uploader and probe result. The NatGeo channel logo and MBARI bug are painted out with T-018's mirrored-band rule; a frame whose box would cross a painted rectangle is excluded. Two independent builds into fresh directories produced the same 605 files byte for byte and the same fingerprint. The [duplicate audit](../tools/annotate/video-v1/verification/duplicate-audit.json) compares every admitted painted frame against all 1,961 decoded field-v1 and field-v2 frames and every cohort scene against every other: 0 exact matches, 0 matches within five perceptual-hash bits, minimum distance 12 bits, no cross-scene near duplicates. The pool is `train` only, so no scene or frame crosses a split and no documentary frame enters a reserved benchmark. `make check` passed (87 tests, 1 deselected) and `tickets check --topic` reported 41 valid tickets. Full method and limits are in the [cohort report](../docs/video-cohort-v1.md).
**Follow-up:** None filed. The pool meets the floor and is frozen for a later fitting ticket; the worker instructions for this ticket forbid creating follow-up ticket files. A future fitting ticket should use this training-only pool without adding any of its frames to a reserved benchmark.
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A scene-segmented, overlay-audited catalogue of downloadable video sources is frozen: every probed source has a per-scene classification with its reason, at least 300 admitted positive frames come from at least 20 distinct scenes drawn from at least 3 distinct sources, no scene appears in more than one split, and the cohort rebuilds byte for byte with its fingerprint, per-scene counts and duplicate audit.
**Verify:** Record each source's URL, title, duration, uploader and probe result; the scene segmentation method and cut boundaries; every scene's classification (real underwater field footage / laboratory or aquarium / presenter / animation or CGI / overlay-contaminated / no octopus) with its reason; per-scene admitted frame and box counts; the frozen cohort fingerprint and a byte-identical rebuild; a perceptual-hash duplicate audit against every decoded field-v1 and field-v2 frame and across cohort scenes; and proof that no scene, and no frame, crosses splits.
**Depends on:** T-035
**Reviewed:** 2026-12-14 — confirmed the training pool and recorded incomplete catalogue coverage. T-036 stays paused with field-v2 reserved under the [T-042 decision](T-042-measure-bruv-cohort.md). Its [development comparison](https://github.com/lucaskrantz/octopath/commit/2f98cee) lost 6.51 AP50 points. T-039 is closed on independent deployments, which documentary edits cannot supply. T-026 still needs verified empty intervals. T-042 measured BRUV footage only. [T-043](T-043-complete-video-census.md) covers the four unsegmented probes and rejection audit. [T-044](T-044-measure-video-cohort.md) tests whether the new pool helps on development data. Previous review 2026-12-11 — new ticket. T-039 exhausted the domain-matched acquisition it could reach: 4 usable clips of 21, 160 frames from 8 deployments. Long-form underwater video is plentiful and, under the operator's blanket authorization, in scope.

## Context

The measured constraint is footage, not effort: T-033 and T-035 both showed this corpus teaches
laboratory octopuses while deployment is a fixed camera watching a seabed, and T-039 found only four
of twenty-one BRUV clips carried a separable octopus. Long-form video — documentary episodes,
institution channels, expedition live streams — contains far more underwater octopus footage per
source, and the operator has authorized use of any content regardless of licence.

Two example sources the operator supplied, both downloadable and both real octopus content:
`https://www.youtube.com/watch?v=p0RLERl3TmU` (National Geographic, 43:05, 4K) and
`https://www.youtube.com/watch?v=ujH1VmhDQQQ` (Nat Geo Animals, 42:30, 4K). Probe them and judge
them by the rules below rather than assuming either is usable.

## Why documentary footage needs its own discipline

A documentary is not a recording. It is an edit: hard cuts between stock shots, presenter and
laboratory inserts, colour grading, burned-in captions, music, and sometimes animation. That breaks
three assumptions the existing tooling makes.

1. **No continuous footage.** Each scene is its own quasi-source; a "recording group" must become
   (source id, scene index). Track and forecast logic that assumes continuity will not survive a cut.
2. **Unknown provenance.** Documentary scenes are frequently licensed stock reused across episodes and
   channels. Two sources can contain the same scene. Treat scene-level identity as global: hash-scan
   scenes against each other and record any shared scene rather than letting it leak across splits.
3. **Overlays and inserts.** Captions, channel bugs, lower-thirds and narrator segments must be
   detected and either masked using T-018's recorded rule or excluded. Frame T-018's finding: training
   on overlays cost recall of 4.81% versus 34.13% with them painted out.

A documentary scene may be excellent **training** material and is still poor **benchmark** material,
because its provenance and continuity cannot be established. Do not add documentary frames to any
reserved benchmark; this ticket produces a training pool only.

## Method

- Probe with `yt-dlp` (install on the host with `uv tool install yt-dlp`; public video needs no
  credentials). Download at the lowest resolution that still permits honest box placement — 480p is
  enough for triage, and re-fetch a scene at up to 1080p only if you admit it.
- Segment each source into scenes with a cut detector (ffmpeg scene filter is sufficient); record the
  boundaries and inspect the boundaries, not just the interior.
- Classify every scene: real underwater field footage, laboratory or aquarium, presenter, animation or
  CGI, overlay-contaminated, or no octopus. Record the reason. Reject generously — the pool's value is
  precision, not volume.
- For admitted scenes: sample frames across the scene, inspect each at native resolution, place one box
  per confidently identified octopus, abstain when identity or extent is uncertain, and keep the
  evidence sufficient for an independent reviewer to re-derive every judgment.
- Detective work is expected: prefer invertebrate and den footage over reef-wide wide shots, prefer
  scenes whose lighting and substrate resemble a field camera, and skip anything scored to music and
  cut every two seconds.
- Target: **300+ admitted positives from 20+ distinct scenes across 3+ distinct sources.**

## Rules
- The supervisor message channel is broken on this harness: do NOT call contact_supervisor. Decide,
  record, report.
- Do NOT run `git push` on the worker host; commit locally in small batches. The supervisor collects.
- Do NOT run `tickets prepare`, do not open a pull request, do not create follow-up ticket files.
- Do not edit docs/status.md, tickets/BOARD.md, tickets/derivations.json or other tickets' files.
  After any `tickets write`, run `git checkout -- tickets/BOARD.md`.
- Never commit downloaded video, artifacts or logs. Record URL, sha256 and probe results instead.
- Respect host limits: one heavy job at a time.
[Final-test gates](../docs/field-test-gates.md) ·
[Hard-clip overlay ablation](../docs/field-hard-clip-overlays.md) ·
[BRUV cohort](../docs/bruv-cohort-v1.md)
