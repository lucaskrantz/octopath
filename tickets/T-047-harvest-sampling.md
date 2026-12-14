# T-047 — Segment video and build timestamped discovery sheets

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-14
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** A worker segments by visual cuts, covers each source from start to finish, samples at 2 Hz by presentation timestamp and writes chronological 24-tile sheets, boundary frames and a frame-to-source index. Support denser 5 Hz rechecks.
**Verify:** Use synthetic VFR footage with known cuts, short shots and a partial final sheet. Reconcile all timestamps, sample hashes and intervals, verify deterministic regeneration and test resume after interruption.
**Depends on:** T-046
**Reviewed:** 2026-12-14 — confirmed after T-046. Consume segment jobs with the [queue API](../docs/harvest.md#worker-contract) and publish discovery jobs atomically with the sheet manifest. Two sources are queued on dev.

## Context

Queue discovery per interval. Preserve native frame references for later inspection. Keep cut thresholds and sampling settings in the input fingerprint.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
