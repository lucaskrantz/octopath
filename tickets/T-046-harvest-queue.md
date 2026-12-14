# T-046 — Build a restartable harvest queue and source registry

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-14
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** Local video ingestion records provenance, media metadata and SHA-256, queues segmentation exactly once per input, and exposes JSON status. SQLite workers can enqueue deterministic jobs, claim exclusive expiring leases, renew, complete with evidence or fail with bounded retries. Restarts preserve progress.
**Verify:** Run make check and a CLI smoke test on generated video. Test repeat ingestion, changed bytes, invalid media, concurrent claims, renewal, crash recovery, stale completion, retry exhaustion, evidence persistence and reopening the database.
**Depends on:** none
**Reviewed:** 2026-12-14 — new ticket for the documentary harvesting pipeline.

## Context

Keep the database on one host. Workers can run independently. Exclude bulk media and mutable state from Git.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
