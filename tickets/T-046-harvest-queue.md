# T-046 — Build a restartable harvest queue and source registry

**Status:** done
**Completed:** 2026-12-14
**Evidence:** The [registry and worker queue](../docs/harvest.md#verification-on-2026-12-14) deduplicated two CLI ingestions of generated footage and registered both T-041 documentaries on dev with matching hashes. Four claimants obtained one lease. [Tests](../tests/unit/test_harvest.py) covered changed media, expiry, retry exhaustion, stale writes, atomic handoff and durable evidence. make check passed 104 tests with one deselected. [T-054](T-054-macos-video-libraries.md) tracks the macOS library warning.
**Claimed:** 2026-12-14
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** Local video ingestion records provenance, media metadata and SHA-256, queues segmentation exactly once per input, and exposes JSON status. SQLite workers can enqueue deterministic jobs, claim exclusive expiring leases, renew, complete with evidence or fail with bounded retries. Restarts preserve progress.
**Verify:** Run make check and a CLI smoke test on generated video. Test repeat ingestion, changed bytes, invalid media, concurrent claims, renewal, crash recovery, stale completion, retry exhaustion, evidence persistence and reopening the database.
**Depends on:** none
**Reviewed:** 2026-12-14 — closed. T-047 consumes the two segment jobs. T-048 through T-052 remain dependent on actual sampling and review. T-026 still requires separately verified empty scenes.

## Context

Keep the database on one host. Workers can run independently. Exclude bulk media and mutable state from Git.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
