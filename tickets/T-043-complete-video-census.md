# T-043 — Complete the documentary scene census

**Status:** open
**Milestone:** M2
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/video-cohort-v1.md
**Done when:** Each of the four unsegmented probes has a complete scene ledger with cut boundaries, sampled evidence, classification and reason. Recheck the 711 broad no-octopus rejections for presenter, animation, aquarium and overlay scenes. Preserve the frozen training pool.
**Verify:** Reconcile all nine URLs against the [probe log](../tools/annotate/video-v1/verification/probe-log.json), check contiguous scene times and unique source and scene keys, publish reason counts and changed decisions with sample timestamps, and verify the T-041 cohort fingerprint is unchanged.
**Depends on:** T-041
**Reviewed:** 2026-12-14 — confirmed after T-044. The development result uses only the frozen pool and leaves the census gap unchanged. The catalogue still lacks per-scene records for four probes.

## Context

The [coverage review](../docs/video-cohort-v1.md#review-coverage) found three metadata-only probes
and one preview. A rejection during triage does not establish an empty underwater interval.
