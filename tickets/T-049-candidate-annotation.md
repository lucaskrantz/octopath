# T-049 — Extract native clips and annotate verified keyframes

**Status:** done
**Completed:** 2026-12-15
**Evidence:** The [pilot](../docs/keyframe-annotation.md) verified 172 source frames and exact relative timestamps. Eight Codex reviews yielded one draft, two abstentions, one overlay exclusion and no negatives. The [ledger](../tools/annotate/video-v1/verification/annotation-pilot.json) replayed exactly on dev. make check passed 127 tests with one deselected. [T-057](T-057-propagation-references.md) covers the missing paired references.
**Claimed:** 2026-12-15
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** Candidate spans become timestamp-preserving clips with source hashes, frame maps, scene boundaries, domain, overlay geometry and native-resolution boxes or masks for each confident identity. Record abstentions and explicit negative evidence separately.
**Verify:** Re-decode a fixture including cuts, overlapping animals, graphics and uncertain extent. Verify source pixel hashes, coordinates, timestamp round trips and exclusion of frames whose overlays intersect labels.
**Depends on:** T-048
**Reviewed:** 2026-12-15 — closed. T-057 supplies propagation references. T-026 still needs independent empty scenes. T-055 remains relevant to late sequential extraction and T-056 to the fade.

## Context

Use the existing label and review evidence formats. Preserve contiguous observations for downstream tracking and forecasting.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
