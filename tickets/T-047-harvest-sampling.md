# T-047 — Segment video and build timestamped discovery sheets

**Status:** done
**Completed:** 2026-12-14
**Evidence:** The [worker](../src/octopus/sampling.py) produced 501 sheets and queued 501 discovery jobs from 123,102 frames across the two dev documentaries. The [audit](../tools/annotate/video-v1/verification/sampling.json) reconciled 10,269 ticks, 955 candidate scenes, 1,910 boundary JPEGs and 12,006 tiles. All 718 T-041 cuts matched within 50 ms. The [tests](../tests/unit/test_sampling.py) checked VFR timing, a 60 ms shot, native hashes, partial sheets, byte-identical regeneration, 5 Hz rechecks and interrupted retries. make check passed 109 tests with one deselected. [T-055](T-055-indexed-rechecks.md) tracks faster late rechecks.
**Claimed:** 2026-12-14
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** A worker segments by visual cuts, covers each source from start to finish, samples at 2 Hz by presentation timestamp and writes chronological 24-tile sheets, boundary frames and a frame-to-source index. Support denser 5 Hz rechecks.
**Verify:** Use synthetic VFR footage with known cuts, short shots and a partial final sheet. Reconcile all timestamps, sample hashes and intervals, verify deterministic regeneration and test resume after interruption.
**Depends on:** T-046
**Reviewed:** 2026-12-14 — closed. T-048 receives the indexed sheets. T-049 through T-052 still require visual decisions. T-026 needs separately verified empty intervals.

## Context

Queue discovery per interval. Preserve native frame references for later inspection. Keep cut thresholds and sampling settings in the input fingerprint.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
