# T-051 — Independently verify and export versioned datasets

**Status:** done
**Completed:** 2026-12-21
**Evidence:** The [export replay and fingerprints](../docs/harvest-export.md#verification-on-apple-silicon) cover two byte-identical builds of all three indices and six PNGs. The [tests](../tests/unit/test_harvest_export.py) rejected missing evidence, self-review, unresolved disputes, overlays, duplicate footage, split leaks and invalid windows. A separate hash-only scan checked the synthetic admission against 1,961 decoded field-v1 and field-v2 frames. No model ran on reserved data. `make check` passed (190 tests, two deselected).
**Claimed:** 2026-12-21
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** Independent review and adjudication gate every admitted annotation. Export diverse detection samples and contiguous tracking and forecast windows with timestamps, provenance, rights, recording-group splits and exact and perceptual duplicate audits against reserved data.
**Verify:** Inject missing evidence, self-review, unresolved disagreements, repeated footage, overlays and split leaks. Require rejection, validate all three exports, then compare two builds byte for byte and record fingerprints.
**Depends on:** T-050
**Reviewed:** 2026-12-21 — closed. T-052 covers documentary yield and full-scale replay. T-055 covers the sequential prefix cost, and T-060 covers host-specific hashes. T-026 acquisition, T-058 model comparison and T-061 drift measurement remain independent. No new gap requires a separate ticket.

## Context

Previous review on 2026-12-21 — amended. Reject unresolved fade crossings in tracking and forecast windows alongside unreviewed drafts. Independently review adjusted boxes and resolve endpoint conflicts.

Previous review on 2026-12-20 — amended. Reject direct admission of [propagation drafts](../docs/propagation.md). Require independent review of adjusted boxes and resolution of the full track when the endpoint conflicts.

Previous review on 2026-12-15 — confirmed. Require independent verification beyond the [Codex drafts](../docs/keyframe-annotation.md) and preserve both raw decisions.

Keep documentary material training-only where recording independence is unknown. Uncertain intervals cannot become empty labels.

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
