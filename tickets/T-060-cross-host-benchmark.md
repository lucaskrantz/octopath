# T-060 — Validate frozen dataset rebuilds across hosts

**Status:** open
**Milestone:** M0
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/field-v2-cohort-run.md
**Done when:** Rebuild field-v1, field-v2 and cohort-training-v1 on Linux and Apple silicon with identical manifests or a validated separation of stable source and label metadata from host-specific pixel hashes. Preserve existing benchmark identities and reservations.
**Verify:** Compare both builds against frozen manifests and the field-v1 development row fingerprint. Test rejection of changed ranges, labels, splits, media provenance and unaccounted pixel changes. Run duplicate checks without detector inference.
**Depends on:** T-034, T-035
**Reviewed:** 2026-12-17 — the same source ranges produced different decoded hashes.

[Cross-host differences](../docs/field-v2-cohort-run.md#why-the-frozen-datasets-had-to-be-rebuilt-here)
