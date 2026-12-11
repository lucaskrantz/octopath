# T-034 — Freeze a field-v2 benchmark with an unspent reserved test split

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** A field-v2 benchmark freezes independently reviewed recording groups drawn from the existing corpus, disjoint from every field-v1 group and from field-v2's own training and development groups, with a reserved test split that has never been scored, and a written rule that the split may be spent exactly once.
**Verify:** Record the group assignments and the disjointness proof, per-group reviewed frame counts, the adjudication and abstention record, the benchmark and split fingerprints, a validity run of `octopus data validate --require-splits` with zero errors, a perceptual-hash duplicate audit across splits, and proof that no field-v2 test group appears in any prior training, selection or calibration export.
**Depends on:** T-010, T-027
**Reviewed:** 2026-12-11 — new ticket from T-027 and T-028. field-v1's reserved test split has been spent by both measurements, so no honest held-out evaluation remains and T-033 will move the training distribution.

## Context

field-v1's reserved test split has been spent: T-027 scored it and T-028 measured its forecast
gate. It cannot be re-tuned or re-read, which is exactly why it was reserved. Any further
detector comparison therefore has no honest held-out measurement left, and T-033 will change
the training distribution.

field-v2 does not need new footage. The corpus holds 49 recording groups and field-v1 uses 7,
so fresh independent groups exist. What it needs is the same review discipline field-v1 had:
adjudicated presence, explicit negatives, group-based splits, a frozen fingerprint, and the
discipline that the test groups are never touched until a recorded single spend.
[Field-v1 benchmark](../tools/annotate/field-v1/README.md) ·
[Evaluation protocol](../docs/evaluation.md)
