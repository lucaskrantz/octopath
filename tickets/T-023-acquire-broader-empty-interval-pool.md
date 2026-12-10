# T-023 — Acquire a broader empty-interval negative pool

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-10
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/field-empty-intervals.md
**Done when:** At least twenty independent empty underwater scenes across at least three recording groups with verified training rights and no broadcast overlay are acquired, registered and reviewed under the T-020 abstention rules, and the cohort is frozen with its fingerprint and duplicate audit.
**Verify:** Record the acquisition manifest entries with source, licence and version; prove recording-group isolation from every field-v1 train, development and test group and from `commons-kora27-red-sea`; record the overlay audit, per-frame hashes and timestamps, the admitted and abstained counts with reasons, and a perceptual-hash duplicate check against every decoded field-v1 frame.
**Depends on:** T-020
**Reviewed:** 2026-12-10 — new ticket from T-020. The candidate audit proved the present corpus supplies admissible empty spans from a single recording group, so a broader negative pool requires acquisition.

## Context

T-020's audit enumerated 64 training-permitted, group-disjoint video assets across 43 recording
groups. Exactly one group supplied admissible empty spans, yielding 38 training negatives from
two scenes, so no claim about negative-training generality can be supported and no further
material exists in the present corpus. Broader negatives also matter beyond that ablation: the
0.10 operating point still produced 46 false positives on empty development frames with the
current supplement, and deployment footage will contain long empty intervals.
[Empty-interval negatives](../docs/field-empty-intervals.md) ·
[Acquisition sources](../configs/sources.yaml)
