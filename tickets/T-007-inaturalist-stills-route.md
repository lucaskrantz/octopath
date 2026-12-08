# T-007 — Decide how the 1,600 iNaturalist stills enter training

**Status:** open
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/dataset.md — iNaturalist photographs
**Done when:** a decision is recorded stating whether the 1,600 photographs enter detection training as boxed positives, as image-only evaluation or negative material, or not at all; the decision is backed by a measured sample (at least 40 stills through the chosen route, with box coverage, box area and the abstention rate reported); the licence constraint is restated in the decision - 1,399 of the 1,600 are CC BY-NC and their sources are not permitted for `demo`; and `docs/dataset.md` carries the outcome.
**Verify:** the sample measurement artifact is cited from the doc, `data/pilot/` or its tracked evidence copy contains it, and `uv run --no-sync octopus data validate --dataset data --pre-split` still exits 0 whatever the decision.
**Depends on:** T-002
**Reviewed:** 2026-12-08 — confirm after T-005. The reviewed video cohort is ready. The iNaturalist stills still need their own direct visual review measurement and inclusion decision.

## Context

The photographs are 96% of the corpus by asset count and 15% by bytes, and they are the only
taxonomic breadth it has: 67 taxa across 891 observers, where the video corpus is dominated by
laboratory supplementary movies. They are also the least like the deployment condition - single
whole-animal stills with no temporal context, which no amount of tracking machinery can use.

Two failure modes are worth avoiding. Treating every still as a positive without checking whether the
animal is fully in frame and unambiguously an octopus would import a large, quiet error; and excluding
them by default would throw away the only breadth the corpus has. Measure direct visual review on
the stills, with an explicit abstention when the subject or its bounds are uncertain. A still's
`reviewed_ranges` covers its single frame.
