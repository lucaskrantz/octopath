# T-007 — Decide how the 1,600 iNaturalist stills enter training

**Status:** open
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/dataset.md — iNaturalist photographs
**Done when:** a decision is recorded stating whether the 1,600 photographs enter detection training as boxed positives, as image-only evaluation or negative material, or not at all; the decision is backed by a measured sample (at least 40 stills through the chosen route, with box coverage, box area and the abstention rate reported); the licence constraint is restated in the decision - 1,399 of the 1,600 are CC BY-NC and their sources are not permitted for `demo`; and `docs/dataset.md` carries the outcome.
**Verify:** the sample measurement artifact is cited from the doc, `data/pilot/` or its tracked evidence copy contains it, and `uv run --no-sync octopus data validate --dataset data --pre-split` still exits 0 whatever the decision.
**Depends on:** T-002

## Context

The photographs are 47% of the corpus by asset count and 15% by bytes, and they are the only
taxonomic breadth it has: 67 taxa across 891 observers, where the video corpus is dominated by
laboratory supplementary movies. They are also the least like the deployment condition - single
whole-animal stills with no temporal context, which no amount of tracking machinery can use.

Two failure modes are worth avoiding. Treating every still as a positive without checking whether the
animal is fully in frame and unambiguously an octopus would import a large, quiet error; and excluding
them by default would throw away the only breadth the corpus has. The route measured in T-002 is the
input, but a still is its own case: it has no window, no tracker and no neighbour frame, so its
`reviewed_ranges` is a single frame and its coverage question is about the animal, not about time.
