# T-050 — Propagate annotations and flag tracking failures

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-20
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** operator ruling 2026-12-14
**Done when:** A versioned propagation backend generates draft masks or boxes between verified keyframes. Flag jumps, lost masks, cuts, occlusions, identity conflicts and graphic overlap for correction. Keep propagated drafts separate from reviewed labels.
**Verify:** Benchmark against manually reviewed interiors and boundaries from the annotation pilot. Report IoU, coverage, identity breaks, resets, runtime and corrections. Test that propagation cannot cross a cut or silently approve a label.
**Depends on:** T-049, T-057
**Reviewed:** 2026-12-15 — amended. Use only the [two endpoint labels](../docs/propagation-references.md) as input and score the three held-out frames. Report the single-animal limitation and retain the manual fade break until T-056.

## Context

Evaluate SAM 2 or optical flow on available hardware before selecting a backend. Reuse the [pilot findings](../docs/annotation-automation.md).

[Source coverage and review limits](../docs/video-cohort-v1.md#review-coverage) ·
[Development results](../docs/documentary-comparison.md)
