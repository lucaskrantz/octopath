# T-056 — Flag fades between shots before temporal propagation

**Status:** done
**Completed:** 2026-12-21
**Evidence:** The [5 Hz recheck](../docs/discovery.md#fade-recheck) split Social Life at frame 374 and preserved all four earlier cuts in frames 0–490. Both T-047 index hashes matched before and after. Neither sampler split any of four synthetic controls. [Draft tracking](../tests/unit/test_propagation.py) stopped between sampled labels even with uninterrupted simulated flow. The manual exclusion remains. Regression tests cover slow recovery, windows ending in darkness and T-047 replay of legacy and explicit v1 jobs alongside v2. `make check` passed (161 tests, one deselected).
**Claimed:** 2026-12-21
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/discovery.md
**Done when:** A versioned sampler flags fade-through-black transitions as continuity breaks. Preserve existing discovery evidence and prevent automatic track propagation across breaks until reviewed.
**Verify:** Test synthetic gradual fades between distinct views, sustained darkness, occlusion and exposure variation. Recheck Social Life frames 347–383, verify a break before the new view, compare false splits against the prior sampler and prove that the published T-047 indices remain unchanged.
**Depends on:** T-047, T-048
**Reviewed:** 2026-12-21 — closed. T-026 acquisition and T-058 blind annotation are unaffected. T-051, T-052, T-055 and T-061 cover downstream checks. T-054 already covers the observed macOS warnings. No new gap requires a separate ticket.

## Context

Previous review on 2026-12-20 — confirmed. Preserve the manual 347–382 exclusion and test that the new break vetoes propagation even between sampled labels.

Previous review on 2026-12-14 — new ticket after T-048 exposed a missed edit inside scene 3.

The [review evidence](../docs/discovery.md#social-life-pilot) shows two views with different framing separated by darkness inside one detected scene.
