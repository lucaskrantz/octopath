# T-056 — Flag fades between shots before temporal propagation

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-21
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/discovery.md
**Done when:** A versioned sampler flags fade-through-black transitions as continuity breaks. Preserve existing discovery evidence and prevent automatic track propagation across breaks until reviewed.
**Verify:** Test synthetic gradual fades between distinct views, sustained darkness, occlusion and exposure variation. Recheck Social Life frames 347–383, verify a break before the new view, compare false splits against the prior sampler and prove that the published T-047 indices remain unchanged.
**Depends on:** T-047, T-048
**Reviewed:** 2026-12-20 — confirmed. Preserve the manual 347–382 exclusion and test that the new break vetoes propagation even between sampled labels.

## Context

Previous review on 2026-12-14 — new ticket after T-048 exposed a missed edit inside scene 3.

The [review evidence](../docs/discovery.md#social-life-pilot) shows two views with different framing separated by darkness inside one detected scene.
