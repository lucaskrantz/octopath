# T-055 — Seek to late review intervals without decoding the entire prefix

**Status:** open
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/harvest.md
**Done when:** A 5 Hz recheck can start from an indexed preceding keyframe with sufficient neighboring frames to reproduce cut scores. Preserve global frame numbers, exact timestamps and pixel hashes. Fall back to the sequential path when exact alignment cannot be established.
**Verify:** Compare sequential and indexed rechecks at the beginning, middle, end and across cuts on VFR and long-GOP footage. Verify byte-identical sheets and indices, test fallback after an invalid seek, and record decoded frame counts and runtime for a late interval on both pilot sources.
**Depends on:** T-047
**Reviewed:** 2026-12-21 — confirmed. Include seeks into fades and restore detector state or fall back to sequential decoding. [Temporal export](../docs/harvest-export.md) also replays the original prefix. Check that any shared seek implementation preserves its cut and fade vetoes.

## Context

Previous review on 2026-12-21 — amended. Include a seek into a fade through black. Restore the v2 detector state from the prefix or fall back to sequential decoding.

Previous review on 2026-12-14 — new ticket after T-047. Repeated dense review currently scales with the interval's position in the video.

The [one-second spot check](../docs/harvest.md#cut-and-recheck-spot-check)
read 797 frames before reaching the interval. Sequential rechecks remain usable for T-048.
