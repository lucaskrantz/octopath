# T-024 — Add a presence-uncertain interval set without changing field-v1

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-10
**Milestone:** M6
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/field-empty-intervals.md
**Done when:** A supplementary adjudication set of presence-uncertain intervals — including the `figshare-1558261` burial at frames 640–660 — is frozen with its own fingerprint, never merged into field-v1, and a report states detection behaviour on it: confirmed tracks, false instances and forecast suppression reasons per interval.
**Verify:** Record the source groups, time ranges and frame hashes, the presence-adjudication rule and its abstentions, the new set's fingerprint, and proof that the field-v1 fingerprint `0ab35ceea32bbffbdd164e5f91bfec6606aa36d04e163962aa1660da1c4e3c20` is unchanged. Report per-interval track and forecast behaviour for the current default detector.
**Depends on:** T-020
**Reviewed:** 2026-12-10 — new ticket from T-020. The burial interval is measured only as a review abstention and cannot enter field-v1 without changing its frozen fingerprint.

## Context

field-v1 is frozen at its recorded fingerprint; adding cases would invalidate every comparison
built on it, so the set must stand beside it rather than inside it. Presence-uncertain intervals
are currently measured only as review abstentions: T-020 recorded 25 abstentions, including an
animal burying itself at frames 640–660, and T-010 froze five unresolved presence frames. The
detector's behaviour while an animal is genuinely unidentifiable — whether it invents an
instance, drops a track, or suppresses a forecast — is therefore unmeasured.
[Empty-interval negatives](../docs/field-empty-intervals.md) ·
[Field-v1 benchmark](../tools/annotate/field-v1/README.md)
