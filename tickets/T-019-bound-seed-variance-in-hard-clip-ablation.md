# T-019 — Bound seed variance in the hard-clip ablation

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-10
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-hard-clips.md
**Done when:** Each T-017 arm is fitted under at least three process seeds, and the report states whether the confidence-0.50 recall collapse, the early development checkpoints and the confidence-0.10 camouflage gain survive the seed change, together with the spread of each operating point.
**Verify:** Record every seed, initializer hash, checkpoint hash, development checkpoint-selection epoch, AP50, AP50–95, precision and recall at confidence 0.50 and 0.10, small and camouflage matches, and empty-frame false positives. Report per-seed values and their spread rather than a single fit, and keep the matched optimizer-update budget for each pair.
**Depends on:** T-017
**Reviewed:** 2026-12-10 — new ticket from T-017. The one-fit-per-arm collapse needs a seed spread before the recipe decision is treated as settled.

## Context

T-017 reports one fit per arm. The supplemented arm selected its development checkpoint at epoch 6, the control at epoch 30, and the equal-epoch rerun at 540 optimizer updates reproduced the epoch-6 checkpoint and every score exactly. Determinism is therefore established, but seed sensitivity is not: the 4.81% recall at confidence 0.50 rests on a single sampled fit that an unlucky early checkpoint could have produced. [Hard-clip ablation](../docs/field-hard-clips.md)

Run the seeds with the existing runner and append the results to the same report shape. If the collapse recurs under every seed, the recipe decision is settled and the schedule is ruled out as the explanation; if it does not, record which operating point the video-only recipe actually holds and reopen the recipe comparison rather than the cohort.
