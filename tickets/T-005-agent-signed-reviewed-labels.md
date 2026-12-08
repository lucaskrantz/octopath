# T-005 — Agent-sign reviewed labels for three independent recording groups

**Status:** done
**Completed:** 2026-12-08
**Evidence:** Visually reviewed all 1,091 decoded frames across three independent groups and agent-signed 1,069 positive frames and 22 explicit negatives. Both `data validate --dataset data --pre-split` and `data prepare --dataset data --seed 42` exited 0 in the ticket worktree. The [pre-split output](../tools/annotate/reviewed/verification/pre-split.json), [frozen split](../tools/annotate/reviewed/verification/split.json), and [final quality report](../tools/annotate/reviewed/verification/quality.json) record one group per split and zero validation errors. The frame ranges and hashes cover every decoded frame. `make check` passed 26 tests with one opt-in test deselected.
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/annotation-automation.md — agent may hold `reviewed_by`
**Done when:** at least three independent recording groups carry `reviewed` labels signed by an agent with recorded evidence, each label being exhaustive over the whole decoded clip with `reviewed_ranges` covering every frame and explicit negatives where the animal is absent; `octopus data prepare --dataset data --seed 42` exits 0 and freezes `data/manifests/split.json` with at least three reviewed independent groups; and `data/manifests/quality.json` reports zero errors.
**Verify:** `uv run --no-sync octopus data validate --dataset data --pre-split` exits 0, `uv run --no-sync octopus data prepare --dataset data --seed 42` exits 0, and `data/manifests/split.json` names the reviewed groups with a fingerprint. Record both command outputs as ticket evidence.
**Depends on:** T-003, T-004
**Reviewed:** 2026-12-08 — amended after T-004. Seven sparse drafts now cover two recording groups. Exhaustive review, per-frame evidence, and a third independent group remain required.

## Context

This is the gate that unblocks everything downstream: preparation, splitting and detector training have
never run on real labels. `docs/status.md` records M1 as blocked on exactly this step.

Use the seven sparse drafts as starting points and inspect the gaps, including every interpolated
segment. Record a box or an explicit negative for every decoded frame in each reviewed clip.
The four Kora27 clips share one recording group. Three independent groups could include
`commons-kora27-red-sea`, `furvus-tci-ethogram-pilot`, and one separate `commons-plos-` group.

The reviewer field must read `agent:<model-or-agent-id>@<prompt-sha256-prefix>` and the evidence must
survive T-003's check. If a group cannot be judged confidently at this coverage, leave it out and say
so in the evidence; three honest groups are the requirement, not three groups.

## Outcome

The first prepared dataset uses the Furvus eyebrow clip, the Commons reef clip `octopus-vulgaris-5919`,
and the Commons arm-kinematics clip `kinematic-decomposition-and-cla-ents-movie4`. The Kora27
pilot footage includes camouflaged and uncertain frames. The two independent Commons clips gave
confident full-frame coverage and the reef clip gave an explicit negative interval. The cohort has
one group per split, with warnings for the small group counts. [Cohort and reproduction steps](../docs/annotation.md#first-reviewed-cohort)
