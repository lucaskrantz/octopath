# T-005 — Agent-sign reviewed labels for three independent recording groups

**Status:** open
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/annotation-automation.md — agent may hold `reviewed_by`
**Done when:** at least three independent recording groups carry `reviewed` labels signed by an agent with recorded evidence, each label being exhaustive over the whole decoded clip with `reviewed_ranges` covering every frame and explicit negatives where the animal is absent; `octopus data prepare --dataset data --seed 42` exits 0 and freezes `data/manifests/split.json` with at least three reviewed independent groups; and `data/manifests/quality.json` reports zero errors.
**Verify:** `uv run --no-sync octopus data validate --dataset data --pre-split` exits 0, `uv run --no-sync octopus data prepare --dataset data --seed 42` exits 0, and `data/manifests/split.json` names the reviewed groups with a fingerprint. Record both command outputs as ticket evidence.
**Depends on:** T-003, T-004
**Reviewed:** 2026-12-08 — Confirmed after T-002 and T-003. The sampled pilot leaves exhaustive review of the recording groups to this ticket. Save evidence for every annotated and reviewed frame, including negatives.

## Context

This is the gate that unblocks everything downstream: preparation, splitting and detector training have
never run on real labels. `docs/status.md` records M1 as blocked on exactly this step.

Two things make this harder than T-004. Exhaustiveness means the whole clip is covered, not just the
frames that happened to be sampled, so the route has to interpolate over every frame and record the
negative intervals; and "independent" counts recording groups, not clips - the four Kora27 clips are
one group and one review event, so three groups means three separate recording events, for example
`commons-kora27-red-sea`, `furvus-tci-ethogram-pilot` and one `commons-plos-` group.

The reviewer field must read `agent:<model-or-agent-id>@<prompt-sha256-prefix>` and the evidence must
survive T-003's check. If a group cannot be judged confidently at this coverage, leave it out and say
so in the evidence; three honest groups are the requirement, not three groups.
