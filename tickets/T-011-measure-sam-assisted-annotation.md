# T-011 — Measure whether SAM 2.1 reduces video review effort

**Status:** done
**Completed:** 2026-12-09
**Evidence:** The [offline report](../tools/annotate/evidence/sam-pilot-report.json) covers 84 frozen pilot frames and 257 continuous development frames. Neither SAM route passed both IoU sets. The [12-frame timing](../tools/annotate/evidence/sam-timed-review.json) was inconclusive at comparable quality. The [write-up](../docs/sam-annotation-pilot.md) records the prompts, recovery, timing limits and reproduce commands. Rescoring reproduced the report byte for byte, and `make check` passed 27 tests with one opt-in test deselected, including the copied-anchor regression test.
**Claimed:** 2026-12-09
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/annotation-automation.md
**Done when:** A reproducible offline pilot compares timed direct review, SAM 2.1 with reviewed anchors, and SAM 2.1 with specialist detector re-prompting. It scores the original frozen 84-frame pilot and checks the result on independently reviewed continuous development excerpts. The report records whether either assisted route meets the existing interior and boundary IoU rule and whether it reduces review time at comparable quality.
**Verify:** Record the dataset fingerprints, model and checkpoint revisions, prompt timestamps, hardware, and per-route counts for boundary and interior IoU, false boxes on negatives, abstentions, recovery after occlusion, review time and total wall time. Check that copied anchors are excluded from scored propagation targets.
**Depends on:** T-002, T-008, T-010
**Reviewed:** 2026-12-09 — confirm the pilot checkpoint provides the specialist prompting candidate. Its low pilot recall makes prompt coverage worth measuring on field-v1 development footage.

## Context

Use the same verified anchors for the model-assisted routes. Derive visible-extent boxes from masks. Measure recovery on continuous development footage. Flag fragmentation or disagreement for reviewer inspection, and retain the evidence required by the annotation protocol. Report inconclusive results when the timed sample cannot distinguish the routes.

HideAndSeg demonstrates specialist detector re-prompting in wild octopus video. Its published clip-wide prompting is suitable for the offline drafting comparison. The first Octopath detector supplies the specialist prompts for this experiment.

[Octopath pilot](../docs/annotation-automation.md) · [HideAndSeg paper](https://link.springer.com/article/10.1007/s00227-026-04971-x) · [SAM 2 implementation](https://github.com/facebookresearch/sam2)
