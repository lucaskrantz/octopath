# T-058 — Benchmark visual annotation models on the same blind keyframes

**Status:** open
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/keyframe-annotation.md
**Done when:** Compare Codex and at least one other image-capable model on identical blind packets against independently adjudicated references. Publish per-model and paired-review quality, coverage, latency and cost, with a reproducible recommendation for primary review and escalation or an explicit inconclusive result.
**Verify:** Replay saved responses offline and reproduce the score table and decision from packet and reference hashes. Test perfect, shifted, duplicate and missing boxes, false negatives, valid abstentions, overlay conflicts, malformed responses and timeouts. Confirm every assigned packet is counted, references stay hidden, and no benchmark result enters training or changes the live queue.
**Depends on:** T-049
**Reviewed:** 2026-12-15 — new after the [four-clip pilot](../tools/annotate/video-v1/verification/annotation-pilot.json) measured agreement within Codex only. Keep the published T-057 shot for smoke tests.

## Benchmark design

- Preflight DeepSeek-v4.1-1214 through Pi on a known visual fixture. If unavailable or unable to inspect images, record the limitation and use another image-capable comparator. Record exact model versions, provider, agent runtime, image resizing, prompt, schema, preview passes, sampling settings and retry limits. Identify any runtime differences that prevent isolating the model effect.
- Freeze a scene-stratified sample before running models. Cover clear animals, camouflage, overlapping identities, partial visibility, genuinely empty habitat, fades and graphics. Use the [T-057 replay procedure](../docs/propagation-references.md) on fresh material with independent reference reviewers. Keep the four published pilot examples and all frames from the published T-057 shot for smoke tests only. Never use reserved detector evaluation footage.
- Have independent reviewers resolve reference boxes, explicit negatives, uncertainty and exclusions before seeing model answers. Freeze the scoring rules, minimum coverage, quality criteria and cost budget before comparison. Run two fresh, isolated sessions per model and packet under matched conditions.

## Report

- Report presence precision and recall, one-to-one box matching at IoU 0.50 and 0.75, matched IoU, count errors and incorrect empty labels. Show abstentions, missed positives, unsafe overlay admissions and failures separately. Break results down by scene type with sample counts and paired uncertainty by scene.
- Compare single reviewers, same-model pairs and mixed pairs under the same T-049 reconciliation rules. Report reviewer agreement separately from reference accuracy, draft yield, erroneous admissions and refinement or adjudication load.
- Include median and p95 latency, retries, token usage, total cost and cost per correct usable draft including failed attempts. Identify missing pricing or usage as unknown. Link raw responses, run manifests, representative mistakes and the offline scoring command.
