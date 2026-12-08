# T-003 — Fail validation when an agent-signed label has no evidence

**Status:** done
**Claimed:** 2026-12-08
**Completed:** 2026-12-08
**Evidence:** `make check` passed with 25 tests, including 10 evidence cases. `uv run --no-sync octopus data validate --dataset data --pre-split` exited 0 on all 1,673 assets. The worktree's `data/manifests/quality.json` reports zero errors and matches the pre-existing report byte for byte.
**Milestone:** M1
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/annotation-automation.md — decision that an agent may hold `reviewed_by`
**Done when:** a label whose `reviewed_by` starts with `agent:` fails validation unless a matching evidence file exists and its recorded prompt/schema hash and frame hashes agree with the label and the asset's SHA-256; a matching evidence file passes; both cases are covered by tests that run under `make check`; and `docs/annotation.md` names the evidence path and contents. The current dataset, which holds no agent-signed labels, still validates with zero errors.
**Verify:** `uv run --no-sync pytest -m 'not real'` covers the new pass and fail cases, and `uv run --no-sync octopus data validate --dataset data --pre-split` still exits 0.
**Depends on:** none
**Reviewed:** 2026-12-08 — confirm. The evidence gate applies to any route that produces an agent signature.

## Context

`docs/annotation-automation.md` allows an automated reviewer to hold `reviewed_by` on condition that
its identity and inputs are recorded as `agent:<model-or-agent-id>@<prompt-sha256-prefix>`. Nothing
enforces that yet: the schema accepts any string in the field, so an agent name can be written with no
prompt, no response and no frame hashes behind it, and the corpus would still validate.

This is the guardrail that makes the policy honest rather than aspirational. It is deliberately
independent of the route choice, so it can land before any label exists. Keep the failure message
specific enough to say which of the two is missing - the evidence file, or the hash that ties it to the
label.

## Closure reviews

| Ticket | Reviewed | Verdict |
| --- | --- | --- |
| T-002 | 2026-12-08 | Confirmed. The route pilot measures candidate methods before canonical label validation. |
| T-004 | 2026-12-08 | Confirmed. The new evidence contract applies to any draft with an agent reviewer. |
| T-006 | 2026-12-08 | Confirmed. Camera-mode updates continue through the existing dataset validation path. |
| T-007 | 2026-12-08 | Confirmed. Any agent-signed still label uses frame zero and the acquired image digest. |
