# T-030 — Make `octopus process` load field detector checkpoints

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M5
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/real-inference-demo.md
**Done when:** `octopus process` accepts an RF-DETR field checkpoint through its normal CLI path — without an ad-hoc adapter or a private script — and completes the documented run on a licensed clip, writing `frames.jsonl`, `trajectories.parquet`, `summary.json` and `annotated.mp4` from that entry point alone, with a failing-then-passing test covering the model-family mismatch.
**Verify:** Record the CLI invocation exactly as a user would type it, the checkpoint's model family and weight digest, the four artifact hashes, and an independent replay of the presentation timestamps. Add a unit test that a checkpoint whose `model_family` differs from the configured detector kind raises a clear, actionable error rather than an opaque loader exception. Confirm `make check` passes and that the YOLOX path still works.
**Depends on:** T-029
**Reviewed:** 2026-12-11 — new ticket from T-029. The shipped CLI cannot load the field checkpoint at all, so the documented entry point has never run the model every field report uses.

## Context

The T-029 demo could not use the shipped command: `octopus.cli.runtime` builds the YOLOX-only
`YoloDetector`, and libreyolo rejects the field model with `Checkpoint was trained with
model_family='rfdetr' but is being loaded into 'yolox'`. The demo therefore ran the shipped
`Pipeline` and `process_video` writer with the RF-DETR adapter used by the field reports, which
means every field result in this repository is reproducible but not reachable through the
documented user-facing entry point.

That is the difference between "the pipeline works" and "a user can run it", and the README now
says so explicitly. The fix is a detector-family selection in the CLI runtime plus a clear error
for a mismatched checkpoint, not a new pipeline.
[Real-inference demo](../docs/real-inference-demo.md) ·
[Runbook](../docs/runbook.md#process)
