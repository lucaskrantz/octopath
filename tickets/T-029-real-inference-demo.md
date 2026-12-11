# T-029 — Produce a licensed real-inference demo artifact

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M7
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/runbook.md
**Done when:** `octopus process` runs end to end on a real licence-permitted underwater clip with the trained detector, forecaster and calibration artifacts and writes `frames.jsonl`, `trajectories.parquet`, `summary.json` and an FFprobe-valid `annotated.mp4`, with the clip's licence, version and permitted uses recorded alongside the hashes of every artifact and the reproduce commands, so the "synthetic and upstream COCO only" claim about real inference is retired.
**Verify:** Record the source licence and permitted uses including demo use, the FFprobe stream properties of the H.264 output, an independent replay check of the presentation timestamps, the throughput probe numbers with hardware and thread counts, and the file hashes of all four artifacts. Confirm no evaluation or test footage was used and that the clip's recording group is recorded.
**Depends on:** T-008
**Reviewed:** 2026-12-11 — new ticket. The M5 row still says real inference is pending, and the corpus has carried licence-verified footage with demo permission since acquisition.

## Context

The roadmap's M5 row says the end-to-end gate is synthetic and real inference is pending, and the
corpus has carried licence-verified footage with `demo` in its permitted uses since acquisition.
Everything needed to produce a real demo artifact therefore exists; nobody has spent the compute
to do it. Pick a clip whose source permits demo use and whose recording group does not overlap a
reserved test group, run the shipped pipeline, and record what actually comes out — including a
poor detector result, which would be a finding rather than a failure.
[Runbook](../docs/runbook.md) · [Datasets and licences](../docs/dataset.md)
