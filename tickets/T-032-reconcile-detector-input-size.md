# T-032 — Reconcile the detector input size between the CLI and the field reports

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M5
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/real-inference-demo.md
**Done when:** The CLI run and the field-v1 report tables score the same detector at the same input resolution, either by reporting a `detector.input_size: 384` configuration the CLI honours or by re-measuring the tables at 416, and the real-inference demo's behaviour numbers are labelled with the resolution they were measured at.
**Verify:** Record the resolved `input_size` in both the CLI run record and the report evidence, the checkpoint digest for each, and the detection counts before and after reconciliation. Confirm `make check` passes and that no published field-v1 number changes without its own committed re-measurement.
**Depends on:** T-030, T-029
**Reviewed:** 2026-12-11 — new ticket from T-030. The CLI honours the configured 416-pixel input while every field-v1 table was measured at 384.

## Context

T-030's CLI run honoured `DetectorConfig.input_size`, which defaults to 416, while every field-v1
report from T-012 onward used 384 through the out-of-tree adapter. The demo document therefore
contains behaviour tables measured at 384 beside a CLI run measured at 416, and a reader comparing
them is comparing two operating points without being told. T-030 recorded the discrepancy rather
than papering over it; this ticket closes it.
[Real-inference demo](../docs/real-inference-demo.md) ·
[Detector comparison](../docs/field-detectors.md)
