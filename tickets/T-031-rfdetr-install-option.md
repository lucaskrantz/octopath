# T-031 — Make the RF-DETR detector an installable option

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M5
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/runbook.md
**Done when:** A single documented install command yields an environment in which `octopus process --detector-model rfdetr-nano` loads a field checkpoint with no hand-installed packages, and the lockfile resolves that environment on every platform the project already supports.
**Verify:** Record the new extra or dependency group in `pyproject.toml`, the regenerated `uv.lock` entry and its hash, the install command, and a fresh-environment run of `octopus process` with the RF-DETR checkpoint writing all four artifacts. Confirm `uv lock --check` passes, `make check` passes, the YOLOX default install is unchanged in size and behaviour, and CI resolves both environments.
**Depends on:** T-030
**Reviewed:** 2026-12-11 — new ticket from T-030. Dispatch works but the detector still needs a hand-installed package that `uv sync` prunes, so the CLI is not installable as shipped.

## Context

T-030 made `octopus process` dispatch to the RF-DETR detector, but left the dependency gap where it
was: `transformers==5.4.0` is required by RF-DETR's DINOv2 backbone and is deliberately absent from
`uv.lock`, so the detector only works after a hand-installed package that `uv sync` silently prunes
on the next run. The CLI now fails with an actionable message instead of a traceback, which is a
strict improvement over an opaque loader error, but it is not an installable product.

The reason this needs its own ticket rather than a quick edit: adding the extra regenerates
`uv.lock`, which the project pins deliberately and CI verifies with `uv lock --check`.
[Runbook](../docs/runbook.md) · [Real-inference demo](../docs/real-inference-demo.md)
