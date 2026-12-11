# T-037 — Verify and fix the Docker image on Linux x86-64

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-11
**Milestone:** M7
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/runbook.md
**Done when:** `docker build --platform linux/amd64 -t octopath .` succeeds on Linux x86-64, the resulting image runs `octopus doctor` cleanly, and a container runs the pipeline end to end on a synthetic clip to produce `frames.jsonl`, `trajectories.parquet`, `summary.json` and an H.264 `annotated.mp4`, with the image's detector coverage — including whether the field RF-DETR model can load — documented and either working or explicitly refused with an actionable message.
**Verify:** Record the base image digests, the build log, the image size, the `octopus doctor` output, the container's resolved package set, and the four artifact hashes from the end-to-end run on a generated synthetic clip. Add a CI job that builds the image so the claim stops being unverifiable, and confirm `make check` passes. Confirm the image does not require the corpus and that no dataset is baked into a layer.
**Depends on:** T-031
**Reviewed:** 2026-12-11 — new ticket from T-031. The image build has never been run, the Dockerfile predates the rfdetr extra, and no CI job covers it.

## Context

`docs/status.md` still says "Linux CI and the Docker build remain unverified", and the runbook
documents `docker build --platform linux/amd64 -t octopath .` as a supported route. Nobody has ever
executed it, so the Dockerfile is an untested claim about the project's container path.

Two things are already visibly wrong and must be settled by this ticket:

1. `uv sync --locked --no-dev --extra ml --extra evaluation` in the image does **not** install the
   `rfdetr` extra, so the shipped image cannot load the field detector — the model every field
   report uses — even though `octopus process --detector-model rfdetr-nano` is now supported by the
   code. Decide whether the image carries the extra by default, offers a build argument or a second
   stage, or refuses the field detector with a clear message, and document the choice.
2. No CI job builds the image, so a regression in the Dockerfile is invisible.

The environment for this work is a 4 vCPU, 5 GiB RAM, GPU-less Linux box with Docker available and
**no corpus** — so the end-to-end run must use a synthetic clip generated with ffmpeg, and the image
must not need `data/`. Builds are memory-sensitive at this size; run them one at a time and keep the
log in a tmux session named after this ticket.
[Runbook](../docs/runbook.md) · [Milestone status](../docs/status.md)
