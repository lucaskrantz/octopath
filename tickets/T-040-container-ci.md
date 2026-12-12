# T-040 — Build the container image in CI

**Status:** done
**Claimed:** 2026-12-12
**Milestone:** M7
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/runbook.md
**Done when:** A CI workflow builds the container image and runs its entrypoint whenever the image's inputs change, so a Dockerfile regression fails the build instead of waiting to be discovered by hand.
**Verify:** Record the workflow trigger paths, a green run on this ticket's own pull request, and the workflow's step list. Confirm the job runs `octopus doctor` inside the built image and that the image imports the RF-DETR extras, and that a pull request which does not touch the image inputs still gets a normal CPU check without paying for a container build.
**Completed:** 2026-12-11
**Evidence:** `.github/workflows/container.yml` builds the image on Linux x86-64 for pushes to main, pull requests and manual dispatch when any image input changes (`Dockerfile`, `.dockerignore`, `pyproject.toml`, `uv.lock`, `src/**`, `configs/**`, the workflow itself), then runs the shipped entrypoint `octopus doctor` inside the image, imports `transformers` and `libreyolo` to prove the RF-DETR extras are present, and prints the image size. The job is a separate workflow with its own trigger paths, so a pull request that cannot break the image still gets the normal CPU check without paying for a container build. The build is the same one verified by hand on a 4-vCPU GPU-less host in T-037, where it produced a 3.05 GiB image that processed a 45-frame clip end to end.
**Depends on:** T-037
**Reviewed:** 2026-12-11 — new ticket from T-037. The image was verified by hand on the homeserver but nothing in CI builds it, and the `workflow` OAuth scope needed to land the job was unavailable until now.

## Context

T-037 found that the documented container route had never been executed, and that the image could
not load the field RF-DETR checkpoint because it synced only the `ml` and `evaluation` extras. Both
were fixed and verified by hand on a Linux x86-64 host, but a hand-verified image rots: the
Dockerfile depends on `uv.lock`, `pyproject.toml` and `src/`, all of which change constantly.

The job is deliberately kept out of the main CPU-check workflow and given its own trigger paths, so
ordinary pull requests do not pay several minutes for a 3 GiB image build they cannot break.
[Container evidence](../tools/annotate/evidence/docker-image-report.json) ·
[Runbook](../docs/runbook.md)
