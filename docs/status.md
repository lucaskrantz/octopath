# Implementation status

Octopath has a tested CPU implementation. The first YOLOX-Nano detector run finished on December 9, 2026, using the agent-reviewed pilot cohort. The first field development audit measured tracking and camera-reference error. The first reserved forecast evaluation measured availability and reviewed-history error. Two supplemental-data ablations now bound the detector recipe: reviewed stills traded precision for recall, and reviewed hard clips cost most of the confidence-0.50 recall and every matched forecast-ready history. Deployed forecast error, usable calibration and release gates remain pending.

| Milestone | Status | Evidence |
| --- | --- | --- |
| M0 · Bootstrap | Complete on macOS arm64 | Fresh locked Python 3.12.9 environment, passing lint and type checks, and an FFprobe-validated H.264 doctor probe. `uv.lock` also resolves Linux CPU and CUDA variants. |
| M1 · Data | Initial reviewed cohort prepared; assisted annotation routes measured | The acquired corpus contains 73 videos and 1,600 iNaturalist photographs. Seven pilot drafts precede the first reviewed cohort, which covers 1,091 decoded frames and freezes one independent group per split with zero validation errors. The SAM 2.1 pilot scored both assisted drafting routes on the frozen pilot and on independently reviewed development excerpts: neither passed the interior and boundary IoU rule at once, the 12-frame timing could not establish a review saving at comparable quality, and the corpus supplies empty-interval negatives from only one recording group. [Reviewed cohort](annotation.md#first-reviewed-cohort) · [SAM 2.1 pilot](sam-annotation-pilot.md) A [field-v2 benchmark](field-v2.md) now freezes an unspent reserved split of three independent groups, including the only untrained wild static-camera group, so the next detector can be measured on data no prior run has seen. The [documentary sampler](harvest.md#documentary-coverage) queued 501 sheets from two episodes. The [discovery pilot](discovery.md#social-life-pilot) reviewed two original sheets and four dense rechecks, leaving 499 original sheets. Two Codex reviewers produced [one draft, two abstentions and one overlay exclusion](keyframe-annotation.md) across four clips. A [24-frame propagation reference](propagation-references.md) now separates two endpoints from three scoring frames. |
| M2 · Detector | Supplemental-data ablations measured; video-only recipe holds | RF-DETR Nano led the field development comparison. Reviewed underwater stills raised recall at a precision cost. Overlaid hard clips cut confidence-0.50 recall to 4.81%, but with the overlay painted out the same frames recover to 34.13% at that checkpoint and 48.56% at the final epoch, so the overlay explained most of the loss. Seed bounds now close the comparison: the residual recall gap holds in every seed and is wider than first reported (median −16 boxes), the confidence-0.10 camouflage gain does not survive (zero camouflage matches in all nine supplemented fits), and the apparent 540-update advantage was a single-seed artefact. Empty-interval negatives drove empty-frame false positives to zero only by suppressing detections. [Detector comparison](field-detectors.md) · [Stills ablation](field-stills.md) · [Hard-clip ablation](field-hard-clips.md) · [Overlay-free repeat](field-hard-clip-overlays.md) · [Checkpoint selection](field-checkpoint-selection.md) · [Empty-interval negatives](field-empty-intervals.md) · [Seed variance](field-hard-clip-seed-variance.md) · [Overlay-free seed variance](field-overlay-free-seed-variance.md) A controlled test of deployment-like static coverage failed outright: adding 23 reviewed seabed frames cut development AP50 from 71.08% to 34.91% and left the held-out static read at 0.34%, because all 18 static-camera groups in the corpus are laboratory or aquarium footage. Adding 83 [documentary frames](documentary-comparison.md) at 270 matched updates lowered development AP50 from 71.86% to 51.24% on Linux. |
| M3 · Tracking | Field development audit complete | ByteTrack and BoT-SORT tied. The [audit](field-tracking.md) selects ByteTrack and per-clip camera modes. None of the matched pilot tracks had a forecast-ready history. |
| M4 · Forecast | Field estimator selected, test availability measured | Constant velocity with 0.8 seconds of velocity history led development baselines. Zero of 83 reserved requests had a matched forecast and the calibration fold yielded zero residuals. [Field forecast benchmark](field-forecasts.md) |
| M5 · End to end | Synthetic gate, one licensed real-inference run and detector-family dispatch complete | A 45-frame VFR test produced JSONL, Parquet and a 2.25-second H.264 MP4 with independent replay. One licensed wild clip then ran end to end: four artifacts, a replay-identical MP4, a 6 µs maximum presentation-timestamp error and 4.46 FPS on CPU with a 69% miss rate on camouflaged frames. `octopus process` now dispatches to either detector family and reproduces that run through the documented entry point alone, with an actionable error for a mismatched checkpoint; RF-DETR still needs a hand-installed package. [Real-inference demo](real-inference-demo.md) |
| M6 · Evaluation | Final-test gates measured on the reserved split; both fail and the forecast gate is unmeasurable | The one allowed spend of the two reserved test groups measured mAP@0.50 at 29.66% against the 0.75 target and IDF1 at 13.62% against the 0.80 target, with 35 of 443 reference instances matched. The development series overstated AP50 by 41.42 points: the brooding clip alone reaches 77.80% while the 278 bait-camera boxes reach 11.93%, so the shortfall is domain coverage and calibration rather than the tracking backend. Deployed forecast error and coverage are null at every horizon because 0 of 28 eligible origins produced a forecast and the split assigns one calibration group against five required. The split is spent and cannot be re-tuned. [Final-test gates](field-test-gates.md) · [Forecast test gates](field-forecast-test-gates.md) · [Evaluation protocol](evaluation.md) |

The full corpus and its acquisition manifests are under `data`. Bulk harvests are staged under `data/staging` before registration. The reviewed cohort can be installed from the acquired footage into `data/reviewed-pilot` and prepared with seed 42. Forecast selection and evaluation require eligible time windows in reviewed sequences. Uncertainty needs enough eligible origins across the reserved calibration groups. [Reviewed cohort](annotation.md#first-reviewed-cohort) · [Data requirements](dataset.md)

## Verification commands and artifacts

```bash
uv lock --check
UV_PROJECT_ENVIRONMENT=artifacts/verification/clean-venv uv sync --locked --extra ml --extra evaluation
artifacts/verification/clean-venv/bin/octopus doctor
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
uv run --no-sync python tools/annotate/reviewed/install.py --source data --output data/reviewed-pilot
uv run --no-sync octopus data prepare --dataset data/reviewed-pilot --seed 42
make lint typecheck
artifacts/verification/clean-venv/bin/pytest -q --basetemp artifacts/verification/synthetic-tests-final
```

The full CPU suite passed 15 tests and skipped the opt-in real-video test. The core-only suite passed 12 tests, skipped two cases that require optional packages, and deselected the training and real-video cases.

| Local evidence | Artifact |
| --- | --- |
| CPU and H.264 capability on implementation commit `7f17ce0` | `artifacts/verification/doctor.json` |
| Historical pre-split validation and training blockers | `artifacts/verification/pre-split.json`, `artifacts/verification/prepare.stderr.log` and `artifacts/verification/detector-blocked.stderr.log` |
| Full CPU suite fixtures and outputs | `artifacts/verification/synthetic-tests-final/` |
| Core-only suite fixtures and outputs | `artifacts/verification/docs-core-tests/` |
| CPU decode and upstream COCO inference timing | `artifacts/verification/upstream-cpu-probe.json` |
| Gathered corpus, zero validation errors over 1,673 assets | `data/manifests/quality.json` and `data/manifests/media.json` |

These artifacts are local and excluded from Git. The Apple M3 host detected MPS and has no CUDA device. YOLOX uses the CPU or CUDA path. PyAV and OpenCV's macOS wheels emitted duplicate AVFoundation class warnings at import. File decoding and encoding passed verification.

Git `origin` points to `https://github.com/lucaskrantz/octopath`. The implementation commit is local. Linux CI and the Docker build remain unverified.
