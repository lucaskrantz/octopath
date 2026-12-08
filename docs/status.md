# Implementation status

Octopath has a tested CPU implementation. Real model performance, calibration and release gates are pending reviewed data. The implementation and local verification artifacts are recorded as of December 5, 2026.

| Milestone | Status | Evidence |
| --- | --- | --- |
| M0 · Bootstrap | Complete on macOS arm64 | Fresh locked Python 3.12.9 environment, passing lint and type checks, and an FFprobe-validated H.264 doctor probe. `uv.lock` also resolves Linux CPU and CUDA variants. |
| M1 · Data | Seven pilot drafts imported, training dataset blocked | 73 videos (4.61 GB, 44.1 minutes) from 27 verified sources and 1,600 iNaturalist photographs from 5 sources, 1,392 recording groups and 5.42 GB in total. Pre-split validation reports zero errors over 1,673 assets. Seven videos have drafts covering 81 sampled frames, with 78 positives and three explicit negatives. Preparation and training still require exhaustively reviewed labels. [Pilot drafts](annotation.md#seven-pilot-drafts) · [Route comparison](annotation-automation.md) |
| M2 · Detector | Backend verified, real training blocked | The 80-class Apache-licensed YOLOX-Nano checkpoint loads. An offline synthetic test exercised one training epoch, saved both checkpoints, reloaded the best one, and called the one-class inference adapter. |
| M3 · Tracking | Implementation verified on synthetic fixtures, field comparison blocked | Tests cover low-score recovery, independent state, scene resets and TrackEval inputs. Validation-only comparison is wired into the forecast training command. |
| M4 · Forecast | Implementation verified on synthetic fixtures, selection and calibration blocked | Causal history, baselines, GRU checkpoint round trip, masking and calibration applicability tests pass. No field estimator has been selected. |
| M5 · End to end | Synthetic gate complete, real inference pending | A 45-frame VFR test produced JSONL, Parquet, and a 2.25-second H.264 MP4. Independent replay reproduced the presentation timestamps. |
| M6 · Evaluation | Code available, field gates unverified | Test-set mAP, IDF1, HOTA, forecast errors, empirical coverage and CUDA throughput require a trained detector and reviewed held-out clips. Local diagnostics measured 30.0 FPS for decode plus upstream COCO inference only, over 140 measured frames at 1280×720 on an Apple M3 CPU. |
| M7 · Release | Pending | The training and test cohorts, field model artifacts, licensed real-inference demo and performance decision are pending. |

The pilot assets are in `data/raw/furvus-zenodo/`. Source provenance, checksums, the current validation report and the acquisition-time review queue are in `data/manifests/`. Bulk harvests are staged in `data/staging/` by `tools/harvest/stage.py` before `emit.py` registers them; the Wikimedia and iNaturalist staging runs are complete and [data requirements](dataset.md) records what was recovered. Both preparation and detector training still exit with status 1. Preparation requires reviewed labels, and detector training requires a frozen split. The initial split needs at least three reviewed independent recording groups, and detector training needs reviewed positives in train and validation. Forecast selection and evaluation require eligible time windows in reviewed sequences. Uncertainty needs enough eligible origins across the reserved calibration groups. [Annotation workflow](annotation.md) · [Data requirements](dataset.md)

## Verification commands and artifacts

```bash
uv lock --check
UV_PROJECT_ENVIRONMENT=artifacts/verification/clean-venv uv sync --locked --extra ml --extra evaluation
artifacts/verification/clean-venv/bin/octopus doctor
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
uv run --no-sync octopus data prepare --dataset data --seed 42
uv run --no-sync octopus train detector --config configs/detector.yaml \
  --dataset data --output artifacts/detector
make lint typecheck
artifacts/verification/clean-venv/bin/pytest -q --basetemp artifacts/verification/synthetic-tests-final
```

The full CPU suite passed 15 tests and skipped the opt-in real-video test. The core-only suite passed 12 tests, skipped two cases that require optional packages, and deselected the training and real-video cases.

| Local evidence | Artifact |
| --- | --- |
| CPU and H.264 capability on implementation commit `7f17ce0` | `artifacts/verification/doctor.json` |
| Pre-split validation and training blockers | `artifacts/verification/pre-split.json`, `artifacts/verification/prepare.stderr.log` and `artifacts/verification/detector-blocked.stderr.log` |
| Full CPU suite fixtures and outputs | `artifacts/verification/synthetic-tests-final/` |
| Core-only suite fixtures and outputs | `artifacts/verification/docs-core-tests/` |
| CPU decode and upstream COCO inference timing | `artifacts/verification/upstream-cpu-probe.json` |
| Gathered corpus, zero validation errors over 1,673 assets | `data/manifests/quality.json` and `data/manifests/media.json` |

These artifacts are local and excluded from Git. The Apple M3 host detected MPS and has no CUDA device. YOLOX uses the CPU or CUDA path. PyAV and OpenCV's macOS wheels emitted duplicate AVFoundation class warnings at import. File decoding and encoding passed verification.

Git `origin` points to `https://github.com/lucaskrantz/octopath`. The implementation commit is local. Linux CI and the Docker build remain unverified.
