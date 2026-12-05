# Implementation status

Octopath has a tested CPU implementation. Real model performance, calibration and release gates are pending reviewed data.

| Milestone | Status | Evidence |
| --- | --- | --- |
| M0 · Bootstrap | Complete on macOS arm64 | Fresh locked Python 3.12.9 environment, passing lint and type checks, and an FFprobe-validated H.264 doctor probe. `uv.lock` also resolves Linux CPU and CUDA variants. |
| M1 · Data | Acquisition complete for the pilot, training dataset blocked | Three CC BY 4.0 clips totaling 93.76 seconds from one conservative recording group. Pre-split validation reported zero fatal errors. The review queue contains three unannotated assets. |
| M2 · Detector | Backend verified, real training blocked | The 80-class Apache-licensed YOLOX-Nano checkpoint loads. An offline synthetic test exercised one training epoch, saved both checkpoints, reloaded the best one, and called the one-class inference adapter. |
| M3 · Tracking | Implementation verified on synthetic fixtures, field comparison blocked | Tests cover low-score recovery, independent state, scene resets and TrackEval inputs. Validation-only comparison is wired into the forecast training command. |
| M4 · Forecast | Implementation verified on synthetic fixtures, selection and calibration blocked | Causal history, baselines, GRU checkpoint round trip, masking and calibration applicability tests pass. No field estimator has been selected. |
| M5 · End to end | Synthetic gate complete, real inference pending | A 45-frame VFR test produced JSONL, Parquet, and a 2.25-second H.264 MP4. Independent replay reproduced the presentation timestamps. |
| M6 · Evaluation | Code available, field gates unverified | Test-set mAP, IDF1, HOTA, forecast errors, empirical coverage and CUDA throughput require a trained detector and reviewed held-out clips. Local diagnostics measured 30.0 FPS for decode plus upstream COCO inference only, over 140 measured frames at 1280×720 on an Apple M3 CPU. |
| M7 · Release | Pending | The training and test cohorts, field model artifacts, licensed real-inference demo and performance decision are pending. |

The pilot assets are in `data/raw/furvus-zenodo/`. Source provenance, checksums, quality results and the annotation queue are in `data/manifests/`. The preparation gate returned exit status 1 with `prepare requires reviewed labels on all train/val/test candidate assets`. The current three files share one group. An initial frozen split needs at least three reviewed independent groups and positives in train and validation. Forecast selection and evaluation require sufficiently long, reviewed test and validation sequences; uncertainty requires additional independent calibration groups. See [annotation.md](annotation.md) and [dataset.md](dataset.md).

## Verification commands and artifacts

```bash
git init --initial-branch=main
git remote add origin https://github.com/lucaskrantz/octopath
uv lock --check
UV_PROJECT_ENVIRONMENT=artifacts/verification/clean-venv uv sync --locked --extra ml --extra evaluation
uv run --no-sync octopus doctor
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
uv run --no-sync octopus data prepare --dataset data --seed 42
make lint typecheck
uv run --no-sync pytest -q --basetemp artifacts/verification/synthetic-tests
```

The test run passed 15 tests, with the opt-in licensed real-video and trained-detector test skipped. Test fixtures and outputs are in `artifacts/verification/synthetic-tests/`. The capability report, pre-split report, preparation failure, and upstream checkpoint timing are under `artifacts/verification/`. CPU and H.264 worked. macOS detected MPS, while the supported YOLOX paths use CPU or CUDA. This host has no CUDA. PyAV and OpenCV's macOS wheels warn about duplicate AVFoundation class names at import; file decoding and encoding passed the checks above.

The remote was configured locally. Repository publication is outside these verification steps. Linux CI and the Docker build are configured but have yet to run on a Linux host.
