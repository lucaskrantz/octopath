# Octopath

Octopath detects octopuses in underwater video, keeps track IDs across frames, and forecasts up to two seconds of bounding-box-centre motion in a stable image reference. It exports H.264 playback, frame records and Parquet trajectories.

The CPU pipeline, detector training and independent replay have been verified with synthetic data. The local dataset holds 63 videos from 24 verified sources across 46 recording groups, 2.15 GB of footage spanning 39 minutes, plus three CC BY 4.0 pilot clips. Real training and evaluation need reviewed annotations on that footage. [Milestone status](docs/status.md) · [Implementation spec](octopus-agent-spec.md)

## Quick start

Install Python 3.12 through [uv](https://docs.astral.sh/uv/), and install FFmpeg with FFprobe through your system package manager. The lock supports macOS arm64 and Linux x86-64. The `ml` extra selects CPU PyTorch on Linux. For Linux with a compatible NVIDIA driver, use `--extra cuda --extra evaluation` in place of `--extra ml --extra evaluation`.

```bash
uv sync --locked --extra ml --extra evaluation
uv run --no-sync octopus doctor
make check
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
```

Register additional recordings and stills with verified rights, then review and export annotations into `data/annotations/incoming`. The commands below require at least three reviewed recording groups to create the split, reviewed positives in train and validation for detector training, and eligible training and validation sequences for forecast selection. [Dataset setup](docs/dataset.md) · [Annotation protocol](docs/annotation.md)

```bash
uv run --no-sync octopus data import --input data/annotations/incoming --dataset data
uv run --no-sync octopus data prepare --dataset data --seed 42
uv run --no-sync octopus data validate --dataset data --require-splits
uv run --no-sync octopus train detector --config configs/detector.yaml \
  --dataset data --output artifacts/detector
uv run --no-sync octopus train forecaster --config configs/forecast.yaml \
  --pipeline-config configs/pipeline.yaml --dataset data \
  --detector artifacts/detector/best.pt --output artifacts/forecaster
uv run --no-sync octopus calibrate --config configs/forecast.yaml \
  --pipeline-config configs/pipeline.yaml --dataset data \
  --detector artifacts/detector/best.pt --forecaster artifacts/forecaster \
  --output artifacts/calibration
uv run --no-sync octopus evaluate --dataset data --split test --config configs/pipeline.yaml \
  --detector artifacts/detector/best.pt --forecaster artifacts/forecaster \
  --calibration artifacts/calibration --output artifacts/evaluation
uv run --no-sync octopus process --input specimen.mp4 --output outputs \
  --config configs/pipeline.yaml --detector artifacts/detector/best.pt \
  --forecaster artifacts/forecaster --calibration artifacts/calibration \
  --camera-mode auto --predict-horizon 2.0 --visualize
```

`process` prints the run directory containing `frames.jsonl`, `trajectories.parquet`, `summary.json` and, with `--visualize`, `annotated.mp4`. For an explicit baseline, pass one of `--forecast-model stationary`, `--forecast-model constant_velocity`, or `--forecast-model kalman` and omit the forecaster and calibration options. All inference modes require a trained detector. Independent replay works with the core installation. [Run and replay commands](docs/runbook.md)

## Reference

- [Dataset and licenses](docs/dataset.md)
- [Annotation protocol](docs/annotation.md)
- [Architecture and coordinate conventions](docs/architecture.md)
- [Evaluation and thresholds](docs/evaluation.md)
- [Runbook](docs/runbook.md)
- [Milestone status and verification](docs/status.md)
