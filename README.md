# Octopath

Octopath detects octopuses in underwater video, keeps track IDs across frames, and forecasts up to two seconds of bounding-box-centre motion in a stable image reference. It exports H.264 playback, frame records and Parquet trajectories.

The pipeline and CPU tests run locally. The acquired footage awaits reviewed annotations and additional recording groups before real training and held-out evaluation. See the [milestone status](docs/status.md) and [implementation spec](octopus-agent-spec.md).

## Quick start

Install Python 3.12 through [uv](https://docs.astral.sh/uv/), and install FFmpeg with FFprobe through your system package manager. The lock supports macOS arm64 and Linux x86-64. The `ml` extra selects CPU PyTorch on Linux. For Linux with a compatible NVIDIA driver, use `--extra cuda --extra evaluation` in place of `--extra ml --extra evaluation`.

```bash
uv sync --locked --extra ml --extra evaluation
uv run --no-sync octopus doctor
make check
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
```

Add independently recorded clips and stills with verified rights. Review the acquired assets using the [annotation protocol](docs/annotation.md), save the exports in `data/annotations/incoming`, and run the following from the repository root. Additional settings and resumption commands are in the [runbook](docs/runbook.md).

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

For baseline inference with a trained detector, pass `--forecast-model stationary`, `constant_velocity` or `kalman` in place of the forecaster and calibration options. For offline replay, point `octopus render` at the source video, `frames.jsonl`, and `run.json`. Replay works with the core installation alone.

## Reference

- [Dataset and licenses](docs/dataset.md)
- [Annotation protocol](docs/annotation.md)
- [Architecture and coordinate conventions](docs/architecture.md)
- [Evaluation and thresholds](docs/evaluation.md)
- [Runbook](docs/runbook.md)
