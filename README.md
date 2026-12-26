# Octopath

Octopath detects octopuses in underwater video, keeps track IDs across frames, and forecasts up to two seconds of bounding-box-centre motion in a stable image reference. It exports H.264 playback, frame records and Parquet trajectories.

The CPU pipeline, detector training and independent replay have been verified with synthetic data and with one licensed wild clip processed end to end; the `octopus process` entry point still loads YOLOX-Nano checkpoints only. The local dataset holds 73 videos from 27 verified sources across 49 recording groups (4.61 GB, 44 minutes) plus 1,600 iNaturalist photographs, 5.42 GB and 1,673 assets in total. The first YOLOX-Nano detector run used the agent-reviewed video cohort. [Detector results](docs/detector-pilot.md) · [Reviewed cohort](docs/annotation.md#first-reviewed-cohort) · [Annotation route comparison](docs/annotation-automation.md) · [Milestone status](docs/status.md) · [Implementation spec](octopus-agent-spec.md)

## Quick start

Install Python 3.12 through [uv](https://docs.astral.sh/uv/), and install FFmpeg with FFprobe through your system package manager. The lock supports macOS arm64 and Linux x86-64. The `ml` extra selects CPU PyTorch on Linux. For Linux with a compatible NVIDIA driver, use `--extra cuda --extra evaluation` in place of `--extra ml --extra evaluation`. For RF-DETR checkpoints, add `--extra rfdetr`.

```bash
uv sync --locked --extra ml --extra evaluation
uv run --no-sync octopus doctor
make check
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
```

Prepare the first reviewed cohort and use it for the initial detector run. [Cohort and verification](docs/annotation.md#first-reviewed-cohort)

```bash
uv run --no-sync python tools/annotate/reviewed/install.py --source data --output data/reviewed-pilot
uv run --no-sync octopus data prepare --dataset data/reviewed-pilot --seed 42
uv run --no-sync octopus train detector --config configs/detector.yaml \
  --dataset data/reviewed-pilot --output artifacts/detector
```

For a custom dataset, register recordings with verified rights and import annotations before preparing the dataset. Forecasting and calibration require eligible training, validation and calibration groups. In the commands below, set `--dataset` to the root of that prepared dataset. [Dataset setup](docs/dataset.md) · [Annotation protocol](docs/annotation.md)

```bash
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

- [Documentary source registry and worker queue](docs/harvest.md) · [Visual discovery workers](docs/discovery.md) · [Verified harvest exports](docs/harvest-export.md)
- [Dataset and licenses](docs/dataset.md)
- [Annotation protocol](docs/annotation.md)
- [Architecture and coordinate conventions](docs/architecture.md)
- [Evaluation and thresholds](docs/evaluation.md)
- [Runbook](docs/runbook.md)
- [Milestone status and verification](docs/status.md)
