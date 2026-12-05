# Local runbook

Start with the [quick start](../README.md). Run commands inside the repository root. On systems with Docker and a compatible x86-64 image platform, build with `docker build -t octopath .` and mount inputs and work directories under `/work`. Installing without ML or evaluation extras supports acquisition, validation, replay and the network-free synthetic pipeline tests.

```bash
uv sync --locked
uv run --no-sync pytest -m 'not training and not real'
```

Use the identical config and artifact paths plus `--resume` after an interrupted detector or GRU training run. Detector training resumes from the backend's `training/weights/last.pt`. The GRU saves the model, optimizer and data-loader state at each epoch. Rerunning processing writes a separately numbered directory when the same configuration already has a run. Keep `run.json` with its corresponding records.

```bash
uv run --no-sync octopus render --input specimen.mp4 \
  --records outputs/<run-id>/frames.jsonl --metadata outputs/<run-id>/run.json \
  --output outputs/<run-id>/rerendered.mp4

uv run --no-sync octopus benchmark --input specimen.mp4 --config configs/pipeline.yaml \
  --detector artifacts/detector/best.pt --forecaster artifacts/forecaster \
  --output artifacts/evaluation/benchmark
```

Use `--render-preset diagnostic` for timestamp, track count, camera status and latency. Set `--preserve-audio` only when permitted by the source. If a selected forecast checkpoint is missing, `--baseline-fallback constant_velocity` can resume inference with an explicit uncalibrated baseline. Remove the calibration argument for a baseline fallback. An incompatible checkpoint, changed camera policy with calibration, or illegal forecast horizon exits with an error.
