# Local runbook

Start with the [quick start](../README.md) and run commands from the repository root. The core installation supports acquisition, validation, independent replay and the network-free synthetic pipeline tests.

```bash
uv sync --locked
uv run --no-sync pytest -m 'not training and not real'
```

For Docker, target Linux x86-64 with `docker build --platform linux/amd64 -t octopath .`. Mount datasets and outputs at subpaths such as `/work/data` and `/work/outputs` to keep the image's environment under `/work` available. [Platform verification](status.md)

The image installs the `ml`, `rfdetr` and `evaluation` extras, so `docker run --rm octopath doctor` works and the container can load a field RF-DETR checkpoint. It was built and exercised on Linux x86-64 with 4 vCPUs and no GPU: the image is about 3.05 GiB, `doctor` exits 0, and processing a generated synthetic clip writes `frames.jsonl`, `trajectories.parquet`, `summary.json` and an H.264 `annotated.mp4`. Mount checkpoints from the host; nothing from `data/` is baked into a layer. [Container evidence](../tools/annotate/evidence/docker-image-report.json)

## Install the RF-DETR detector

An RF-DETR checkpoint needs libreyolo's optional RF-DETR dependencies, which the core install omits. The `rfdetr` extra adds them in one command, pinned to the same `torch==2.8.0` build as `ml`:

```bash
uv sync --locked --extra ml --extra rfdetr --extra evaluation
```

On Linux the extra uses the CPU PyTorch build, the way `ml` does, and declares the conflict with `cuda`, so the locked RF-DETR install is CPU-only. The extra installs `transformers==5.4.0` through `libreyolo[rfdetr]`, so no package is installed by hand.

## Resume training

Use the same dataset, config and artifact paths plus `--resume` after an interrupted detector or GRU training run. Detector training resumes from the experiment's `training/weights/last.pt`. The GRU saves the model, optimizer and data-loader state at each epoch. Keep the detector's `selection.json` alongside the detector checkpoint for forecast training, calibration and evaluation.

## Replay and benchmark

`process` prints the run directory and uses a numbered suffix for repeated runs with the same configuration. Set `octopath_run` to that directory. Replay checks the source video's checksum and uses `frames.jsonl` with the corresponding `run.json`.

```bash
octopath_run='outputs/run-0123456789abcdef'
uv run --no-sync octopus render --input specimen.mp4 \
  --records "$octopath_run/frames.jsonl" --metadata "$octopath_run/run.json" \
  --output "$octopath_run/rerendered.mp4"

uv run --no-sync octopus benchmark --input specimen.mp4 --config configs/pipeline.yaml \
  --detector artifacts/detector/best.pt --forecaster artifacts/forecaster \
  --output artifacts/evaluation/benchmark
```

Use `--render-preset diagnostic` with `process` or `benchmark` for timestamp, track count, camera status and latency. Set `--preserve-audio` only when permitted by the source. If selected forecast files are missing, pass `--baseline-fallback constant_velocity` and omit `--calibration` to process with an uncalibrated baseline. An incompatible checkpoint, changed camera policy with calibration, or invalid forecast horizon exits with an error.

`detector.model` selects the detector family, and every command that loads a detector reads it: `yolox-nano` is the default, and an RF-DETR checkpoint needs `--detector-model rfdetr-nano` on `process` and `benchmark` or `detector.model: rfdetr-nano` in the pipeline config. A checkpoint trained with another family exits with the trained family, the configured kind and the setting to change rather than a loader error; RF-DETR checkpoints also need the `rfdetr` extra, installed as [above](#install-the-rf-detr-detector).

## Run the optional real-video test

Once you have licensed footage and a trained detector, point the opt-in test at both files.

```bash
OCTOPUS_REAL_VIDEO=specimen.mp4 OCTOPUS_REAL_CHECKPOINT=artifacts/detector/best.pt \
  uv run --no-sync pytest -m real
```
