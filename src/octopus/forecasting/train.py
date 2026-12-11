import random
from pathlib import Path

import numpy as np

from octopus.config import ForecastConfig, PipelineConfig
from octopus.datasets.manifest import Asset, load_manifest
from octopus.datasets.trajectories import Window, collect
from octopus.datasets.validate import require_ready
from octopus.detection.family import build_detector
from octopus.detection.yolo import resolve_device
from octopus.evaluation.forecasting import errors, forecast_metrics, mean
from octopus.evaluation.tracking import mot_metrics
from octopus.forecasting.baselines import Baseline, features
from octopus.io import checksum, fingerprint, provenance, read_json, write_json

BASELINES = ("stationary", "constant_velocity", "kalman")


def partition_validation(assets: list[Asset], seed: int) -> tuple[list[Asset], list[Asset]]:
    groups = sorted({a.recording_group_id for a in assets if a.media_type == "video"})
    random.Random(seed).shuffle(groups)
    count = max(1, round(0.35 * len(groups))) if len(groups) > 1 else 0
    calibration = set(groups[:count])
    return (
        [a for a in assets if a.recording_group_id not in calibration],
        [a for a in assets if a.recording_group_id in calibration],
    )


def contract(config: PipelineConfig) -> dict:
    settings = config.forecast.model_dump(mode="json")
    keys = (
        "sample_rate_hz",
        "observation_seconds",
        "prediction_seconds",
        "min_valid_history_fraction",
        "max_observation_gap_seconds",
        "minimum_confirmed_observations",
        "velocity_window_s",
        "process_noise",
        "measurement_noise",
        "hidden_size",
    )
    return {key: settings[key] for key in keys}


def check_detector_data(checkpoint: Path, data_hash: str) -> None:
    meta_path = checkpoint.parent / "selection.json"
    if not meta_path.is_file():
        raise ValueError(
            f"missing detector provenance at {meta_path}; use a trained Octopath checkpoint"
        )
    metadata = read_json(meta_path)
    if metadata.get("data_fingerprint") != data_hash or metadata.get("checkpoints", {}).get(
        checkpoint.name
    ) != checksum(checkpoint):
        raise ValueError("detector provenance disagrees with the frozen dataset or checkpoint hash")


def _loader(rows: list[Window], config: PipelineConfig, shuffle: bool):
    import torch

    cfg = config.forecast
    prior = Baseline("constant_velocity", cfg)
    rows = [r for r in rows if r.mask.any()]
    dataset = torch.utils.data.TensorDataset(
        torch.as_tensor(np.stack([features(r.history, r.diagonal) for r in rows])),
        torch.as_tensor(
            np.stack([prior.predict(r.history, r.diagonal) for r in rows]), dtype=torch.float32
        ),
        torch.as_tensor(np.stack([r.target for r in rows])),
        torch.as_tensor(np.stack([r.mask for r in rows])),
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(cfg.seed),
    )


def fit_gru(
    train: list[Window],
    val: list[Window],
    output: Path,
    config: PipelineConfig,
    data_hash: str,
    resume: bool,
) -> Path:
    import torch

    from octopus.forecasting.gru import GRU, architecture, masked_loss

    cfg = config.forecast
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = resolve_device(cfg.device)
    model = GRU(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    train_loader = _loader(train, config, True)
    generator = train_loader.generator
    assert generator is not None
    val_loader = _loader(val, config, False)
    best = float("inf")
    history = []
    best_path, last_path = output / "gru.pt", output / "gru-last.pt"
    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["architecture"] != architecture(cfg) or state["data_fingerprint"] != data_hash:
            raise ValueError("cannot resume GRU with different dataset or architecture")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best = min(record["val_loss"] for record in history)
        generator.set_state(state["loader_state"])
        torch.set_rng_state(state["rng"])

    def iterate(loader, train_mode: bool) -> float:
        model.train(train_mode)
        total_loss = count = 0
        with torch.set_grad_enabled(train_mode):
            for history_batch, prior, target, mask in loader:
                x, p, y, valid = (
                    value.to(device) for value in (history_batch, prior, target, mask)
                )
                loss = masked_loss(model(x, p), y, valid)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite GRU loss")
                if train_mode:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
                    optimizer.step()
                n = int(valid.sum().item())
                total_loss += n * loss.item()
                count += n
        return total_loss / count

    for epoch in range(len(history), cfg.max_epochs):
        train_loss, val_loss = iterate(train_loader, True), iterate(val_loader, False)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        artifact = {
            "architecture": architecture(cfg),
            "state_dict": model.state_dict(),
            "data_fingerprint": data_hash,
        }
        if val_loss < best:
            best = val_loss
            torch.save(artifact, best_path.with_suffix(".partial"))
            best_path.with_suffix(".partial").replace(best_path)
        torch.save(
            {
                **artifact,
                "optimizer": optimizer.state_dict(),
                "history": history,
                "loader_state": generator.get_state(),
                "rng": torch.get_rng_state(),
            },
            last_path.with_suffix(".partial"),
        )
        last_path.with_suffix(".partial").replace(last_path)
        write_json(output / "epochs.json", history)
        best_epoch = min(range(len(history)), key=lambda i: history[i]["val_loss"])
        if epoch - best_epoch >= cfg.patience:
            break
    return best_path


def save_windows(path: Path, rows: list[Window], config: PipelineConfig) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = [
        {
            "schema_version": 1,
            "sample_id": r.sample_id,
            "video_id": r.video_id,
            "recording_group_id": r.group,
            "track_id": r.gt_id,
            "origin_timestamp_s": r.origin_timestamp,
            "origin_xy": r.history.positions[-1].tolist(),
            "reference_diagonal": r.diagonal,
            "features": features(r.history, r.diagonal).tolist(),
            "target": r.target.tolist(),
            "observation_mask": r.history.valid.tolist(),
            "target_mask": r.mask.tolist(),
        }
        for r in rows
    ]
    temp = path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(data), temp)
    temp.replace(path)


def select_forecast_model(
    rows: list[Window], residuals: dict[str, np.ndarray], config: ForecastConfig
) -> dict:
    overall = {name: mean(values.ravel()) for name, values in residuals.items()}
    ranked = [
        (value, name) for name, value in overall.items() if name in BASELINES and value is not None
    ]
    if not ranked:
        raise ValueError("no scored deployment origins for forecast model selection")
    best_ade, baseline = min(ranked)
    cv, gru = residuals["constant_velocity"], residuals["gru"]
    paired = np.isfinite(cv) & np.isfinite(gru)
    moving = np.array([r.moving is True for r in rows])[:, None]
    stationary = np.array([r.moving is False for r in rows])[:, None]
    cv_moving, gru_moving = mean(cv[paired & moving]), mean(gru[paired & moving])
    stationary_gru = mean(gru[paired & stationary])
    stationary_baseline = mean(residuals[baseline][stationary[:, 0]].ravel())
    improvement = (
        (cv_moving - gru_moving) / cv_moving if cv_moving and gru_moving is not None else None
    )
    all_gru = overall["gru"]
    tolerance = config.noninferiority_fraction
    passed = (
        improvement is not None
        and improvement >= 0.10
        and all_gru is not None
        and all_gru <= best_ade * (1 + tolerance)
        and stationary_gru is not None
        and stationary_baseline is not None
        and stationary_gru <= stationary_baseline * (1 + tolerance)
    )
    return {
        "model": "gru" if passed else baseline,
        "best_baseline": baseline,
        "gru_promoted": passed,
        "paired_moving_origins": int((paired & moving).any(axis=1).sum()),
        "paired_moving_improvement": improvement,
        "minimum_moving_improvement": 0.10,
        "noninferiority_tolerance": tolerance,
        "gru_ade_normalized": all_gru,
        "best_baseline_ade_normalized": best_ade,
        "gru_stationary_ade_normalized": stationary_gru,
        "best_baseline_stationary_ade_normalized": stationary_baseline,
    }


def train_forecaster(
    root: Path, checkpoint: Path, output: Path, cfg: PipelineConfig, resume: bool = False
) -> dict:
    data_hash = require_ready(root, ("train", "val", "test"))
    check_detector_data(checkpoint, data_hash)
    _, assets = load_manifest(root)
    train_assets = [a for a in assets if a.split == "train"]
    validation, calibration = partition_validation(
        [a for a in assets if a.split == "val"], cfg.forecast.seed
    )
    train = collect(root, train_assets, cfg)
    oracle = collect(root, validation, cfg)
    if not all(any(row.mask.any() for row in cohort.windows) for cohort in (train, oracle)):
        raise ValueError(
            "insufficient reviewed sequential windows with future targets in train and selection validation"
        )
    detector = build_detector(checkpoint, cfg.detector)
    tracker_reports = {}
    deployed = {}
    tracker_configs = {}
    for backend in ("bytetrack", "botsort"):
        compared = cfg.model_copy(
            update={"tracker": cfg.tracker.model_copy(update={"backend": backend})}
        )
        tracker_configs[backend] = compared
        deployed[backend] = collect(root, validation, compared, detector)
        tracker_reports[backend] = mot_metrics(deployed[backend].mot)
    selected_tracker = max(tracker_reports, key=lambda mode: tracker_reports[mode].get("idf1", -1))
    deployed_cohort = deployed[selected_tracker]
    from octopus.forecasting.gru import Learned

    experiment_id = (
        "forecast-"
        + fingerprint([data_hash, detector.checkpoint_sha256, cfg.model_dump(mode="json")])[:16]
    )
    experiment = output / experiment_id
    experiment.mkdir(parents=True, exist_ok=True)
    if (experiment / "gru-last.pt").exists() and not resume:
        raise ValueError(f"forecast run exists at {experiment}; use --resume")
    save_windows(experiment / "train-windows.parquet", train.windows, cfg)
    save_windows(experiment / "validation-windows.parquet", oracle.windows, cfg)
    # Runtime tuning uses the deployed cohort. Oracle results are kept for diagnosis.
    if not any(row.mask.any() for row in deployed_cohort.windows):
        raise ValueError(
            "selected tracker has no deployed validation forecast windows with targets"
        )
    window_options = sorted({cfg.forecast.velocity_window_s, 0.4, 1.2})
    choices = {}
    for window in window_options:
        candidate = Baseline(
            "constant_velocity", cfg.forecast.model_copy(update={"velocity_window_s": window})
        )
        score = forecast_metrics(candidate, deployed_cohort, cfg.forecast)["all"]["ade_normalized"]
        if score is not None:
            choices[window] = score
    configured = tracker_configs[selected_tracker]
    if choices:
        tuned = cfg.forecast.model_copy(
            update={"velocity_window_s": min(choices, key=lambda win: choices[win])}
        )
        configured = configured.model_copy(update={"forecast": tuned})
    path = fit_gru(train.windows, oracle.windows, experiment, configured, data_hash, resume)
    fc = configured.forecast
    models = {name: Baseline(name, fc) for name in BASELINES}
    learned = Learned(path, fc, resolve_device(fc.device))
    candidates = {**models, "gru": learned}
    scores = {
        name: {
            "oracle": forecast_metrics(model, oracle, fc),
            "deployed": forecast_metrics(model, deployed_cohort, fc),
        }
        for name, model in candidates.items()
    }
    selection = select_forecast_model(
        deployed_cohort.windows,
        {name: errors(model, deployed_cohort.windows, fc) for name, model in candidates.items()},
        fc,
    )
    selected = selection["model"]
    manifest = {
        "schema_version": 1,
        "selection_id": experiment_id,
        "model": selected,
        "checkpoint": str(path.relative_to(output)) if selected == "gru" else None,
        "checkpoint_sha256": checksum(path) if selected == "gru" else None,
        "experimental_gru": str(path.relative_to(output)),
        "experimental_gru_sha256": checksum(path),
        "data_fingerprint": data_hash,
        "detector_sha256": detector.checkpoint_sha256,
        "forecast_contract": contract(configured),
        "tracker": configured.tracker.model_dump(mode="json"),
        "camera": configured.camera.model_dump(mode="json"),
        "detector_settings": {
            key: getattr(configured.detector, key)
            for key in ("confidence", "nms_iou", "input_size")
        },
        "selection_groups": sorted({a.recording_group_id for a in validation}),
        "calibration_groups": sorted({a.recording_group_id for a in calibration}),
        "scores": scores,
        "tracker_reports": tracker_reports,
        "validation_velocity_windows": choices,
        "gru_promoted": selection["gru_promoted"],
        "paired_moving_improvement": selection["paired_moving_improvement"],
        "noninferiority_tolerance": selection["noninferiority_tolerance"],
        "tolerance_basis": "Preconfigured maximum 5% relative ADE deterioration by default; checked on deployment histories.",
        "resolved_configuration": configured.model_dump(mode="json"),
        **provenance(),
    }
    write_json(experiment / "selection.json", manifest)
    write_json(output / "selection.json", manifest)
    return manifest
