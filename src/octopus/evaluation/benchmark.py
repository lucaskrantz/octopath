import platform
from collections.abc import Callable
from pathlib import Path

from octopus.io import provenance, read_json, write_json
from octopus.pipeline import Pipeline, process_video


def benchmark(
    source: Path, root: Path, factory: Callable[[], Pipeline], metadata: dict, warmup_frames: int
) -> dict:
    runs = {}
    for mode, visualize in (("inference", False), ("with_rendering", True)):
        run = process_video(
            source, root / mode, factory(), metadata, visualize, warmup_frames=warmup_frames
        )
        runs[mode] = {
            "run_path": str(run),
            **read_json(run / "summary.json"),
            "decoder": read_json(run / "run.json")["decoder"],
        }
    rate = runs["inference"]["post_warmup_fps"]
    is_cuda = metadata.get("device") == "cuda"
    report = {
        "schema_version": 1,
        "hardware": platform.platform(),
        "processor": platform.processor(),
        "device": metadata.get("device"),
        "precision": "float32",
        "batch_size": 1,
        "warmup_frames": warmup_frames,
        "warmup_policy": "exclude first N decoded frames; retain tracking state",
        "cuda_target_15fps": rate >= 15 if is_cuda and rate is not None else None,
        "runs": runs,
        **provenance(),
    }
    write_json(root / "benchmark.json", report)
    return report
