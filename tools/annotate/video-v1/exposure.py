"""Fit the registered T-045 exposure diagnostic against the frozen T-044 archive."""

import argparse
from pathlib import Path

from compare import VERIFY, checksum, prepare, read_json, require, rf, write_json
from report import report

REFERENCE = "2831214c2427cf502cf285fca75e9c13955dde7be93f9a8a235c65ae28ab5e47"


def original(root, archive):
    frozen = VERIFY / "report.json"
    require(checksum(frozen) == REFERENCE, "T-044 reference changed")
    result = report(root, archive / "pool", archive / "experiment")
    require(result == read_json(frozen), "T-044 archive does not reproduce the published result")
    return result


def fit(root, archive, output):
    reference = original(root, archive)
    target = prepare(root, archive / "pool", output)
    require(read_json(output / "ledger.json") == reference["ledger"], "T-044 inventory mismatch")
    initial = root / "pretrained/rf-detr-nano.pth"
    require(checksum(initial) == reference["initial_checkpoint_sha256"], "initializer changed")
    run = output / "fit"
    result = rf.fit_rf(target, initial, run, epochs=30, batch=4, seed=42)
    write_json(run / "run.json", result)
    require(result["completed_epochs"] == 30, "incomplete fit")
    checkpoint = run / "training/weights/last.pt"
    require(rf.torch_load(checkpoint)["ema_updates"] == 900, "wrong budget")
    rf.score_development(root / "field-v1", checkpoint, output / "development")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    fit(args.root, args.archive, args.output)
