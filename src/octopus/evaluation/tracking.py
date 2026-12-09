from pathlib import Path

import numpy as np

from octopus.io import atomic_text
from octopus.tracking.association import associate
from octopus.types import Box, iou


class MOTSequence:
    def __init__(self):
        self.ground_truth: list[dict[int, Box]] = []
        self.predicted: list[dict[int, Box]] = []
        self.timestamps: list[tuple[int, float]] = []
        self.previous: dict[int, int] = {}
        self.last_correspondence: dict[int, int] = {}
        self.identity_switches = 0

    def add(
        self,
        frame: int,
        timestamp: float,
        truth: dict[int, Box],
        predicted: dict[int, Box],
        ignored: list[Box],
        threshold: float = 0.5,
    ) -> dict[int, int]:
        clean = {
            key: box
            for key, box in predicted.items()
            if any(iou(box, gt) >= threshold for gt in truth.values())
            or not any(iou(box, gt) >= threshold for gt in ignored)
        }
        self.ground_truth.append(truth)
        self.predicted.append(clean)
        self.timestamps.append((frame, timestamp))
        scores = similarities(truth, clean)
        ground_ids, prediction_ids = list(truth), list(clean)
        continuity = np.array(
            [[self.previous.get(gt) == pr for pr in prediction_ids] for gt in ground_ids],
            dtype=float,
        ).reshape(scores.shape)
        pairs = associate(scores + continuity, scores >= threshold)
        self.previous = {ground_ids[i]: prediction_ids[j] for i, j in pairs}
        for gt, pr in self.previous.items():
            if gt in self.last_correspondence and self.last_correspondence[gt] != pr:
                self.identity_switches += 1
            self.last_correspondence[gt] = pr
        return dict(self.previous)

    def discontinuity(self) -> None:
        self.previous.clear()

    def trackeval_data(self) -> dict:
        gt_map, pr_map = (
            {v: i for i, v in enumerate(sorted(set().union(*frames)))}
            for frames in (self.ground_truth, self.predicted)
        )
        return {
            "gt_ids": [
                np.array([gt_map[key] for key in row], dtype=int) for row in self.ground_truth
            ],
            "tracker_ids": [
                np.array([pr_map[key] for key in row], dtype=int) for row in self.predicted
            ],
            "num_gt_ids": len(gt_map),
            "num_tracker_ids": len(pr_map),
            "num_timesteps": len(self.timestamps),
            "num_gt_dets": sum(map(len, self.ground_truth)),
            "num_tracker_dets": sum(map(len, self.predicted)),
            "similarity_scores": [
                similarities(a, b) for a, b in zip(self.ground_truth, self.predicted, strict=True)
            ],
        }

    def export(self, output: Path) -> None:
        def mot_rows(frames: list[dict[int, Box]], offset: int) -> str:
            return "".join(
                f"{frame + 1},{track + offset},{x1},{y1},{x2 - x1},{y2 - y1},1,1,1\n"
                for (frame, _), row in zip(self.timestamps, frames, strict=True)
                for track, (x1, y1, x2, y2) in row.items()
            )

        atomic_text(output / "gt.txt", mot_rows(self.ground_truth, 1))
        atomic_text(output / "predictions.txt", mot_rows(self.predicted, 0))
        atomic_text(
            output / "timestamps.csv",
            "frame_index,timestamp_s\n" + "".join(f"{i},{t:.12g}\n" for i, t in self.timestamps),
        )


def similarities(truth: dict[int, Box], predicted: dict[int, Box]) -> np.ndarray:
    return np.array(
        [[iou(a, b) for b in predicted.values()] for a in truth.values()], dtype=float
    ).reshape(len(truth), len(predicted))


def mot_metrics(sequences: dict[str, MOTSequence]) -> dict:
    try:
        from trackeval.metrics import CLEAR, HOTA, Identity
    except ImportError as error:
        raise ValueError("MOT evaluation needs uv sync --extra evaluation --extra ml") from error
    if not any(sequence.timestamps for sequence in sequences.values()):
        return {"available": False, "reason": "no reviewed sequential frames"}
    data = {key: seq.trackeval_data() for key, seq in sequences.items() if seq.timestamps}
    implementations = {
        "hota": HOTA(),
        "clear": CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        "identity": Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
    }
    results = {
        name: metric.combine_sequences(
            {key: metric.eval_sequence(row) for key, row in data.items()}
        )
        for name, metric in implementations.items()
    }
    return {
        "available": True,
        "hota": float(np.mean(results["hota"]["HOTA"])),
        "deta": float(np.mean(results["hota"]["DetA"])),
        "assa": float(np.mean(results["hota"]["AssA"])),
        "idf1": float(results["identity"]["IDF1"]),
        "mota": float(results["clear"]["MOTA"]),
        "identity_switches": int(results["clear"]["IDSW"]),
        "fragmentations": int(results["clear"]["Frag"]),
        "misses": int(results["clear"]["CLR_FN"]),
        "false_positives": int(results["clear"]["CLR_FP"]),
        "reviewed_frames": sum(row["num_timesteps"] for row in data.values()),
        "ground_truth_instances": sum(row["num_gt_dets"] for row in data.values()),
        "ground_truth_tracks": sum(row["num_gt_ids"] for row in data.values()),
        "multi_instance_frames": sum(
            len(frame) > 1 for seq in sequences.values() for frame in seq.ground_truth
        ),
    }
