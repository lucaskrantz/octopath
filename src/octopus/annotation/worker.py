"""Blind review workers and deterministic draft reconciliation."""

import re
import shutil
import subprocess
from contextlib import suppress
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from octopus.annotation.review import Answer, validate
from octopus.datasets.manifest import Annotation, Labels, labels_path
from octopus.datasets.review_evidence import AgentReviewEvidence, EvidenceFrame
from octopus.harvest import HarvestQueue
from octopus.io import checksum, fingerprint, read_json, write_json
from octopus.types import iou


def load_packet(parent: dict) -> tuple[Path, dict, dict]:
    folder = Path(parent["directory"])
    packet = folder / "packet"
    if (
        checksum(folder / "map.json") != parent["map_sha256"]
        or checksum(packet / "request.json") != parent["request_sha256"]
        or checksum(folder / "clip.nut") != parent["clip_sha256"]
    ):
        raise ValueError("clip or manifest changed")
    request = read_json(packet / "request.json")
    for name in ("key.png", "grid.png", "context.jpg"):
        if checksum(packet / name) != request["images"][name]:
            raise ValueError("review images changed")
    return packet, request, read_json(folder / "map.json")


def run_reviewer(packet: Path, command: list[str]) -> str:
    with TemporaryDirectory() as work:
        for name in ("key.png", "grid.png", "context.jpg", "request.json"):
            shutil.copyfile(packet / name, Path(work) / name)
        try:
            result = subprocess.run(
                command,
                cwd=work,
                input=(packet / "request.json").read_text(),
                text=True,
                capture_output=True,
                timeout=1500,
                check=True,
            )
        except subprocess.SubprocessError as error:
            raise RuntimeError("annotation reviewer failed or timed out") from error
        return result.stdout


def annotate(
    queue: HarvestQueue,
    slot: str,
    owner: str,
    job_id: str,
    response: Path | None = None,
    command: list[str] | None = None,
) -> dict:
    if (
        slot not in ("a", "b")
        or not re.fullmatch(r"[^@\s]+", owner)
        or bool(response) == bool(command)
    ):
        raise ValueError("expected slot, reviewer identity and exactly one response or command")
    job = queue.claim("annotate_" + slot, owner, 1800, job_id=job_id)
    if not job:
        return {"claimed": False}
    key = job["id"], job["lease"]
    try:
        args = job["inputs"]
        parent = queue.completed(args["parent"], job["source"], args["stage"])
        if (
            job_id != parent["reviews"][int(slot == "b")]
            or args["map_sha256"] != parent["map_sha256"]
        ):
            raise ValueError("review does not match extraction")
        packet, request, _ = load_packet(parent)
        raw = response.read_text() if response else run_reviewer(packet, command or [])
        answer = validate(raw, request)
        evidence = dict(
            reviewer=owner,
            request_sha256=parent["request_sha256"],
            response=raw,
            verdict=answer.verdict,
        )
        queue.complete(*key, evidence, independent_of=parent["reviews"][int(slot == "a")])
        return {"claimed": True, "job": job_id, "verdict": answer.verdict}
    except (Exception, KeyboardInterrupt) as error:
        with suppress(ValueError):
            queue.fail(*key, str(error) or type(error).__name__)
        raise


def compare(a: Answer, b: Answer, overlays: list) -> tuple[str, list[float]]:
    left, right = [sorted(r.objects, key=lambda o: o.track_id) for r in (a, b)]
    scores = [iou(x.bbox_xyxy, y.bbox_xyxy) for x, y in zip(left, right, strict=False)]
    if any(iou(o.bbox_xyxy, mask) > 0 for o in left + right for mask in overlays):
        return "excluded_overlay", scores
    if "abstain" in (a.verdict, b.verdict):
        return "abstain", scores
    if (
        a.verdict != b.verdict
        or len(left) != len(right)
        or any(
            (x.occluded, x.truncated) != (y.occluded, y.truncated)
            for x, y in zip(left, right, strict=True)
        )
    ):
        return "adjudicate", scores
    if not scores:
        return "negative", scores
    if min(scores) < 0.65:
        return "adjudicate", scores
    return ("refine" if min(scores) < 0.85 else "positive"), scores


def write_draft(
    output: Path, record: dict, row: dict, prompt: str, review: dict, answer: Answer
) -> None:
    digest = sha256(prompt.encode()).hexdigest()
    asset = record["asset_id"]
    index = row["clip_frame"]
    labels = Labels(
        asset_id=asset,
        reviewed_by=f"agent:{review['reviewer']}@{digest[:12]}",
        reviewed_ranges=[(index, index)],
        annotations=[
            Annotation(
                video_id=asset,
                frame_index=index,
                timestamp_s=float(Fraction(row["relative"])),
                **obj.model_dump(),
            )
            for obj in answer.objects
        ],
    )
    data = labels.model_dump(mode="json")
    evidence = AgentReviewEvidence(
        schema_version=1,
        asset_id=asset,
        asset_sha256=record["asset_sha256"],
        prompt=prompt,
        prompt_sha256=digest,
        schema_sha256=fingerprint(Labels.model_json_schema()),
        labels_sha256=fingerprint(data),
        response=review["response"],
        frames=[EvidenceFrame(frame_index=index, sha256=row["pixels_sha256"])],
    )
    write_json(output / "annotations/evidence" / f"{asset}.json", evidence.model_dump(mode="json"))
    write_json(labels_path(output, asset), data)


def reconcile(queue: HarvestQueue, job_id: str, output: Path) -> dict:
    source, stage = queue.completed_origin(job_id)
    if stage not in ("candidate", "native_review"):
        raise ValueError("expected completed extraction")
    parent = queue.completed(job_id, source, stage)
    _, request, record = load_packet(parent)
    reviews = [
        queue.completed(job, source, "annotate_" + slot)
        for slot, job in zip("ab", parent["reviews"], strict=True)
    ]
    if reviews[0]["reviewer"] == reviews[1]["reviewer"] or any(
        r["request_sha256"] != parent["request_sha256"] for r in reviews
    ):
        raise ValueError("require independent reviews of the same request")
    a, b = [validate(r["response"], request) for r in reviews]
    status, scores = compare(a, b, record["overlays"])
    row = next(r for r in record["frames"] if r["source_frame"] == record["keyframe"])
    report = dict(
        job=job_id,
        source=source,
        stage=stage,
        domain=record["domain"],
        scene=record["scene"],
        interval=record["interval"],
        overlays=record["overlays"],
        keyframe=row,
        frames=parent["frames"],
        asset_sha256=record["asset_sha256"],
        map_sha256=parent["map_sha256"],
        request_sha256=parent["request_sha256"],
        reviews=reviews,
        status=status,
        ious=scores,
    )
    if status in ("positive", "negative"):
        write_draft(output, record, row, request["prompt"], reviews[0], a)
    write_json(output / "decisions" / (record["asset_id"] + ".json"), report)
    return report
