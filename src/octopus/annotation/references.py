"""Offline reference packets and single-animal propagation windows."""

from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from octopus.annotation.extract import packet_for
from octopus.annotation.review import Strict, validate
from octopus.annotation.worker import compare
from octopus.io import checksum, fingerprint, read_json, write_json
from octopus.sampling import continuous_frames
from octopus.video.decode import Decoder


class Exclusion(Strict):
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    reason: Literal["cut", "fade", "overlay", "uncertain"]
    evidence: str = Field(min_length=1)


class Selection(Strict):
    source: str = Field(pattern=r"^[a-f0-9]{64}$")
    map_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    frames: list[int] = Field(min_length=3)
    exclusions: list[Exclusion]


class Review(Strict):
    reviewer: str = Field(min_length=1)
    response: Annotated[str, StringConstraints(strip_whitespace=False, min_length=1)]


class Pair(Strict):
    frame: int
    request_sha256: str
    a: Review
    b: Review
    chosen: Literal["a", "b"]
    inspection: str = Field(min_length=1)


class Audit(Strict):
    selection_sha256: str
    inspector: str = Field(min_length=1)
    # Affirm the entire interval, including frames between sampled labels.
    continuity: Literal["one_visible_track", "uncertain"]
    observations: str = Field(min_length=1)
    pairs: list[Pair]


def check_window(record: dict, selection: Selection) -> None:
    numbers = selection.frames
    if numbers != sorted(set(numbers)):
        raise ValueError("expected ordered, distinct reference frames")
    first, last = numbers[0], numbers[-1]
    scene = record["scene"]
    if not scene["first_frame"] <= first < last <= scene["last_frame"]:
        raise ValueError("window crosses a scene boundary")
    rows = record["frames"]
    start = rows[0]["source_frame"]
    if first < start or last >= start + len(rows):
        raise ValueError("window outside extraction")
    for item in selection.exclusions:
        if item.last < item.first:
            raise ValueError("reversed exclusion interval")
        if first <= item.last and item.first <= last:
            raise ValueError(f"window intersects {item.reason}")


def verify_source(
    source: Path, record: dict, temporal_window: tuple[int, int] | None = None
) -> None:
    """Replay the contiguous extraction against the original decoded timeline."""
    rows = record["frames"]
    first = rows[0]["source_frame"]
    origin = begin = Fraction(0)
    decoder = Decoder(source)
    frames = continuous_frames(decoder, *temporal_window) if temporal_window else decoder
    for frame in frames:
        stamp = frame.pts * frame.time_base
        if frame.index == 0:
            origin = stamp
        if frame.index < first:
            continue
        if frame.index == first:
            begin = stamp
        index = frame.index - first
        row = rows[index]
        if (
            row["source_frame"] != frame.index
            or row["source_pts"] != frame.pts
            or Fraction(row["time_base"]) != frame.time_base
            or row["time_s"] != float(stamp - origin)
            or row["clip_frame"] != index
            or Fraction(row["relative"]) != stamp - begin
            or row["clip_pts"] * Fraction(row["clip_time_base"]) != stamp - begin
            or row["pixels_sha256"] != sha256(frame.image.tobytes()).hexdigest()
        ):
            raise ValueError(f"source mismatch at frame {frame.index}")
        if index + 1 == len(rows):
            return
    raise ValueError("incomplete extraction")


def packets(folder: Path, source: Path, selection: Selection, output: Path) -> dict:
    if checksum(folder / "map.json") != selection.map_sha256:
        raise ValueError("extraction map changed")
    record = read_json(folder / "map.json")
    clip = folder / "clip.nut"
    if (
        record["source"] != selection.source
        or checksum(source) != selection.source
        or checksum(clip) != record["asset_sha256"]
    ):
        raise ValueError("source or clip changed")
    check_window(record, selection)
    verify_source(source, record)
    output.mkdir(parents=True, exist_ok=True)
    for number in selection.frames:
        packet_for(clip, record["frames"], number, output / str(number))
    return record


def freeze(folder: Path, source: Path, selection: Selection, audit: Audit, output: Path) -> dict:
    if (
        audit.selection_sha256 != fingerprint(selection.model_dump())
        or [pair.frame for pair in audit.pairs] != selection.frames
    ):
        raise ValueError("audit does not cover this selection")
    if audit.continuity != "one_visible_track":
        raise ValueError("unresolved continuity")
    labels = []
    with TemporaryDirectory() as work:
        record = packets(folder, source, selection, Path(work))
        for pair in audit.pairs:
            if len({pair.a.reviewer, pair.b.reviewer, audit.inspector}) != 3:
                raise ValueError("expected independent reviewers and inspector")
            path = Path(work) / str(pair.frame) / "request.json"
            if checksum(path) != pair.request_sha256:
                raise ValueError(f"packet changed at {pair.frame}")
            request = read_json(path)
            a, b = [validate(r.response, request) for r in (pair.a, pair.b)]
            status, scores = compare(a, b, record["overlays"])
            if status != "positive" or len(a.objects) != 1:
                raise ValueError(f"expected a single agreed track at {pair.frame}, got {status}")
            chosen = a if pair.chosen == "a" else b
            row = record["frames"][pair.frame - record["frames"][0]["source_frame"]]
            labels.append(
                dict(**row, object=chosen.objects[0].model_dump(mode="json"), iou=scores[0])
            )
    seeds = dict(
        version=1,
        source=selection.source,
        map_sha256=selection.map_sha256,
        asset_sha256=record["asset_sha256"],
        asset_id=record["asset_id"],
        endpoints=[labels[0], labels[-1]],
    )
    manifest = dict(
        version=1,
        inputs_sha256=fingerprint(seeds),
        audit_sha256=fingerprint(audit.model_dump()),
        selection_sha256=audit.selection_sha256,
        interiors=labels[1:-1],
        reviewed=len(labels),
        span_frames=selection.frames[-1] - selection.frames[0] + 1,
        exclusions=[item.model_dump() for item in selection.exclusions],
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "inputs.json", seeds)
    write_json(output / "reference.json", manifest)
    return manifest
