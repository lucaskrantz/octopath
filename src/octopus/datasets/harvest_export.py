"""Replay inspected native packets and publish a self-contained, immutable harvest."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

import cv2
from pydantic import Field

from octopus.annotation.extract import finish_request, packet_for, render_key
from octopus.annotation.references import Exclusion, Pair, Review, verify_source
from octopus.annotation.review import Answer, Rect, Strict, check_rect, validate
from octopus.annotation.worker import compare
from octopus.datasets.acquire import image_perceptual_hash
from octopus.datasets.manifest import Asset, Source, load_rows, provenance_error
from octopus.io import checksum, dataset_path, fingerprint, read_json, write_json
from octopus.types import Image, iou
from octopus.video.decode import Decoder


class Decision(Pair):
    # A disputed decision needs a third, pixel-bound answer supporting the choice.
    adjudication: Review | None = None


class Admission(Strict):
    folder: str = Field(min_length=1)
    media: str = Field(min_length=1)
    map_sha256: str
    source: Source
    split: Literal["train", "val", "test"]
    independence_evidence: str | None = Field(default=None, min_length=1)
    graphics_present: bool
    inspector: str = Field(min_length=1)
    inspection: str = Field(min_length=1)
    exclusions: list[Exclusion]
    continuity: Literal["detection_only", "one_visible_track"]
    origin: int | None
    pairs: list[Decision] = Field(min_length=1)


class Reservation(Strict):
    root: str = Field(min_length=1)
    media_sha256: str


class Plan(Strict):
    version: Literal[1]
    reserved: list[Reservation] = Field(min_length=1)
    admissions: list[Admission] = Field(min_length=1)


class DuplicateAudit:
    """Compare every native and painted frame against other clips and reserves."""

    def __init__(self) -> None:
        self.exact: set[str] = set()
        self.bands: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        self.count = 0

    def add(self, images: list[Image], clip: int) -> list[dict]:
        hashes = {
            sha256(image.tobytes()).hexdigest(): image_perceptual_hash(image) for image in images
        }
        for digest, code in hashes.items():
            if clip and digest in self.exact:
                raise ValueError("exact duplicate frame")
            # At least one of eight bytes agrees at Hamming distance <= 6.
            keys = [(i, (code >> (8 * i)) & 255) for i in range(8)]
            if clip and any(
                other != clip and (code ^ candidate).bit_count() <= 6
                for key in keys
                for candidate, other in self.bands[key]
            ):
                raise ValueError("perceptual duplicate across clips or reserved data")
            self.exact.add(digest)
            for key in keys:
                self.bands[key].append((code, clip))
        self.count += 1
        return [dict(pixels_sha256=k, phash=f"{v:016x}") for k, v in hashes.items()]


def _reserve(root: Path, plan: Plan, audit: DuplicateAudit) -> tuple[set[str], set[str]]:
    groups, media = set(), set()
    for item in plan.reserved:
        folder = root / item.root
        if checksum(folder / "manifests/media.json") != item.media_sha256:
            raise ValueError("reserved manifest changed")
        assets = load_rows(folder, "media", Asset)
        if not assets:
            raise ValueError("empty reservation")
        for asset in assets:
            groups.add(asset.recording_group_id.strip())
            media.add(asset.sha256)
            path = dataset_path(folder, asset.relative_path)
            if checksum(path) != asset.sha256:
                raise ValueError("reserved media changed")
            if asset.media_type == "video":
                for frame in Decoder(path):
                    audit.add([frame.image], 0)
            else:
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError("invalid reserved image")
                audit.add([cast(Image, image)], 0)
    return groups, media


def _decide(
    pair: Decision, inspector: str, request: dict, overlays: list
) -> tuple[Answer, list[Rect]]:
    if len({s.casefold() for s in (pair.a.reviewer, pair.b.reviewer, inspector)}) != 3:
        raise ValueError("independent reviewers and inspector required")
    a, b = (validate(r.response, request) for r in (pair.a, pair.b))
    status, _ = compare(a, b, overlays)
    if status in ("excluded_overlay", "abstain"):
        raise ValueError(f"inadmissible review: {status}")
    chosen = a if pair.chosen == "a" else b
    reviews = [a, b]
    if status in ("adjudicate", "refine") and not pair.adjudication:
        raise ValueError("unresolved disagreement")
    if pair.adjudication is not None:
        if pair.adjudication.reviewer != inspector:
            raise ValueError("adjudication must come from the independent inspector")
        third = validate(pair.adjudication.response, request)
        if compare(chosen, third, overlays)[0] not in ("positive", "negative"):
            raise ValueError("adjudication does not support chosen answer")
        reviews.append(third)
    # All reviewed boxes constrain overlay repair, even when another answer is chosen.
    return chosen, [obj.bbox_xyxy for review in reviews for obj in review.objects]


def _clean(image: Image, overlays: list, reviewed_boxes: list[Rect]) -> Image:
    """Mirror the band above a graphic only when it contains clean background."""
    clean = image.copy()
    h, w = image.shape[:2]
    for rect in overlays:
        check_rect(rect, w, h)
        x, y, a, b = rect
        donor = (x, 2 * y - b, a, y)
        check_rect(donor, w, h)
        if any(iou(donor, r) > 0 for r in overlays) or any(
            iou(donor, box) > 0 for box in reviewed_boxes
        ):
            raise ValueError("unsafe overlay donor")
        clean[y:b, x:a] = image[donor[1] : y, x:a][::-1]
    return clean


def _review(
    item: Admission, folder: Path, record: dict, out: Path, audit: DuplicateAudit, number: int
) -> list[dict]:
    frames = [p.frame for p in item.pairs]
    temporal = item.continuity == "one_visible_track"
    if frames != sorted(set(frames)):
        raise ValueError("expected ordered unique frames")
    if temporal:
        if item.origin not in frames[1:-1] or len(frames) != frames[-1] - frames[0] + 1:
            raise ValueError("expected contiguous history and future around origin")
    elif item.origin is not None:
        raise ValueError("detection-only selection cannot have an origin")
    scene = record["scene"]
    if not scene["first_frame"] <= frames[0] <= frames[-1] <= scene["last_frame"]:
        raise ValueError("selection crosses a scene")
    for exc in item.exclusions:
        if exc.first > exc.last or any(exc.first <= f <= exc.last for f in frames):
            raise ValueError(f"unresolved exclusion: {exc.reason}")

    clip = folder / "clip.nut"
    # Rebuild the common context once, then render each selected key in one pass.
    with TemporaryDirectory() as work:
        packet = Path(work) / "packet"
        packet_for(clip, record["frames"], frames[0], packet)
        pairs = {p.frame: p for p in item.pairs}
        result = []
        for frame, row in zip(Decoder(clip), record["frames"], strict=True):
            index = row["source_frame"]
            if index not in pairs:
                continue
            pair = pairs[index]
            request = finish_request(packet, render_key(frame.image, row["pixels_sha256"], packet))
            if checksum(packet / "request.json") != pair.request_sha256:
                raise ValueError("review packet changed")
            answer, reviewed_boxes = _decide(pair, item.inspector, request, record["overlays"])
            if temporal and len(answer.objects) != 1:
                raise ValueError("one visible track required")
            image = _clean(frame.image, record["overlays"], reviewed_boxes)
            hashes = audit.add([frame.image, image], number)
            name = f"frames/{number:05d}-{index:09d}.png"
            if not cv2.imwrite(str(out / name), image):
                raise OSError("failed to export frame")
            result.append(
                dict(
                    **row,
                    file=name,
                    sha256=checksum(out / name),
                    hashes=hashes,
                    verdict=answer.verdict,
                    objects=[o.model_dump() for o in answer.objects],
                )
            )
    if len(result) != len(frames):
        raise ValueError("missing reviewed frame")
    return result


def _diverse(rows: list[dict]) -> list[int]:
    """Thin detection samples without subsampling temporal evidence."""
    selected = []
    for row in rows:
        code = int(row["hashes"][-1]["phash"], 16)
        if all(
            row["verdict"] != other["verdict"]
            or (
                row["time_s"] - other["time_s"] >= 0.5
                and (code ^ int(other["hashes"][-1]["phash"], 16)).bit_count() > 6
            )
            for other in selected
        ):
            selected.append(row)
    return [r["source_frame"] for r in selected]


def _build(plan: Plan, root: Path, out: Path) -> dict:
    audit = DuplicateAudit()
    reserved_groups, reserved_media = _reserve(root, plan, audit)
    reserved_count = audit.count
    splits: dict[str, str] = {}
    groups: dict[str, str] = {}
    catalog, detection, tracking, forecast = [], [], [], []
    (out / "frames").mkdir()
    for number, item in enumerate(plan.admissions, 1):
        folder = root / item.folder
        media = root / item.media
        if checksum(folder / "map.json") != item.map_sha256:
            raise ValueError("extraction map changed")
        record = read_json(folder / "map.json")
        digest = record["source"]
        if checksum(media) != digest or checksum(folder / "clip.nut") != record["asset_sha256"]:
            raise ValueError("source or clip changed")
        source = item.source
        use = "training" if item.split == "train" else "evaluation"
        if (
            provenance_error(source, source.status)
            or not source.reference.strip()
            or use not in source.permitted_uses
            or "annotation" not in source.permitted_uses
        ):
            raise ValueError("missing source rights")
        matches = [a for a in source.assets if a.sha256 == digest and a.media_type == "video"]
        if len(matches) != 1 or matches[0].split or not matches[0].reference.strip():
            raise ValueError("missing unique source video provenance")
        group = matches[0].recording_group_id.strip()
        if not group or group in reserved_groups or digest in reserved_media:
            raise ValueError("reserved group or source")
        if item.split != "train" and not item.independence_evidence:
            raise ValueError("unknown independence requires training split")
        if (
            groups.setdefault(digest, group) != group
            or splits.setdefault(group, item.split) != item.split
        ):
            raise ValueError("recording group split leak")
        if item.graphics_present != bool(record["overlays"]):
            raise ValueError("overlay geometry disagrees with inspection")
        window = (
            (item.pairs[0].frame, item.pairs[-1].frame)
            if item.continuity == "one_visible_track"
            else None
        )
        verify_source(media, record, window)
        rows = _review(item, folder, record, out, audit, number)
        catalog.append(
            dict(
                id=number,
                group=group,
                split=item.split,
                source=digest,
                domain=record["domain"],
                map=record,
                frames=rows,
            )
        )
        detection.append(dict(clip=number, frames=_diverse(rows)))
        if item.origin is not None:
            indices = [r["source_frame"] for r in rows]
            tracking.append(dict(clip=number, frames=indices, track_id=1))
            pivot = indices.index(item.origin) + 1
            forecast.append(
                dict(clip=number, history=indices[:pivot], future=indices[pivot:], track_id=1)
            )
    documents = dict(
        plan=plan.model_dump(mode="json"),
        catalog=catalog,
        detection=detection,
        tracking=tracking,
        forecast=forecast,
        duplicates=dict(
            reserved_frames=reserved_count,
            admitted_frames=audit.count - reserved_count,
            hamming_limit=6,
            exact_matches=0,
            cross_clip_near_matches=0,
        ),
    )
    files = {}
    for key, value in documents.items():
        path = out / f"{key}.json"
        write_json(path, value)
        files[path.name] = checksum(path)
    manifest: dict = dict(version=1, files=files, splits=splits)
    manifest["fingerprint"] = fingerprint(manifest)
    write_json(out / "manifest.json", manifest)
    return manifest


def export(plan_path: Path, output: Path) -> dict:
    plan = Plan.model_validate_json(plan_path.read_bytes())
    if output.exists():
        raise ValueError("expected a fresh export directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staging = Path(work) / "export"
        staging.mkdir()
        result = _build(plan, plan_path.parent, staging)
        staging.rename(output)
    return result
