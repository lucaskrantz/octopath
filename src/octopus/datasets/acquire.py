import re
import shutil
import tempfile
from datetime import date
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import cv2
import numpy as np
import yaml

from octopus.datasets.manifest import Asset, Source, load_manifest, save_rows
from octopus.io import checksum, dataset_path, write_json
from octopus.video.decode import Decoder


def media_info(path: Path, media_type: str) -> dict:
    if media_type == "video":
        decoder = Decoder(path)
        details = decoder.metadata()
        frames = decoder.__iter__()
        try:
            frame = next(frames)
        finally:
            frames.close()
        height, width = frame.image.shape[:2]
        return dict(
            width=width,
            height=height,
            duration_s=details["duration_s"],
            nominal_fps=details["nominal_fps"],
        )
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot decode image {path}")
    height, width = image.shape[:2]
    return dict(width=width, height=height, perceptual_hash=f"{image_perceptual_hash(image):016x}")


def image_perceptual_hash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32)).astype(np.float32)
    frequencies = cv2.dct(small)[:8, :8].ravel()
    bits = frequencies > np.median(frequencies[1:])
    bits[0] = False
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def acquire(specification: Path, root: Path) -> dict:
    config = yaml.safe_load(specification.read_text())
    if (
        not isinstance(config, dict)
        or set(config) != {"schema_version", "sources"}
        or config["schema_version"] != 1
    ):
        raise ValueError("source YAML must contain schema_version 1 and sources")
    known_sources, known_assets = load_manifest(root)
    sources = {source.source_id: source for source in known_sources}
    assets = {asset.asset_id: asset for asset in known_assets}
    entries = [Source.model_validate(raw) for raw in config["sources"]]
    if len({s.source_id for s in entries}) != len(entries):
        raise ValueError("duplicate source ID in source YAML")
    for source in entries:
        previous = sources.get(source.source_id)
        if previous is not None and previous.acquired_on is not None:
            source.acquired_on = previous.acquired_on
        sources[source.source_id] = source
    save_rows(root, "sources", list(sources.values()))
    quarantine, acquired = [], []
    camera_modes_changed = False
    for source in entries:
        if source.status not in {"verified", "operator-authorized"} or source.access == "manual":
            quarantine.append({"source_id": source.source_id, "reason": source.notes})
            continue
        if not (
            source.license
            and source.version
            and source.creator
            and source.attribution
            and source.permitted_uses
        ):
            raise ValueError(
                f"source {source.source_id} lacks verified license, version, attribution or permitted use"
            )
        if source.status == "operator-authorized" and source.operator_authorization is None:
            raise ValueError(
                f"source {source.source_id} is operator-authorized without a recorded authorization"
            )
        for entry in source.assets:
            existing = assets.get(entry.asset_id)
            if existing is not None:
                if (
                    existing.source_id != source.source_id
                    or existing.recording_group_id != entry.recording_group_id
                ):
                    raise ValueError(f"asset identity changed: {entry.asset_id}")
                path = dataset_path(root, existing.relative_path)
                if (
                    not path.is_file()
                    or checksum(path) != existing.sha256
                    or (entry.sha256 is not None and entry.sha256 != existing.sha256)
                    or (entry.size_bytes is not None and entry.size_bytes != existing.size_bytes)
                ):
                    raise ValueError(f"existing acquired asset changed or is missing: {path}")
                if (
                    existing.media_type == entry.media_type == "video"
                    and existing.camera_mode == "unknown"
                    and entry.camera_mode != "unknown"
                ):
                    existing.camera_mode = entry.camera_mode
                    camera_modes_changed = True
                continue
            parsed = urlparse(entry.reference)
            if source.access == "https" and (
                parsed.scheme != "https" or not (entry.md5 or entry.sha256)
            ):
                raise ValueError("HTTPS acquisitions require HTTPS URLs and published checksums")
            if source.access == "local" and parsed.scheme:
                raise ValueError("local acquisitions require a filesystem path")
            suffix = Path(parsed.path.removesuffix("/content")).suffix.lower()
            if not re.fullmatch(r"\.[a-z0-9]{1,6}", suffix):
                raise ValueError(
                    f"asset reference has no supported filename suffix: {entry.reference}"
                )
            path = dataset_path(root, f"raw/{source.source_id}/{entry.asset_id}{suffix}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                staged = Path(temp) / path.name
                if source.access == "https":
                    with (
                        urlopen(entry.reference, timeout=60) as response,
                        staged.open("wb") as stream,
                    ):
                        if urlparse(response.url).scheme != "https":
                            raise ValueError("download redirected outside HTTPS")
                        remaining = entry.size_bytes or 2_000_000_000
                        while chunk := response.read(1024 * 1024):
                            remaining -= len(chunk)
                            if remaining < 0:
                                raise ValueError(
                                    f"download exceeds expected size: {entry.asset_id}"
                                )
                            stream.write(chunk)
                else:
                    shutil.copyfile(specification.parent / entry.reference, staged)
                size = staged.stat().st_size
                sha = checksum(staged)
                if (
                    (entry.size_bytes is not None and size != entry.size_bytes)
                    or (entry.sha256 and sha != entry.sha256)
                    or (entry.md5 and checksum(staged, "md5") != entry.md5)
                ):
                    raise ValueError(
                        f"source checksums or file size do not match for {entry.asset_id}"
                    )
                info = media_info(staged, entry.media_type)
                asset = Asset(
                    asset_id=entry.asset_id,
                    source_id=source.source_id,
                    recording_group_id=entry.recording_group_id,
                    video_id=entry.video_id
                    or (entry.asset_id if entry.media_type == "video" else None),
                    relative_path=path.relative_to(root.resolve()).as_posix(),
                    sha256=sha,
                    size_bytes=size,
                    media_type=entry.media_type,
                    split=entry.split,
                    license_status=source.status,
                    camera_mode=entry.camera_mode,
                    **info,
                )
                if path.exists() and checksum(path) != sha:
                    raise ValueError(f"refusing to overwrite an unmanaged asset: {path}")
                staged.replace(path)
            assets[asset.asset_id] = asset
            source.acquired_on = source.acquired_on or date.today().isoformat()
            acquired.append(asset.asset_id)
            save_rows(root, "sources", list(sources.values()))
            save_rows(root, "media", list(assets.values()))
    if camera_modes_changed:
        save_rows(root, "media", list(assets.values()))
    queue = [
        {
            "asset_id": a.asset_id,
            "path": a.relative_path,
            "media_type": a.media_type,
            "task": "Review all frames and export CVAT tracks, then record reviewed ranges.",
        }
        for a in assets.values()
        if a.annotation_status in ("unannotated", "draft")
    ]
    report = {
        "schema_version": 1,
        "acquired": acquired,
        "quarantine": quarantine,
        "review_queue": queue,
    }
    write_json(root / "manifests" / "review-queue.json", report)
    return report
