from pathlib import Path
from typing import Literal

from pydantic import Field

from octopus.io import read_json, write_json
from octopus.types import Box, Point, Record

Split = Literal["train", "val", "test", "demo"]


class Source(Record):
    source_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    reference: str
    creator: str | None = None
    version: str | None = None
    license: str | None = None
    attribution: str | None = None
    permitted_uses: list[Literal["annotation", "training", "evaluation", "demo"]] = Field(
        default_factory=list
    )
    access: Literal["https", "local", "manual"]
    status: Literal["verified", "restricted", "unknown"]
    notes: str
    assets: list["SourceAsset"] = Field(default_factory=list)
    acquired_on: str | None = None


class SourceAsset(Record):
    asset_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    recording_group_id: str = Field(min_length=1)
    reference: str
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    md5: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    size_bytes: int | None = Field(default=None, gt=0)
    media_type: Literal["video", "image"]
    video_id: str | None = None
    camera_mode: Literal["static", "moving", "stabilised", "unknown"] = "unknown"
    split: Literal["demo"] | None = None


class Asset(Record):
    asset_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    source_id: str
    recording_group_id: str = Field(min_length=1)
    video_id: str | None = None
    relative_path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)
    media_type: Literal["image", "video"]
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    duration_s: float | None = Field(default=None, gt=0)
    nominal_fps: float | None = Field(default=None, gt=0)
    split: Split | None = None
    license_status: Literal["verified", "restricted", "unknown"]
    annotation_status: Literal["unannotated", "draft", "reviewed", "excluded"] = "unannotated"
    camera_mode: Literal["static", "moving", "stabilised", "unknown"] = "unknown"
    perceptual_hash: str | None = None


class Annotation(Record):
    video_id: str | None = None
    frame_index: int = Field(ge=0)
    timestamp_s: float
    track_id: int = Field(ge=0)
    class_name: Literal["octopus"] = "octopus"
    bbox_xyxy: Box
    visibility: float = Field(1, ge=0, le=1)
    occluded: bool = False
    truncated: bool = False
    mantle_xy: Point | None = None
    identity_ambiguous: bool = False


class Labels(Record):
    schema_version: Literal[1] = 1
    asset_id: str
    reviewed_by: str | None = None
    exhaustive: bool = False
    # Inclusive decoded frame ranges explicitly checked for exhaustive annotation.
    reviewed_ranges: list[tuple[int, int]] = Field(default_factory=list)
    motion: str | None = None
    challenges: list[str] = Field(default_factory=list)
    annotations: list[Annotation] = Field(default_factory=list)


def load_manifest(root: Path) -> tuple[list[Source], list[Asset]]:
    return load_rows(root, "sources", Source), load_rows(root, "media", Asset)


def load_rows(root: Path, name: str, schema: type) -> list:
    path = root / "manifests" / f"{name}.json"
    if not path.exists():
        return []
    document = read_json(path)
    if document.get("schema_version") != 1:
        raise ValueError(f"unsupported manifest schema in {path}")
    return [schema.model_validate(row) for row in document[name]]


def save_rows(root: Path, name: str, rows: list) -> None:
    write_json(
        root / "manifests" / f"{name}.json",
        {"schema_version": 1, name: [row.model_dump(mode="json") for row in rows]},
    )


def labels_path(root: Path, asset_id: str) -> Path:
    return root / "annotations" / "canonical" / f"{asset_id}.json"


def read_labels(root: Path, asset: Asset) -> Labels:
    return Labels.model_validate(read_json(labels_path(root, asset.asset_id)))


def reviewed(labels: Labels, frame: int) -> bool:
    return any(first <= frame <= last for first, last in labels.reviewed_ranges)
