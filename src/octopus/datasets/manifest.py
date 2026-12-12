from pathlib import Path
from typing import Literal

from pydantic import Field

from octopus.io import read_json, write_json
from octopus.types import Box, Point, Record

Split = Literal["train", "val", "test", "demo"]
# ``verified`` is the path where the publisher's licence was read and permits the use.
# ``operator-authorized`` is the path where a dated operator ruling authorizes the use regardless
# of licence; it is admissible only with the ruling recorded on the source, and it never stands in
# for the publisher's own licence text.
LicenseStatus = Literal["verified", "operator-authorized", "restricted", "unknown"]


class OperatorAuthorization(Record):
    """The operator's dated ruling that authorizes a source the publisher's licence does not."""

    reference: str = Field(min_length=1)
    dated: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    scope: str = Field(min_length=1)
    statement: str = Field(min_length=1)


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
    status: LicenseStatus
    operator_authorization: OperatorAuthorization | None = None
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
    license_status: LicenseStatus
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


def provenance_error(source: "Source | None", license_status: str) -> str | None:
    """Why an asset's source provenance does not stand, or None when it does.

    The ``verified`` path and the ``operator-authorized`` path are checked separately and never
    substituted for each other: an asset may only claim the status its source claims, and the
    operator-authorized status is admissible only when the ruling itself is recorded.
    """
    if source is None:
        return "missing verified source provenance"
    if not (
        source.license
        and source.creator
        and source.attribution
        and source.version
        and source.acquired_on
        and source.permitted_uses
    ):
        return "missing verified source provenance"
    if source.status == "operator-authorized":
        ruling = source.operator_authorization
        if ruling is None:
            return "operator-authorized source has no recorded operator authorization"
        if license_status != "operator-authorized":
            return "operator-authorized source carries a differently licensed asset"
        return None
    if source.status == "verified":
        if license_status != "verified":
            return f"asset licence status {license_status} differs from its verified source"
        return None
    return f"source status {source.status} is not admissible"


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
