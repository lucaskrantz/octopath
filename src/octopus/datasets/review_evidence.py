import re
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from octopus.datasets.manifest import Asset, Labels
from octopus.io import dataset_path, fingerprint, read_json
from octopus.types import Record

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class EvidenceFrame(Record):
    frame_index: int = Field(ge=0, strict=True)
    sha256: Sha256


class AgentReviewEvidence(Record):
    schema_version: Literal[1]
    asset_id: str
    asset_sha256: Sha256
    prompt: str = Field(min_length=1)
    prompt_sha256: Sha256
    schema_sha256: Sha256
    labels_sha256: Sha256
    response: str = Field(min_length=1)
    frames: list[EvidenceFrame] = Field(min_length=1)


def agent_frame_hashes(root: Path, asset: Asset, labels: Labels) -> dict[int, str]:
    reviewer = labels.reviewed_by or ""
    if not reviewer.startswith("agent:"):
        return {}
    signature = re.fullmatch(r"agent:[^@\s]+@([0-9a-f]{1,64})", reviewer)
    if signature is None:
        raise ValueError("agent reviewer must use agent:<model-or-agent-id>@<prompt-sha256-prefix>")

    relative = f"annotations/evidence/{asset.asset_id}.json"
    path = dataset_path(root, relative)
    try:
        evidence = AgentReviewEvidence.model_validate(read_json(path))
    except FileNotFoundError as error:
        raise ValueError(f"missing agent review evidence file {relative}") from error
    except ValidationError as error:
        field = error.errors(include_input=False)[0]
        location = ".".join(map(str, field["loc"])) or "document"
        raise ValueError(
            f"invalid agent review evidence {relative} at {location}: {field['msg']}"
        ) from error
    except (OSError, ValueError) as error:
        raise ValueError(f"could not read agent review evidence {relative}: {error}") from error

    if (evidence.asset_id, evidence.asset_sha256) != (asset.asset_id, asset.sha256):
        raise ValueError("agent review evidence asset ID or SHA-256 differs from media")
    prompt_hash = sha256(evidence.prompt.encode("utf-8")).hexdigest()
    if evidence.prompt_sha256 != prompt_hash or not prompt_hash.startswith(signature[1]):
        raise ValueError("agent review evidence prompt SHA-256 mismatch with prompt or reviewer")
    if evidence.schema_sha256 != fingerprint(Labels.model_json_schema()):
        raise ValueError(
            "agent review evidence schema SHA-256 mismatch with canonical label schema"
        )
    if evidence.labels_sha256 != fingerprint(labels.model_dump(mode="json")):
        raise ValueError("agent review evidence labels SHA-256 mismatch with canonical labels")

    hashes = {frame.frame_index: frame.sha256 for frame in evidence.frames}
    if len(hashes) != len(evidence.frames):
        raise ValueError("agent review evidence contains duplicate frame indices")
    for annotation in labels.annotations:
        if annotation.frame_index not in hashes:
            raise ValueError(
                f"agent review evidence missing SHA-256 for frame {annotation.frame_index}"
            )
    for start, end in labels.reviewed_ranges:
        for index in range(start, end + 1):
            if index not in hashes:
                raise ValueError(f"agent review evidence missing SHA-256 for frame {index}")
    return hashes
