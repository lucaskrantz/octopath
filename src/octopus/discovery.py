"""One leased contact sheet per visual reviewer, with complete interval accounting."""

import json
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from octopus.harvest import HarvestQueue
from octopus.io import checksum, dataset_path, fingerprint, read_json
from octopus.sampling import dense_inputs

LEASE_SECONDS = 900


class Span(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    first: int = Field(ge=0)
    last: int = Field(ge=0)
    label: Literal[
        "confirmed",
        "probable",
        "camouflaged",
        "uncertain",
        "other_cephalopod",
        "empty_candidate",
        "non_field",
        "presenter",
        "animation",
        "overlay_obscured",
    ]
    overlay: bool
    reason: str = Field(min_length=1, max_length=1000)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    job: str
    sheet_sha256: str
    spans: list[Span] = Field(min_length=1, max_length=24)


def _sheet(queue: HarvestQueue, job: dict) -> dict:
    inputs = job["inputs"]
    parent = queue.completed(inputs["parent"], job["source"], "segment")
    index = Path(parent["index"])
    if (
        checksum(index) != inputs["index_sha256"]
        or parent["index_sha256"] != inputs["index_sha256"]
    ):
        raise ValueError("discovery index hash mismatch")
    manifest = read_json(index)
    number = inputs["sheet"]
    if (
        manifest["source"] != job["source"]
        or manifest["input_sha256"] != inputs["input_sha256"]
        or not 0 <= number < len(manifest["sheets"])
    ):
        raise ValueError("wrong source or sampling index")
    page = manifest["sheets"][number]
    path = dataset_path(index.parent, page["file"])
    if checksum(path) != page["sha256"] or any(
        page[key] != inputs[key] for key in ("start_s", "end_s")
    ):
        raise ValueError("sheet hash or interval mismatch")
    return {
        "job": job["id"],
        "source": job["source"],
        "sheet": str(path),
        "sheet_sha256": page["sha256"],
        "hz": manifest["settings"]["hz"],
        "start_s": page["start_s"],
        "end_s": page["end_s"],
        "tiles": page["tiles"],
    }


def _review(task: dict, command: list[str] | None) -> Review:
    request = json.dumps(
        {
            **task,
            "instructions": (
                "Inspect every image in sheet, four columns in row order. Respond with job, "
                "sheet_sha256 and ordered spans. first and last are inclusive zero-based tile "
                "indices. Split at every scene, label or overlay change. Include boundary-only "
                "tiles. Give visual reasons. Mark any graphic with overlay=true. Use "
                "overlay_obscured when a graphic prevents identification. Escalate ambiguous "
                "animals as probable, camouflaged or uncertain. Empty candidates are unverified."
            ),
            "schema": Review.model_json_schema(),
        }
    )
    if command is None:
        print(request, flush=True)
        return Review.model_validate_json(sys.stdin.readline())
    try:
        result = subprocess.run(
            command,
            input=request + "\n",
            text=True,
            stdout=subprocess.PIPE,
            timeout=LEASE_SECONDS - 60,
            check=True,
        )
    except subprocess.SubprocessError as error:
        raise RuntimeError(f"visual reviewer failed: {error}") from error
    return Review.model_validate_json(result.stdout)


def _decisions(task: dict, review: Review) -> tuple[list[dict], list[tuple[str, dict]]]:
    if review.job != task["job"] or review.sheet_sha256 != task["sheet_sha256"]:
        raise ValueError("review does not match claimed sheet")
    tiles = task["tiles"]
    cursor = 0
    decisions = []
    children = []
    for span in review.spans:
        if span.first != cursor or not cursor <= span.last < len(tiles):
            raise ValueError("review spans must cover each tile once in order")
        cursor = span.last + 1
        group = tiles[span.first : cursor]
        if len({tile["scene"] for tile in group}) != 1:
            raise ValueError("split review spans at scene boundaries")
        if span.label == "overlay_obscured" and not span.overlay:
            raise ValueError("obscured spans require overlay=true")
        start = task["start_s"] if not span.first else group[0]["time_s"]
        end = tiles[cursor]["time_s"] if cursor < len(tiles) else task["end_s"]
        interval = {"start_s": start, "end_s": end, "scene": group[0]["scene"]}
        decision = {**span.model_dump(), **interval, "route": "record_only"}
        if span.label in {"probable", "camouflaged", "uncertain", "overlay_obscured"}:
            decision["route"] = "segment" if task["hz"] == 2 else "native_review"
        elif span.label == "confirmed":
            decision["route"] = "candidate"
        stage = decision["route"]
        if stage != "record_only":
            args = (
                dense_inputs(start, end)
                if stage == "segment"
                else {**interval, "parent": task["job"], "first": span.first, "last": span.last}
            )
            children.append((stage, args))
            decision["child"] = fingerprint([task["source"], stage, args])
        decisions.append(decision)
    if cursor != len(tiles):
        raise ValueError("review omitted trailing tiles")
    return decisions, children


def review_one(
    queue: HarvestQueue, owner: str, command: list[str] | None = None, *, job_id: str | None = None
) -> dict:
    if command == []:
        raise ValueError("--reviewer requires a command")
    job = queue.claim("discover", owner, LEASE_SECONDS, job_id=job_id)
    if not job:
        return {"claimed": False}
    key = job["id"], job["lease"]
    try:
        task = _sheet(queue, job)
        review = _review(task, command)
        decisions, children = _decisions(task, review)
        if checksum(Path(task["sheet"])) != task["sheet_sha256"]:
            raise ValueError("sheet changed during review")
        evidence = {
            "reviewer": owner,
            "job": job["id"],
            "source": job["source"],
            **job["inputs"],
            "sheet_sha256": task["sheet_sha256"],
            "hz": task["hz"],
            "frames": [tile["frame"] for tile in task["tiles"]],
            "spans": decisions,
        }
        queue.complete(*key, evidence, children=tuple(children))
        return {"claimed": True, "job": job["id"], "tiles": len(task["tiles"]), "spans": decisions}
    except (Exception, KeyboardInterrupt) as error:
        with suppress(ValueError):
            queue.fail(*key, str(error) or type(error).__name__)
        raise
