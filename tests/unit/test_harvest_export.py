import json
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256

import cv2
import numpy as np
import pytest

from octopus.annotation.extract import excerpt, packet_for
from octopus.cli import dispatch, parser
from octopus.datasets.harvest_export import export
from octopus.io import checksum, fingerprint, read_json, write_json
from octopus.video.decode import Decoder


def reserve(root, image, group="reserved"):
    path = root / "reserved.png"
    assert cv2.imwrite(str(path), image)
    asset = dict(
        asset_id="held",
        source_id="held",
        recording_group_id=group,
        relative_path=path.name,
        sha256=checksum(path),
        size_bytes=path.stat().st_size,
        width=image.shape[1],
        height=image.shape[0],
        media_type="image",
        license_status="verified",
    )
    manifest = root / "manifests/media.json"
    write_json(manifest, dict(schema_version=1, media=[asset]))
    return dict(root=".", media_sha256=checksum(manifest))


@pytest.fixture
def plan(tmp_path, synthetic_video):
    folder = tmp_path / "clip"
    folder.mkdir()
    clip = folder / "clip.nut"
    rows = excerpt(synthetic_video, clip, 0.04, 0.35)
    pairs = []
    for row in rows:
        number = row["source_frame"]
        packet = tmp_path / str(number)
        request = packet_for(clip, rows, number, packet)
        raw = json.dumps(
            dict(
                pixels_sha256=request["pixels_sha256"],
                verdict="positive",
                reason="fixture shape",
                objects=[
                    dict(
                        track_id=1,
                        bbox_xyxy=[8 + number, 35, 27 + number, 51],
                        visibility=1,
                        occluded=False,
                        truncated=False,
                    )
                ],
            )
        )
        pairs.append(
            dict(
                frame=number,
                request_sha256=checksum(packet / "request.json"),
                a=dict(reviewer="alice", response=raw),
                b=dict(reviewer="bob", response=raw),
                chosen="a",
                inspection="checked bounds",
            )
        )
    digest = checksum(synthetic_video)
    record = dict(
        source=digest,
        asset_id="clip",
        asset_sha256=checksum(clip),
        frames=rows,
        scene=dict(first_frame=1, last_frame=6),
        overlays=[[100, 50, 110, 60]],
        domain="fixture",
    )
    write_json(folder / "map.json", record)
    source = dict(
        source_id="fixture",
        reference="synthetic",
        creator="tests",
        version="1",
        license="fixture",
        attribution="fixture",
        permitted_uses=["annotation", "training", "evaluation"],
        access="local",
        status="verified",
        notes="fixture",
        acquired_on="2026-12-21",
        assets=[
            dict(
                asset_id="source",
                recording_group_id="g1",
                reference="fixture",
                sha256=digest,
                media_type="video",
            )
        ],
    )
    item = dict(
        media=synthetic_video.name,
        folder="clip",
        map_sha256=checksum(folder / "map.json"),
        source=source,
        split="train",
        graphics_present=True,
        inspector="carol",
        inspection="one continuous shape",
        exclusions=[],
        continuity="one_visible_track",
        origin=3,
        pairs=pairs,
    )
    held = reserve(
        tmp_path, np.random.default_rng(42).integers(0, 256, (96, 160, 3), dtype=np.uint8)
    )
    return dict(version=1, reserved=[held], admissions=[item])


def test_rebuild(plan, tmp_path):
    path = tmp_path / "plan.json"
    write_json(path, plan)

    def build(out):
        args = parser().parse_args(["harvest", "export", "--plan", str(path), "--output", str(out)])
        result, status = dispatch(args)
        assert status == 0 and result == read_json(out / "manifest.json")
        digest = result.pop("fingerprint")
        assert digest == fingerprint(result)
        print(digest, result["files"])
        for name, expected in result["files"].items():
            assert checksum(out / name) == expected
        return {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    out = tmp_path / "one"
    assert build(out) == build(tmp_path / "two")
    rows = read_json(out / "catalog.json")[0]["frames"]
    indices = [r["source_frame"] for r in rows]
    assert indices == list(range(1, 7))
    assert read_json(out / "tracking.json") == [dict(clip=1, frames=indices, track_id=1)]
    assert read_json(out / "forecast.json") == [
        dict(clip=1, history=[1, 2, 3], future=[4, 5, 6], track_id=1)
    ]
    assert read_json(out / "detection.json") == [dict(clip=1, frames=[1])]
    for row in rows:
        image = out / row["file"]
        assert checksum(image) == row["sha256"]
        assert (
            sha256(cv2.imread(str(image)).tobytes()).hexdigest()
            == row["hashes"][-1]["pixels_sha256"]
        )
        assert float(row["source_pts"] * Fraction(row["time_base"])) == row["time_s"]
        assert row["objects"][0]["track_id"] == 1
    assert read_json(out / "duplicates.json")["admitted_frames"] == 6
    with pytest.raises(ValueError, match="fresh"):
        export(path, out)


@pytest.mark.parametrize(
    "case,error",
    [
        ("missing", "Field required"),
        ("self", "independent"),
        ("inspector", "independent"),
        ("dispute", "unresolved disagreement"),
        ("abstain", "abstain"),
        ("gap", "contiguous"),
        ("overlay", "excluded_overlay"),
        ("donor", "unsafe overlay"),
        ("repeat", "exact duplicate"),
        ("leak", "split leak"),
        ("unknown", "independence"),
        ("rights", "rights"),
        ("exact", "exact duplicate"),
        ("near", "perceptual duplicate"),
        ("held", "reserved group"),
        ("packet", "packet changed"),
        ("fade", "exclusion"),
        ("draft", "Extra inputs"),
        ("map", "map changed"),
        ("scene", "crosses a scene"),
        ("graphic", "overlay geometry"),
        ("wrong_resolution", "does not support"),
        ("missing_reservations", "at least 1"),
        ("stale_reservation", "manifest changed"),
        ("negative_track", "visible track"),
        ("conflict", "continuity"),
    ],
)
def test_rejections(plan, tmp_path, case, error):
    item = plan["admissions"][0]
    pair = item["pairs"][1]
    if case == "missing":
        del pair["b"]
    elif case == "self":
        pair["a"]["reviewer"] = "BOB"
    elif case == "inspector":
        item["inspector"] = "alice"
    elif case in ("dispute", "abstain"):
        raw = json.loads(pair["b"]["response"])
        raw.update(verdict="abstain" if case == "abstain" else "negative", objects=[])
        pair["b"]["response"] = json.dumps(raw)
    elif case == "gap":
        item["pairs"].pop(1)
    elif case in ("overlay", "donor", "scene"):
        path = tmp_path / "clip/map.json"
        record = read_json(path)
        if case == "scene":
            record["scene"]["last_frame"] = 3
        else:
            record["overlays"] = [[10, 40, 20, 50] if case == "overlay" else [10, 51, 20, 62]]
        write_json(path, record)
        item["map_sha256"] = checksum(path)
    elif case in ("repeat", "leak"):
        other = deepcopy(item)
        if case == "leak":
            other.update(split="test", independence_evidence="verified")
        plan["admissions"].append(other)
    elif case == "unknown":
        item["split"] = "val"
    elif case == "rights":
        item["source"]["permitted_uses"].remove("training")
    elif case in ("exact", "near"):
        image = next(iter(Decoder(tmp_path / "clip/clip.nut"))).image
        if case == "near":
            image[0, 0, 0] ^= 1
        plan["reserved"] = [reserve(tmp_path, image)]
    elif case == "held":
        item["source"]["assets"][0]["recording_group_id"] = "reserved"
    elif case == "packet":
        pair["request_sha256"] = "0" * 64
    elif case == "fade":
        item["exclusions"] = [dict(first=2, last=3, reason="fade", evidence="manual review")]
    elif case == "draft":
        item["proposals"] = []
    elif case == "map":
        item["map_sha256"] = "0" * 64
    elif case == "wrong_resolution":
        raw = json.loads(pair["b"]["response"])
        raw.update(verdict="negative", objects=[])
        pair["adjudication"] = dict(reviewer="carol", response=json.dumps(raw))
    elif case == "missing_reservations":
        plan["reserved"] = []
    elif case == "stale_reservation":
        plan["reserved"][0]["media_sha256"] = "0" * 64
    elif case == "negative_track":
        raw = json.loads(pair["a"]["response"])
        raw.update(verdict="negative", objects=[])
        pair["a"]["response"] = pair["b"]["response"] = json.dumps(raw)
    elif case == "conflict":
        item["continuity"] = "unresolved"
    elif case == "graphic":
        item["graphics_present"] = False
    path = tmp_path / "plan.json"
    write_json(path, plan)
    with pytest.raises(ValueError, match=error):
        export(path, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_adjudicate_detection(plan, tmp_path):
    item = plan["admissions"][0]
    pair = item["pairs"][0]
    item.update(continuity="detection_only", origin=None, pairs=[pair])
    raw = json.loads(pair["a"]["response"])
    raw.update(verdict="negative", objects=[], reason="clear empty view")
    pair["a"]["response"] = json.dumps(raw)
    pair["adjudication"] = dict(reviewer="alice", response=pair["a"]["response"])
    path = tmp_path / "plan.json"
    write_json(path, plan)
    with pytest.raises(ValueError, match="independent inspector"):
        export(path, tmp_path / "bad")
    pair["adjudication"]["reviewer"] = "carol"
    write_json(path, plan)
    out = tmp_path / "negative"
    export(path, out)
    assert read_json(out / "catalog.json")[0]["frames"][0]["objects"] == []
    assert read_json(out / "tracking.json") == read_json(out / "forecast.json") == []
    saved = read_json(out / "plan.json")["admissions"][0]["pairs"][0]
    assert saved == pair


@pytest.mark.parametrize("donor_review", ["a", "b", "adjudication"])
def test_overlay_donor_intersects_other_review(plan, tmp_path, donor_review):
    item = plan["admissions"][0]
    pair = item["pairs"][0]
    item.update(continuity="detection_only", origin=None, pairs=[pair])
    wide = pair["a"]["response"]
    narrow = json.loads(wide)
    narrow["objects"][0]["bbox_xyxy"][3] = 50
    pair["a"]["response"] = pair["b"]["response"] = json.dumps(narrow)
    if donor_review == "adjudication":
        pair["adjudication"] = dict(reviewer="carol", response=wide)
    else:
        pair[donor_review]["response"] = wide
        pair["chosen"] = "b" if donor_review == "a" else "a"

    # Neither box overlaps the graphic. Only the wider box overlaps its donor.
    map_path = tmp_path / "clip/map.json"
    record = read_json(map_path)
    record["overlays"] = [[9, 51, 28, 52]]
    write_json(map_path, record)
    item["map_sha256"] = checksum(map_path)
    path = tmp_path / "plan.json"
    write_json(path, plan)
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match="unsafe overlay donor"):
        export(path, out)
    assert not out.exists()


@pytest.mark.real
def test_reserved_benchmarks(plan, tmp_path):
    import os
    from pathlib import Path

    if "OCTOPUS_FIELD_ROOT" not in os.environ:
        pytest.skip("set OCTOPUS_FIELD_ROOT to the parent of field-v1 and field-v2")
    plan["reserved"] = []
    for version in ("field-v1", "field-v2"):
        root = Path(os.environ["OCTOPUS_FIELD_ROOT"]).resolve() / version
        plan["reserved"].append(
            dict(root=str(root), media_sha256=checksum(root / "manifests/media.json"))
        )
    path = tmp_path / "plan.json"
    write_json(path, plan)
    out = tmp_path / "export"
    result = export(path, out)
    audit = read_json(out / "duplicates.json")
    print(plan["reserved"], audit, result["fingerprint"])
    assert audit["reserved_frames"] > 0 and audit["admitted_frames"] == 6
