import json
from pathlib import Path

import pytest

from octopus.annotation.extract import excerpt, packet_for
from octopus.annotation.references import (
    Audit,
    Exclusion,
    Pair,
    Review,
    Selection,
    check_window,
    freeze,
    packets,
    verify_source,
)
from octopus.io import checksum, fingerprint, read_json, write_json


@pytest.fixture
def window(tmp_path, synthetic_video):
    folder = tmp_path / "extraction"
    folder.mkdir()
    clip = folder / "clip.nut"
    rows = excerpt(synthetic_video, clip, 0.04, 0.35)
    packet_for(clip, rows, 3, folder / "packet")
    source = checksum(synthetic_video)
    record = dict(
        source=source,
        asset_id="fixture",
        asset_sha256=checksum(clip),
        frames=rows,
        scene=dict(first_frame=1, last_frame=6),
        overlays=[[100, 20, 110, 40]],
    )
    write_json(folder / "map.json", record)
    plan = Selection(
        source=source, map_sha256=checksum(folder / "map.json"), frames=[1, 3, 6], exclusions=[]
    )
    target = tmp_path / "packets"
    packets(folder, synthetic_video, plan, target)
    pairs = []
    for number in plan.frames:
        path = target / str(number) / "request.json"
        raw = json.dumps(
            dict(
                pixels_sha256=read_json(path)["pixels_sha256"],
                verdict="positive",
                reason="synthetic shape",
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
            Pair(
                frame=number,
                request_sha256=checksum(path),
                a=Review(reviewer="a", response=raw),
                b=Review(reviewer="b", response=raw),
                chosen="a",
                inspection="checked bounds",
            )
        )
    audit = Audit(
        selection_sha256=fingerprint(plan.model_dump()),
        inspector="c",
        continuity="one_visible_track",
        observations="single shape",
        pairs=pairs,
    )
    return folder, synthetic_video, plan, audit


def test_replay_and_holdout(tmp_path, window):
    folder, source, plan, audit = window
    before = checksum(folder / "packet/request.json")
    for run in ("one", "two"):
        result = freeze(*window, tmp_path / run)
        seeds = read_json(tmp_path / run / "inputs.json")
        assert [x["source_frame"] for x in seeds["endpoints"]] == [1, 6]
        assert [x["source_frame"] for x in result["interiors"]] == [3]
        assert result["inputs_sha256"] == fingerprint(seeds)
        assert result["span_frames"] == 6
    for name in ("inputs.json", "reference.json"):
        assert checksum(tmp_path / "one" / name) == checksum(tmp_path / "two" / name)
    assert checksum(folder / "packet/request.json") == before
    record = read_json(folder / "map.json")
    record["frames"][2]["source_pts"] += 1
    with pytest.raises(ValueError, match="source mismatch"):
        verify_source(source, record)
    record["scene"]["last_frame"] = 5
    with pytest.raises(ValueError, match="scene boundary"):
        check_window(record, plan)
    for reason in ("cut", "fade", "overlay", "uncertain"):
        plan.exclusions = [Exclusion(first=4, last=4, reason=reason, evidence="unsampled frame")]
        with pytest.raises(ValueError, match=reason):
            check_window(read_json(folder / "map.json"), plan)
    with pytest.raises(ValueError, match="selection"):
        freeze(*window, tmp_path / "bad")


def test_reject_bad_evidence(tmp_path, window):
    *_, audit = window
    pair = audit.pairs[1]
    out = tmp_path / "bad"
    pair.a.reviewer = pair.b.reviewer
    with pytest.raises(ValueError, match="independent"):
        freeze(*window, out)
    pair.a.reviewer = "a"
    data = json.loads(pair.a.response)
    data["objects"][0]["bbox_xyxy"] = [90, 20, 105, 30]
    pair.a.response = json.dumps(data)
    with pytest.raises(ValueError, match="excluded_overlay"):
        freeze(*window, out)
    data.update(verdict="abstain", objects=[])
    pair.a.response = json.dumps(data)
    with pytest.raises(ValueError, match="abstain"):
        freeze(*window, out)
    pair.request_sha256 = "a" * 64
    with pytest.raises(ValueError, match="packet changed"):
        freeze(*window, out)
    audit.continuity = "uncertain"
    with pytest.raises(ValueError, match="unresolved"):
        freeze(*window, out)
    assert not out.exists()


def test_committed_window():
    root = Path(__file__).parents[2] / "tools/annotate/video-v1/verification/references"
    plan = Selection.model_validate_json((root / "selection.json").read_text())
    audit = Audit.model_validate_json((root / "audit.json").read_text())
    seeds = read_json(root / "inputs.json")
    reference = read_json(root / "reference.json")
    assert reference["inputs_sha256"] == fingerprint(seeds)
    assert reference["audit_sha256"] == fingerprint(audit.model_dump())
    assert reference["selection_sha256"] == audit.selection_sha256 == fingerprint(plan.model_dump())
    assert [row["source_frame"] for row in reference["interiors"]] == plan.frames[1:-1]
    pilot = next(
        x
        for x in read_json(root.parent / "annotation-pilot.json")
        if x["map_sha256"] == plan.map_sha256
    )
    original = next(x for x in audit.pairs if x.frame == pilot["keyframe"]["source_frame"])
    assert [original.a.response, original.b.response] == [r["response"] for r in pilot["reviews"]]
