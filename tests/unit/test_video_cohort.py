import json
from collections import Counter
from pathlib import Path

PACK = Path(__file__).resolve().parents[2] / "tools/annotate/video-v1"


def test_video_review_matches_frozen_pool():
    review = json.loads((PACK / "review.json").read_text())
    probes = json.loads((PACK / "verification/probe-log.json").read_text())
    cohort = json.loads((PACK / "verification/cohort.json").read_text())
    audit = json.loads((PACK / "verification/duplicate-audit.json").read_text())
    sources = {s["source_id"]: s for s in review["sources"]}
    segmented = {p["url"]: p for p in probes["sources"] if p["scene_count"] is not None}
    assert set(segmented) == {s["url"] for s in sources.values()}
    scenes = {(s["source_id"], s["scene_index"]): s for s in review["scenes"]}
    assert len(scenes) == len(review["scenes"]) == 741
    for name, source in sources.items():
        probe = segmented[source["url"]]
        assert source["probe_result"] == probe["probe_result"]
        assert source["scene_count"] == probe["scene_count"]
        for index in range(source["scene_count"]):
            scene = scenes[name, index]
            assert scene["classification"] and scene["reason"]
            assert scene["start_s"] < scene["end_s"]

    samples = Counter()
    for row in review["judgments"]:
        key = row["source_id"], row["scene_index"]
        scene = scenes[key]
        assert scene["status"] == "admitted"
        assert scene["start_s"] <= row["timestamp_s"] < scene["end_s"]
        samples[key, row["sample_index"]] += 1
        (box,) = row["boxes_xyxy"]
        x1, y1, x2, y2 = box
        assert 0 <= x1 < x2 <= row["width"]
        assert 0 <= y1 < y2 <= row["height"]
    expected = {(k, i) for k, s in scenes.items() for i in s.get("admitted_frames", [])}
    assert samples == Counter(expected)
    assert len({j["decoded_sha256"] for j in review["judgments"]}) == len(samples) == 300
    assert cohort["split"] == "train"
    counts = Counter(k for k, _ in samples)
    assert counts == {(s["source_id"], s["scene_index"]): s["frames"] for s in cohort["per_scene"]}
    assert len(counts) == audit["cohort_scenes"] == 24
    assert len({name for name, _ in counts}) == 4
    assert audit["benchmark_frames"] == 1961
    assert audit["exact_matches"] == audit["near_duplicates"] == 0
    assert not audit["cross_scene_near_duplicates"]
    assert samples == Counter(
        ((r["source_id"], r["scene_index"]), r["sample_index"]) for r in audit["frames"]
    )
