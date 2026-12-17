"""The operator-authorized provenance path, and the verified path it must never replace."""

import cv2
import numpy as np
import pytest
import yaml

from octopus.datasets.acquire import acquire
from octopus.datasets.manifest import OperatorAuthorization, Source, load_manifest, save_rows
from octopus.datasets.validate import validate


def fixture(tmp_path):
    """One local source with two synthetic stills, ready to acquire."""
    entries = []
    for index in range(2):
        path = tmp_path / f"still-{index}.png"
        assert cv2.imwrite(
            str(path), np.random.default_rng(index).integers(0, 256, (40, 60, 3), dtype=np.uint8)
        )
        entries.append(
            {
                "asset_id": f"still-{index}",
                "recording_group_id": f"group-{index}",
                "reference": path.name,
                "media_type": "image",
            }
        )
    ruling = OperatorAuthorization(
        reference="operator ruling, recorded 2026-12-11",
        dated="2026-12-11",
        scope="any content, regardless of licence",
        statement="The operator has authorized use of any content regardless of licence.",
    )
    return entries, ruling


def source(entries, ruling, status="operator-authorized", **overrides):
    fields = {
        "source_id": "bruv-test",
        "reference": "synthetic fixtures",
        "creator": "test",
        "version": "test-1",
        "license": "no licence published with the index",
        "attribution": "Attribution as published",
        "permitted_uses": ["annotation", "training", "evaluation"],
        "access": "local",
        "status": status,
        "notes": "synthetic fixture",
        "assets": entries,
    }
    fields.update(overrides)
    if ruling is not None:
        fields["operator_authorization"] = ruling.model_dump(mode="json")
    return fields


def specification(tmp_path, fields):
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "sources": [fields]}))
    return path


def test_operator_authorization_is_acquired_and_validated(tmp_path):
    entries, ruling = fixture(tmp_path)
    root = tmp_path / "data"
    report = acquire(specification(tmp_path, source(entries, ruling)), root)
    assert report["quarantine"] == []
    sources, assets = load_manifest(root)
    assert sources[0].status == "operator-authorized"
    assert sources[0].operator_authorization == ruling
    assert {asset.license_status for asset in assets} == {"operator-authorized"}
    assert validate(root)["errors"] == []


def test_operator_authorization_requires_the_ruling_itself(tmp_path):
    entries, ruling = fixture(tmp_path)
    root = tmp_path / "data"
    fields = source(entries, None)
    with pytest.raises(ValueError, match="without a recorded authorization"):
        acquire(specification(tmp_path, fields), root)


def test_operator_authorized_asset_cannot_ride_a_verified_source(tmp_path):
    entries, ruling = fixture(tmp_path)
    root = tmp_path / "data"
    acquire(specification(tmp_path, source(entries, ruling)), root)
    sources, _ = load_manifest(root)
    sources[0].status = "verified"
    save_rows(root, "sources", sources)
    errors = validate(root)["errors"]
    assert any("differs from its verified source" in error for error in errors)


def test_verified_source_cannot_claim_the_operator_authorization(tmp_path):
    entries, ruling = fixture(tmp_path)
    root = tmp_path / "data"
    acquire(specification(tmp_path, source(entries, ruling, status="verified")), root)
    sources, assets = load_manifest(root)
    assert [asset.license_status for asset in assets] == ["verified", "verified"]
    sources[0].operator_authorization = ruling
    assets[0].license_status = "operator-authorized"
    save_rows(root, "sources", sources)
    save_rows(root, "media", assets)
    assert any(
        "differently licensed" in error or "differs" in error for error in validate(root)["errors"]
    )


def test_unrecorded_status_stays_inadmissible(tmp_path):
    entries, ruling = fixture(tmp_path)
    root = tmp_path / "data"
    acquire(specification(tmp_path, source(entries, ruling)), root)
    sources, _ = load_manifest(root)
    sources[0].status = "restricted"
    save_rows(root, "sources", sources)
    assert any("not admissible" in error for error in validate(root)["errors"])


def test_verified_source_still_needs_its_own_licence_fields(tmp_path):
    entries, _ = fixture(tmp_path)
    root = tmp_path / "data"
    acquire(specification(tmp_path, source(entries, None, status="verified")), root)
    sources, _ = load_manifest(root)
    sources[0].license = ""
    save_rows(root, "sources", sources)
    assert any("missing verified source provenance" in error for error in validate(root)["errors"])


def test_operator_authorization_date_is_required():
    with pytest.raises(ValueError):
        OperatorAuthorization(reference="x", dated="11 December 2026", scope="s", statement="s")


def test_manifest_round_trips_the_authorization(tmp_path):
    entries, ruling = fixture(tmp_path)
    fields = source(entries, ruling)
    assert Source.model_validate(fields).operator_authorization == ruling
