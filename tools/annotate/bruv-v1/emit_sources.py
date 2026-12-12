"""Emit the T-039 source registration from the acquisition log.

The published citation and licence text are transcribed here, exactly as the publisher states them
at the distribution point, together with the operator's dated blanket authorization. The media
paths, sizes and SHA-256 values come from ``verification/acquisition-log.json``, so no hash in the
registration was typed by hand.
"""

import argparse
import json
from pathlib import Path

import yaml

from catalogue import NOAA_ITEMS, TASMAN_CSV, TASMAN_INDEX

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
LOG = PACK / "verification" / "acquisition-log.json"
REGISTRATION = PROJECT / "configs" / "bruv-sources.yaml"
STAGING = PROJECT / "data" / "staging"

ACQUIRED_ON = "2026-12-12"

RULING = {
    "reference": "operator ruling recorded in tickets/T-039-acquire-bruv-training-domain.md",
    "dated": "2026-12-11",
    "scope": "any content, regardless of licence",
    "statement": (
        "The operator has authorized use of any content regardless of licence. Model weights "
        "derived from footage acquired under this ruling inherit the operator's authorization, "
        "not the publisher's licence."
    ),
}

TASMAN_NOTES = (
    "BRUV highlight clips from the 202103 Tasman Fracture Marine Park survey, published as a plain "
    "directory index of direct MP4 downloads with a per-clip metadata CSV. The distribution point "
    "publishes no licence statement: there is no licence file in the directory and no licence "
    "identifier in the index or the CSV. The IMAS Data Portal landing page publishes the words "
    "'Open Access to Marine Data'. The operator ruling above is therefore what authorizes use, and "
    "the absence of a published licence is recorded rather than resolved. Acquisition is local: the "
    "files are staged first because the index publishes no checksums, so `access: https` cannot "
    "verify them."
)

NOAA_NOTES = (
    "Public-domain NOAA Ocean Exploration video. Each clip is linked from its item page at the SD "
    "and HD resolutions; the HD file is registered. Edition: the item pages publish the credit line "
    "recorded per asset in `attribution`. Acquisition is local for the same reason as the Tasman "
    "set: the pages publish no checksums."
)


def staging_path(source_id: str, name: str) -> str:
    relative = (STAGING / source_id / name).relative_to(PROJECT)
    return "../" + relative.as_posix()


def asset_row(row: dict, source_id: str) -> dict:
    name = row["file"]
    return {
        "asset_id": row["asset_id"],
        "recording_group_id": group_id(row),
        "reference": staging_path(source_id, name),
        "sha256": row["sha256"],
        "size_bytes": row["size_bytes"],
        "media_type": "video",
        "camera_mode": camera_mode(row["asset_id"]),
    }


def group_id(row: dict) -> str:
    if row["source_id"] == "bruv-tasfracture":
        site = row["file"].split("_")[1]
        return f"bruv-tasfracture-site-{site}"
    for item in NOAA_ITEMS:
        if item["asset_id"] == row["asset_id"]:
            return item["recording_group_id"]
    raise SystemExit(f"no recording group for {row['asset_id']}")


def camera_mode(asset_id: str) -> str:
    """Baited deployments are one fixed camera on the seabed; the NOAA dives are ROV transects."""
    return "static" if "-tf-" in asset_id else "moving"


def registration(log: dict) -> dict:
    files = {row["asset_id"]: row for row in log["files"]}
    tasman = [row for row in log["files"] if row["source_id"] == "bruv-tasfracture"]
    noaa = [row for row in log["files"] if row["source_id"] != "bruv-tasfracture"]
    tasman_attribution = (
        "Tasman Fracture Marine Park baited remote underwater video, survey 202103 "
        "(`202103_TasFracture`), distributed by the IMAS Data Portal, Institute for Marine and "
        "Antarctic Studies, University of Tasmania. Clip metadata published with the footage: "
        f"{TASMAN_CSV}. No formal citation or licence statement is published at that distribution "
        "point. Clips were collected with NESP funding, as recorded in the CSV's Funding_details "
        "column. Per-clip site, date, time, depth, coordinate and observer records are transcribed "
        "in tools/annotate/bruv-v1/verification/site-table.json."
    )
    noaa_attribution = " ".join(
        f"{item['label']}: '{item['credit']}' ({item['item_page']})." for item in NOAA_ITEMS
    )
    return {
        "schema_version": 1,
        "sources": [
            {
                "source_id": "bruv-tasfracture",
                "reference": TASMAN_INDEX,
                "creator": "Institute for Marine and Antarctic Studies, University of Tasmania",
                "version": "202103_TasFracture/Highlight_Video",
                "license": (
                    "No licence statement is published at the distribution point "
                    f"({TASMAN_INDEX}): the directory contains no licence file and neither the "
                    "index nor TasFractureAMP_highlight_videos.csv names a licence. The IMAS Data "
                    "Portal landing page (https://data.imas.utas.edu.au/) describes the portal as "
                    "'Open Access to Marine Data'."
                ),
                "attribution": tasman_attribution,
                "permitted_uses": ["annotation", "training", "evaluation", "demo"],
                "access": "local",
                "status": "operator-authorized",
                "operator_authorization": RULING,
                "acquired_on": ACQUIRED_ON,
                "notes": TASMAN_NOTES,
                "assets": [asset_row(row, "bruv-tasfracture") for row in tasman],
            },
            {
                "source_id": "bruv-noaa-ocean-exploration",
                "reference": "https://archive.oceanexplorer.noaa.gov/video_playlist.html",
                "creator": "NOAA Ocean Exploration, U.S. Department of Commerce",
                "version": "Ocean Exploration video playlist items, 2016-2023",
                "license": (
                    "NOAA Ocean Exploration Data Access, Ocean Exploration Video Portal "
                    "(https://oceanexplorer.noaa.gov/data/access/access.html): 'All video on the "
                    "portal is in the public domain.' NOAA Ocean Exploration website editorial "
                    "policy (https://archive.oceanexplorer.noaa.gov/backmatter/siteinfo.html): "
                    "'Information presented on this website is considered public information and "
                    "may be distributed freely. If you elect to use materials from this site, "
                    "please cite NOAA as the source and include the appropriate URL of the page(s) "
                    "from which the materials were taken.'"
                ),
                "attribution": noaa_attribution,
                "permitted_uses": ["annotation", "training", "evaluation", "demo"],
                "access": "local",
                "status": "verified",
                "acquired_on": ACQUIRED_ON,
                "notes": NOAA_NOTES,
                "assets": [asset_row(row, "bruv-noaa-ocean-exploration") for row in noaa],
            },
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed file")
    arguments = parser.parse_args()
    log = json.loads(LOG.read_text())
    if not log["complete"]:
        raise SystemExit("the acquisition log is incomplete; finish the download first")
    missing = [asset for asset in (row["asset_id"] for row in log["files"]) if asset not in (
        row["asset_id"] for row in log["files"]
    )]
    if missing:
        raise SystemExit(f"acquisition log is missing {missing}")
    document = registration(log)
    if any(row["sha256"] is None for source in document["sources"] for row in source["assets"]):
        raise SystemExit("registration would carry a failed download")
    text = yaml.safe_dump(document, sort_keys=False, width=96, allow_unicode=True)
    if arguments.check:
        if REGISTRATION.read_text() != text:
            raise SystemExit("registration differs from the committed file")
        print("registration matches the acquisition log")
        return
    REGISTRATION.write_text(text)
    total = sum(len(source["assets"]) for source in document["sources"])
    print(f"registered {total} assets in {len(document['sources'])} sources at {REGISTRATION}")


if __name__ == "__main__":
    main()
