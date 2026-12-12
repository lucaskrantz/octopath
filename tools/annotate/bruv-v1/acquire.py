"""Download the T-039 clip catalogue into the gitignored staging area and log every transfer.

Every row records the URL requested, the HTTP status, the transferred byte size and the SHA-256 of
the bytes that landed on disk, so a reader can tell a real transfer from a resumed skip. Reruns
resume: a staged file whose SHA-256 matches the log is not fetched again.
"""

import argparse
import csv
import io
import re
import time
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from octopus.datasets.acquire import media_info
from octopus.io import checksum, read_json, write_json

from catalogue import (
    NOAA_BASE,
    NOAA_ITEMS,
    TASMAN_BASE,
    TASMAN_CSV,
    TASMAN_FILES,
    TASMAN_INDEX,
    TASMAN_NOT_TAKEN,
)

PACK = Path(__file__).resolve().parent
PROJECT = PACK.parents[2]
LOG = PACK / "verification" / "acquisition-log.json"
SITES = PACK / "verification" / "site-table.json"
STAGING = "bruv-v1"
USER_AGENT = "octopath-t039-acquire/1.0 (+research dataset acquisition)"
CHUNK = 1 << 20


def fetch(url: str, timeout: float = 120) -> tuple[bytes, dict]:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read(), {"status": response.status, "url": response.geturl()}


def download(url: str, target: Path, attempts: int = 3) -> dict:
    """Stream one file to ``target``; on failure return the recorded error instead of raising."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, attempts + 1):
        digest, size, status = sha256(), 0, None
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            started = time.time()
            with urlopen(request, timeout=180) as response, partial.open("wb") as handle:
                status = response.status
                while chunk := response.read(CHUNK):
                    handle.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            partial.replace(target)
            return {
                "url": url,
                "http_status": status,
                "size_bytes": size,
                "sha256": digest.hexdigest(),
                "elapsed_s": round(time.time() - started, 1),
                "attempts": attempt,
                "error": None,
            }
        except (HTTPError, URLError, OSError, TimeoutError) as error:
            status = getattr(error, "code", None)
            partial.unlink(missing_ok=True)
            if attempt == attempts:
                return {
                    "url": url,
                    "http_status": status,
                    "size_bytes": size,
                    "sha256": None,
                    "elapsed_s": None,
                    "attempts": attempt,
                    "error": f"{type(error).__name__}: {error}",
                }
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def name_key(name: str) -> str:
    """Match a downloaded name to the publisher's CSV row, which spells some names with spaces."""
    stem = name.lower().rsplit(".", 1)[0]
    return re.sub(r"[^a-z0-9.]", "", stem)


def site_rows() -> dict[str, dict]:
    """Read the publisher's highlight-video CSV into a per-filename deployment record."""
    payload, _ = fetch(TASMAN_CSV)
    rows = {}
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8"))):
        rows[name_key(row["image_name"])] = row
    rows["__sha256__"] = sha256(payload).hexdigest()
    return rows


def index_names() -> set[str]:
    html, _ = fetch(TASMAN_INDEX)
    return set(re.findall(r'href="([^"?/][^"]*\.(?:mp4|avi|csv))"', html.decode("utf-8")))


def tasman_file(name: str) -> str:
    return quote(name)


def staged(path: Path, previous: dict | None) -> bool:
    if not path.is_file() or previous is None or not previous.get("sha256"):
        return False
    return checksum(path) == previous["sha256"] and path.stat().st_size == previous["size_bytes"]


def document(files: list[dict], sites: dict, names: set[str]) -> dict:
    """The committed acquisition log: every transfer, the site table and the skip record."""
    table = []
    for row in files:
        if row["source_id"] != "bruv-tasfracture":
            continue
        meta = sites.get(name_key(row["file"]))
        table.append(
            {
                "asset_id": row["asset_id"],
                "file": row["file"],
                "site": meta["Site"] if meta else None,
                "platform": meta["Platform"] if meta else None,
                "date": meta["Date"] if meta else None,
                "time_on": meta["Time"] if meta else None,
                "time_off": meta["Time.out"] if meta else None,
                "depth_m": meta["Depth"] if meta else None,
                "latitude": meta["Latitude"] if meta else None,
                "longitude": meta["Longitude"] if meta else None,
                "location": meta["Location"] if meta else None,
                "left_camera": meta["Left.cam"] if meta else None,
                "right_camera": meta["Right.cam"] if meta else None,
                "observer": meta["Observer"] if meta else None,
                "management": meta["Status"] if meta else None,
                "in_csv": meta is not None,
                "recording_group_id": f"bruv-tasfracture-site-{meta['Site']}"
                if meta
                else None,
            }
        )
    for item in NOAA_ITEMS:
        table.append(
            {
                "asset_id": item["asset_id"],
                "file": item["path"].rsplit("/", 1)[-1],
                "site": None,
                "platform": "ROV",
                "date": None,
                "time_on": None,
                "time_off": None,
                "depth_m": None,
                "latitude": None,
                "longitude": None,
                "location": item["label"],
                "left_camera": None,
                "right_camera": None,
                "observer": None,
                "management": None,
                "in_csv": None,
                "item_page": item["item_page"],
                "recording_group_id": item["recording_group_id"],
            }
        )
    expected = len(TASMAN_FILES) + len(NOAA_ITEMS)
    return {
        "schema_version": 1,
        "cohort_version": "cohort-bruv-v1",
        "sources": {
            "bruv-tasfracture": {
                "index": TASMAN_INDEX,
                "metadata_csv": TASMAN_CSV,
                "metadata_csv_sha256": sites["__sha256__"],
            },
            "bruv-noaa-ocean-exploration": {"playlist": NOAA_BASE + "/video_playlist.html"},
        },
        "files": files,
        "site_table": table,
        "skipped_duplicates": sorted(TASMAN_NOT_TAKEN),
        "skipped_duplicates_note": TASMAN_NOT_TAKEN,
        "failed": [row["asset_id"] for row in files if not row["sha256"]],
        "counts": {
            "requested": expected,
            "recorded": len(files),
            "acquired": sum(1 for row in files if row["sha256"]),
            "failed": sum(1 for row in files if not row["sha256"]),
            "index_names_seen": len(names),
        },
        "complete": len(files) == expected,
        "missing_from_index": [name for name in TASMAN_FILES if name not in names],
        "total_bytes": sum(row["size_bytes"] or 0 for row in files),
    }


def run(source: Path) -> dict:
    source = source.resolve()
    root = source / "staging" / STAGING
    previous: dict[str, dict] = {}
    if LOG.is_file():
        previous = {row["asset_id"]: row for row in read_json(LOG)["files"]}
    names = index_names()
    sites = site_rows()
    files: list[dict] = []

    def save() -> dict:
        report = document(files, sites, names)
        write_json(LOG, report)
        if report["complete"]:
            write_json(
                SITES,
                {
                    "schema_version": 1,
                    "cohort_version": "cohort-bruv-v1",
                    "grouping_rule": (
                        "One recording group per BRUV deployment (publisher Site number with its "
                        "date and time on station) and per NOAA dive. Stereo camera unit IDs "
                        "(Left.cam/Right.cam) are reused across deployments and are not a "
                        "grouping key."
                    ),
                    "csv_url": TASMAN_CSV,
                    "csv_sha256": sites["__sha256__"],
                    "clips": report["site_table"],
                },
            )
        return report

    for name in TASMAN_FILES:
        asset_id = "bruv-" + name.removesuffix(".mp4").lower().replace("_", "-")
        target = root / "tasfracture" / name
        if staged(target, previous.get(asset_id)):
            row = dict(previous[asset_id])
            row["skipped"] = True
        else:
            row = {"asset_id": asset_id, "source_id": "bruv-tasfracture"}
            row["skipped"] = False
            row.update(download(TASMAN_BASE + tasman_file(name), target))
            if row["sha256"]:
                row.update(media_info(target, "video"))
                row["duration_s"] = round(row["duration_s"], 3)
        row["file"] = name
        row["in_publisher_index"] = name in names
        row["path"] = str(target.relative_to(PROJECT))
        files.append(row)
        print(f"{asset_id} {row['sha256'] and 'ok' or row['error']} {row['size_bytes']}", flush=True)
        save()
    for item in NOAA_ITEMS:
        name = item["path"].rsplit("/", 1)[-1]
        asset_id = item["asset_id"]
        target = root / "noaa" / name
        if staged(target, previous.get(asset_id)):
            row = dict(previous[asset_id])
            row["skipped"] = True
        else:
            row = {"asset_id": asset_id, "source_id": "bruv-noaa-ocean-exploration"}
            row["skipped"] = False
            row.update(download(NOAA_BASE + quote(item["path"]), target))
            if row["sha256"]:
                row.update(media_info(target, "video"))
                row["duration_s"] = round(row["duration_s"], 3)
        row.update({"file": name, "item_page": item["item_page"], "label": item["label"]})
        row["path"] = str(target.relative_to(PROJECT))
        files.append(row)
        print(f"{asset_id} {row['sha256'] and 'ok' or row['error']} {row['size_bytes']}", flush=True)
        save()
    return save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="dataset root holding staging/")
    arguments = parser.parse_args()
    report = run(arguments.source)
    print(
        f"acquired {report['counts']['acquired']}/{report['counts']['requested']} files, "
        f"{report['total_bytes'] / 1e6:.1f} MB, failed {report['failed']}"
    )
