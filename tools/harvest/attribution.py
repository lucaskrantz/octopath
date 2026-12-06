"""Write data/manifests/attribution.json: per-photograph credit for harvested iNaturalist stills.

The source schema carries one attribution string per collection, so photograph-level credit
(photographer, licence, observation page, taxon) lives in its own manifest. Run from the
repository root after plan.py and before emit.py:

    uv run --no-sync python tools/harvest/attribution.py
"""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = json.loads((ROOT / "tools" / "harvest" / "plan.json").read_text())
SELECTION = json.loads((ROOT / "tools" / "harvest" / "inat_selection.json").read_text())
OUTPUT = ROOT / "data" / "manifests" / "attribution.json"
CREDIT = re.compile(r"^\(c\)\s+(?P<name>.+?),\s+some rights reserved", re.IGNORECASE)


def photographer(row: dict) -> tuple[str, str]:
    """Return the display name and iNaturalist login for one observation."""
    match = CREDIT.match(row.get("attribution") or "")
    name = match.group("name").strip() if match else row["login"]
    return name, row["login"]


def entries() -> list[dict]:
    by_obs = {row["obs_id"]: row for row in SELECTION}
    out = []
    for source in PLAN.get("inat", []):
        for asset in source["assets"]:
            row = by_obs.get(asset["obs"])
            if row is None:
                raise ValueError(f"no cached iNaturalist observation for {asset['asset_id']}")
            name, login = photographer(row)
            out.append(
                {
                    "asset_id": asset["asset_id"],
                    "source_id": source["source_id"],
                    "photographer": name,
                    "photographer_login": login,
                    "photographer_url": f"https://www.inaturalist.org/people/{login}",
                    "license": source["license"],
                    "observation_url": asset["uri"],
                    "taxon": asset["taxon"],
                    "photo_url": asset["reference"],
                }
            )
    return out


def main() -> None:
    rows = entries()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps({"schema_version": 1, "attribution": rows}, indent=1) + "\n",
        encoding="utf-8",
    )
    licences = Counter(row["license"] for row in rows)
    print(f"wrote {len(rows)} credits for {len({r['photographer_login'] for r in rows})} observers to "
          f"{OUTPUT.relative_to(ROOT)}")
    for licence, count in sorted(licences.items()):
        print(f"   {licence:<18} {count}")


if __name__ == "__main__":
    main()
