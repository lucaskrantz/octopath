"""Render staged harvest assets from plan.json into configs/sources.yaml.

Only assets whose staged file exists are written, so a partial harvest stays valid.
Run from the repository root:

    uv run --no-sync python tools/harvest/emit.py
    uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = json.loads((ROOT / "tools" / "harvest" / "plan.json").read_text())
SOURCES = ROOT / "configs" / "sources.yaml"
NO_DEMO = ("NC", "ND", "SA")
KEY_ORDER = ("source_id", "reference", "creator", "version", "license", "attribution", "permitted_uses",
             "access", "status", "notes")
ASSET_ORDER = ("asset_id", "recording_group_id", "reference", "sha256", "md5", "size_bytes", "media_type",
               "video_id", "camera_mode", "split")
PRIVATE = {"sha1", "md5", "obs", "credit", "taxon", "uri", "filename", "title", "license", "artist"}


def scalar(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    plain = (
        text
        and text == text.strip()
        and text[0] not in "-? "
        and not any(character in text for character in ':#{}[],&*!|>\'"%@`\n')
    )
    return text if plain else '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render_source(source, assets):
    licence = source["license"]
    uses = ["annotation", "training", "evaluation"]
    if not any(code in licence for code in NO_DEMO):
        uses.append("demo")
    lines = [f"  - source_id: {scalar(source['source_id'])}"]
    for key in KEY_ORDER[1:]:
        if key == "permitted_uses":
            lines.append(f"    permitted_uses: [{', '.join(uses)}]")
        elif key == "access":
            lines.append("    access: local")
        elif key == "status":
            lines.append("    status: verified")
        else:
            lines.append(f"    {key}: {scalar(source[key])}")
    lines.append("    assets:")
    for asset in assets:
        first = True
        for key in ASSET_ORDER:
            value = asset.get(key)
            if value is None and key not in ("asset_id", "recording_group_id", "reference", "media_type"):
                continue
            prefix = "      - " if first else "        "
            lines.append(f"{prefix}{key}: {scalar(value)}")
            first = False
    return "\n".join(lines)


def staged_path(source_id, asset_id):
    folder = ROOT / "data" / "staging" / source_id
    if not folder.is_dir():
        return None
    for candidate in sorted(folder.iterdir()):
        stem, suffix = candidate.name.rsplit(".", 1) if "." in candidate.name else (candidate.name, "")
        if stem == asset_id and suffix and candidate.is_file():
            return candidate
    return None


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    text = SOURCES.read_text()
    blocks, total = [], 0
    for group in ("commons", "figshare", "inat"):
        for source in PLAN.get(group, []):
            if f"source_id: {source['source_id']}" in text:
                continue
            assets = []
            for asset in source["assets"]:
                path = staged_path(source["source_id"], asset["asset_id"])
                if path is None:
                    continue
                asset["reference"] = f"../data/staging/{source['source_id']}/{path.name}"
                asset["sha256"] = digest(path)
                asset["size_bytes"] = path.stat().st_size
                assets.append(asset)
            if not assets:
                continue
            blocks.append(render_source(source, assets))
            total += len(assets)
    if not blocks:
        print("nothing new to emit")
        return
    SOURCES.write_text(text.rstrip("\n") + "\n" + "\n".join(blocks) + "\n")
    print(f"emitted {len(blocks)} sources and {total} assets into {SOURCES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
