"""Install the first reviewed video cohort from an acquired Octopath dataset."""

import argparse
import shutil
import tempfile
from pathlib import Path

from octopus.datasets.convert import import_labels
from octopus.datasets.manifest import load_manifest, save_rows
from octopus.datasets.validate import validate
from octopus.io import dataset_path

REVIEW = Path(__file__).resolve().parent


def install(source: Path, output: Path) -> int:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise ValueError(f"reviewed dataset destination already exists: {output}")

    label_files = sorted((REVIEW / "labels").glob("*.json"))
    sources, media = load_manifest(source)
    media_by_id = {asset.asset_id: asset for asset in media}
    asset_ids = {path.stem for path in label_files}
    if missing := asset_ids - media_by_id.keys():
        raise ValueError(f"reviewed assets missing from acquisition: {', '.join(sorted(missing))}")
    cohort = [media_by_id[path.stem] for path in label_files]
    source_ids = {asset.source_id for asset in cohort}
    cohort_sources = [
        record.model_copy(update={"assets": [a for a in record.assets if a.asset_id in asset_ids]})
        for record in sources
        if record.source_id in source_ids
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        evidence = staging / "annotations" / "evidence"
        evidence.mkdir(parents=True)
        for asset in cohort:
            if asset.split == "demo":
                raise ValueError(f"reviewed asset is reserved for demo: {asset.asset_id}")
            asset.split = None
            original = dataset_path(source, asset.relative_path)
            target = dataset_path(staging, asset.relative_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
            name = f"{asset.asset_id}.json"
            shutil.copyfile(REVIEW / "evidence" / name, evidence / name)
        save_rows(staging, "sources", cohort_sources)
        save_rows(staging, "media", cohort)
        count = import_labels(REVIEW / "labels", staging)
        report = validate(staging)
        if report["errors"]:
            raise ValueError(f"reviewed dataset failed validation: {report['errors'][0]}")
        staging.rename(output)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="acquired dataset root")
    parser.add_argument("--output", type=Path, required=True, help="new reviewed dataset root")
    args = parser.parse_args()
    try:
        count = install(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Installed {count} reviewed labels in {args.output}")


if __name__ == "__main__":
    main()
