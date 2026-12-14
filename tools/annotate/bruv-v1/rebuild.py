"""Prove the T-039 cohort rebuilds byte for byte.

Two independent builds into fresh directories must produce the same cohort fingerprint and the same
files, byte for byte, including the exported JPEG frames. The report is written to
``verification/rebuild.json`` and compared with the committed copy.
"""

import argparse
import json
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path

from build import install

from octopus.io import checksum, read_json, write_json

PACK = Path(__file__).resolve().parent
OUT = PACK / "verification" / "rebuild.json"


def tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): checksum(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def run(source: Path, builds: int = 2) -> dict:
    fingerprints, trees, versions = [], [], []
    with tempfile.TemporaryDirectory(dir=source.parent) as temp:
        for index in range(builds):
            target = Path(temp) / f"build-{index}"
            manifest = install(source, target, rehearse=True)
            fingerprints.append(manifest["fingerprint"])
            versions.append(manifest["cohort_version"])
            trees.append(tree(target))
            shutil.rmtree(target)
    first = trees[0]
    identical = all(other == first for other in trees[1:])
    differing = sorted(
        {
            name
            for other in trees[1:]
            for name in set(first) ^ set(other)
            | {key for key in set(first) & set(other) if first[key] != other[key]}
        }
    )
    return {
        "schema_version": 1,
        "cohort_version": versions[0],
        "builds": builds,
        "cohort_fingerprints": sorted(set(fingerprints)),
        "identical_fingerprints": len(set(fingerprints)) == 1,
        "files_per_build": len(first),
        "byte_identical_files": len(first) - len(differing),
        "differing_files": differing,
        "byte_identical": identical and len(set(fingerprints)) == 1,
        "tree_sha256": sha256(json.dumps(first, sort_keys=True).encode()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="dataset root holding staging/")
    parser.add_argument("--builds", type=int, default=2)
    parser.add_argument("--check", action="store_true", help="compare with the committed report")
    arguments = parser.parse_args()
    report = run(arguments.source.resolve(), arguments.builds)
    if arguments.check:
        if read_json(OUT) != report:
            raise SystemExit("the rebuild report differs from the committed report")
        print(f"rebuild report matches: {report['byte_identical']}")
        return
    write_json(OUT, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
