"""Create blind packets or replay reviewed evidence into a fresh output directory."""

import argparse
from pathlib import Path

from octopus.annotation.references import Audit, Selection, freeze, packets
from octopus.io import fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "extraction", "selection", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--audit", type=Path, help="Freeze a reviewed window instead of emitting packets"
    )
    args = parser.parse_args()
    selection = Selection.model_validate_json(args.selection.read_text())
    if args.audit:
        audit = Audit.model_validate_json(args.audit.read_text())
        result = freeze(args.extraction, args.source, selection, audit, args.output)
        print("reference", fingerprint(result))
    else:
        packets(args.extraction, args.source, selection, args.output)
        print("selection", fingerprint(selection.model_dump()))


if __name__ == "__main__":
    main()
