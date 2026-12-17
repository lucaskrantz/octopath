"""Pre-register the T-039 held-out recording groups before any frame is reviewed.

The selection is a content-blind hash order over the Tasman Fracture deployment sites, fixed
before a single frame of the acquisition was opened and before any detector was fitted. Running
this module re-derives the same selection from the catalogue and refuses if the committed record
names different groups.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from catalogue import NOAA_ITEMS, TASMAN_FILES

from octopus.io import checksum, write_json

PACK = Path(__file__).resolve().parent
COHORT_VERSION = "cohort-bruv-v1"
RULE_SEED = "bruv-holdout-v1"
HOLDOUT_SITES = 4
HOLDOUT = PACK / "verification" / "holdout.json"


def tasman_groups() -> list[str]:
    return sorted({f"bruv-tasfracture-site-{name.split('_')[1]}" for name in TASMAN_FILES})


def rank(group_id: str) -> str:
    return sha256(f"{RULE_SEED}:{group_id}".encode()).hexdigest()


def selection() -> dict:
    ranked = sorted(tasman_groups(), key=rank)
    held = ranked[:HOLDOUT_SITES]
    return {
        "schema_version": 1,
        "cohort_version": COHORT_VERSION,
        "registered_on": "2026-12-12",
        "rule": (
            "Hold out the four Tasman Fracture deployment sites whose SHA-256 of "
            f"'{RULE_SEED}:<recording_group_id>' sorts first, computed over the acquisition "
            "catalogue before any frame was reviewed. The rule is content-blind: it reads group "
            "identifiers only, never a frame, a label, a detector score or a clip duration, so it "
            "cannot select sites for how well or how badly a model performs on them."
        ),
        "why_four": (
            "The ticket floors the hold-out at four whole sites. Four of 23 BRUV sites leaves 19 "
            "sites (24 clips) for training, which is the split that keeps a multi-site training "
            "domain while still reserving a whole-site measurement."
        ),
        "stratification": (
            "Only the BRUV deployment sites are eligible. The five NOAA Ocean Exploration dives "
            "are ROV transects, not baited deployments, and are kept in training so that the "
            "reserved measurement stays on the deployment domain this cohort exists for."
        ),
        "held_out_recording_groups": held,
        "held_out_rank": {group: i + 1 for i, group in enumerate(ranked) if group in held},
        "ranked_groups": ranked,
        "rule_sha256": sha256(RULE_SEED.encode()).hexdigest(),
        "site_clips": {
            group: [name for name in TASMAN_FILES if f"_{group.rsplit('-', 1)[1]}_" in name]
            for group in held
        },
        "noaa_groups_kept_in_training": [item["recording_group_id"] for item in NOAA_ITEMS],
        "chosen_before": (
            "Any detector fit, any frame review and any measurement. This record was committed "
            "before the first review sheet was rendered."
        ),
        "use": (
            "The held-out sites carry reviewed labels and are assigned the reserved test split. "
            "They must not be used for model selection, early stopping, threshold choice or any "
            "other tuning decision; a model measured on them has to arrive already frozen."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed record")
    arguments = parser.parse_args()
    record = selection()
    record["selection_sha256"] = checksum_document(record)
    if arguments.check:
        committed = json.loads(HOLDOUT.read_text())
        if committed != record:
            raise SystemExit("held-out selection differs from the committed record")
        print(f"held-out selection matches: {record['held_out_recording_groups']}")
        return
    write_json(HOLDOUT, record)
    print(f"held out {record['held_out_recording_groups']} {record['selection_sha256']}")


def checksum_document(record: dict) -> str:
    return sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    main()
