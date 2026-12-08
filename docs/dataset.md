# Dataset and asset provenance

Three supplementary clips from the `Callistoctopus furvus` ethogram comprise the local acquisition pilot. The footage is CC BY 4.0. Attribute C. E. O'Brien, Emily Lekas and Tatiana Leite, *Videos used in creating ethograms for Callistoctopus furvus*, v2, Zenodo, July 7, 2025, and disclose any edits or overlays when sharing a derived clip. [Zenodo footage and rights](https://zenodo.org/records/15863053)

| Asset | Bytes | Duration |
| --- | ---: | ---: |
| `furvus-bipedal-04` | 31,811,821 | 31.40 s |
| `furvus-eyebrow-01` | 62,585,366 | 24.18 s |
| `furvus-trumpetfish-06` | 98,464,470 | 38.18 s |

Their download URLs, publisher MD5 values and locally verified SHA-256 values live in [configs/sources.yaml](../configs/sources.yaml). Acquisition records actual file sizes and SHA-256 in `data/manifests/media.json`. Keep the pilot clips in one recording group until their recording and specimen relationships establish otherwise. The Dryad tables and listed third-party media are separate from the acquired footage. [Dryad record](https://doi.org/10.5061/dryad.83bk3jb2x)

## Gathered field corpus

Acquisition now covers 73 videos from 27 verified sources (4.61 GB, 44.1 minutes, 49 recording groups) and 1,600 iNaturalist photographs from 5 sources (0.81 GB, 1,343 groups), 5.42 GB in total. `octopus data acquire --sources configs/sources.yaml --output data` copied every file into `data/raw/` and recorded sizes and SHA-256 in `data/manifests/media.json`. `octopus data validate --dataset data --pre-split` reports zero errors over 1,673 assets.

| Source group | Assets | Licence | Content |
| --- | ---: | --- | --- |
| `furvus-zenodo` | 3 | CC BY 4.0 | Ethogram pilot, one recording group |
| `figshare-*` (18 articles) | 24 | CC BY 4.0; one article states no licence | Peer-reviewed supplementary movies: *Octopus vulgaris*, *O. bimaculoides*, *O. berrima* hatchlings, *O. sinensis*, *Hapalochlaena lunulata*, *Abdopus* mating, *Amphioctopus mototi* baited remote video |
| `commons-plos-striped-octopus`, `commons-plos-octopus-maya`, `commons-octopus-arm-kinematics` | 12 | CC BY 2.5 to 4.0 | PLOS and Frontiers movies: body patterns, chemical tools during crab predation, puzzle solving, arm kinematics |
| `commons-noaa-deep-sea` | 6 | Public domain | NOAA Ocean Exploration ROV dives, one group per dive |
| `commons-misc-octopus-clips` | 18 | Mixed CC0, CC BY and CC BY-SA, credited per clip | Field and aquarium clips from individual Commons authors, one group per clip |
| `commons-kora27-red-sea` | 4 | CC BY-SA 4.0 | Kora27 diver footage, *Octopus vulgaris* at one Red Sea reef, 45 to 130 seconds per clip |
| `commons-plos-puzzle-octopus`, `commons-plos-sucker-morphology` | 4 | CC BY 2.5 to 4.0 | PLOS puzzle-solving and sucker-adhesion movies |
| `inat-octopoda-<licence>` (5 sources) | 1,600 | CC0, CC BY, CC BY-SA and CC BY-NC | Research-grade iNaturalist Octopoda photographs across 67 taxa, one still per observation, credited per photographer in `data/manifests/attribution.json` |

Use of any licence was approved for this corpus, so the manifest accepts all of it while `permitted_uses` still marks `demo` only for licences that allow it. Three Commons clips had been removed for decode failures. Two of them (PLOS *O. maya* s009 and s012) failed on empty Theora packets, which the decoder now skips, so they are acquired; the third (striped-octopus s001) has genuinely non-monotonic presentation timestamps and stays out. Non-octopus Commons matches, food-preparation clips, animation and synthetic footage were filtered out before staging.

## Camera modes

The 73 videos include 30 `static` and 43 `moving` clips. Frame samples across each clip were
compared using fixed landmarks such as reef contours, tank seams, and equipment. A view was
classified as `static` when these landmarks held position within shots. Panning, changes in scale
or perspective, and ROV footage were classified as `moving`. Shot cuts, lighting changes, and
animal motion were considered separately. The `stabilised` value is reserved for footage with
evidence of stabilisation. One featureless recording uses `moving` provisionally to retain camera
motion estimation. [Per-clip evidence and timestamps](camera-modes.md)

The reviewed values live in the source configuration. Running acquisition on the existing corpus
verifies each file and fills unknown video modes from the configuration. Existing assignments
take precedence. All 73 files are already acquired locally.
[Source configuration](../configs/sources.yaml)

```bash
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
```

## Staging and resuming a harvest

Publisher archives do not always expose a filename-suffixed download URL or a checksum the acquirer can verify, so bulk harvests are staged first and registered as `access: local` entries that point at `data/staging/<source_id>/`. The tooling is in `tools/harvest/`:

```bash
uv run --no-sync python tools/harvest/plan.py    # rebuild plan.json from the cached searches
uv run --no-sync python tools/harvest/stage.py commons figshare inat
uv run --no-sync python tools/harvest/emit.py    # append staged assets to configs/sources.yaml
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
```

`stage.py` verifies publisher MD5 and SHA-1 where they exist, records SHA-256, decodes each video once, and skips files that are already staged. Wikimedia rate-limits bulk downloads, so its clips are fetched one at a time with backoff; the retries are deliberate and a rerun resumes at the first missing file. All 47 planned Commons clips are staged, including the four Kora27 Red Sea clips and both PLOS pairs that rate limiting had left outstanding.

All 1,600 iNaturalist Octopoda photographs are staged and acquired. Per-photographer credit is generated into `data/manifests/attribution.json` by `tools/harvest/attribution.py`. The assets are grouped by observer, date and place so repeat sightings of one animal cannot straddle a split. See [iNaturalist stills in detector training](#inaturalist-stills-in-detector-training) for their role and licence restrictions.

The Roboflow candidates contain octopus or related labels, but original media rights, independent groups and exhaustive whole-octopus labels remain unverified. UVOT400 describes reviewed single-object boxes. Rights need review per source clip and other octopuses may be unlabelled. FathomNet's challenge is positive-unlabeled and requires permission checks per image and annotation. The Davidson Seamount release supplies CC BY 4.0 multi-view expedition recordings and point tracks, which require visible-extent boxes and recording-group review before use. [Roboflow Octopus workspace](https://universe.roboflow.com/octopus-dataset) · [UVOT400](https://github.com/BasitAlawode/UVOT400) · [FathomNetCLEF](https://www.imageclef.org/FathomNetCLEF2026) · [Davidson Seamount release](https://zenodo.org/records/10795493)

## iNaturalist stills in detector training

Use individually reviewed underwater stills as supplemental boxed positives in a later detector
training dataset. Keep the first detector split video-only so it establishes a baseline on the
deployment medium. Preserve the reviewed video groups for validation and test when adding stills.
The current automatic split assigns reviewed recording groups across train, validation and test,
so this later dataset version needs an explicit training-only assignment that preserves recording
groups and duplicate checks. Admit a still after exhaustive review of its single frame, with a
box around the visible extent of each octopus. Leave shell-only photos, abstentions, and photos
outside the underwater camera setting out of this training cohort.
[Annotation protocol](annotation.md) · [Automatic splitting](../src/octopus/datasets/split.py)

Direct visual review covered 48 photographs from 48 recording groups spanning 17 taxa listed in
the attribution manifest. The sample was selected by a reproducible hash ordering with one image
per recording group. Review yielded 40 boxes across 39 photos (81.3% box coverage), two clear
negatives and seven abstentions (14.6%). The median box occupied 50.6% of the image area, with a
range of 9.6% to 100%. Thirty-four photos (70.8% of the sample) had boxes and matched the underwater
camera setting. These are annotation-yield measurements from one reviewer.
The large median box area makes a held-out video comparison important before drawing conclusions
about smaller animals in footage. The report records the selection rule, asset hashes, boxes and
judgments. [Stills review report](../tools/annotate/evidence/inat-stills-report.json)

Of the 1,600 photos, 1,399 are CC BY-NC and another 44 are CC BY-NC-SA. Their source records exclude
`demo` from `permitted_uses`. Apply each source's recorded permissions and keep per-photo
attribution when admitting stills. [Source configuration](../configs/sources.yaml)

## Add local recordings

Use the source manifest structure in [configs/sources.yaml](../configs/sources.yaml) with `schema_version: 1` and a `sources` list. Give each source a unique `source_id`, a reference, creator, version, license, attribution, notes, permitted uses and `access: local`. For a verified source, set `status: verified` and list the assets. Each asset needs an `asset_id`, `recording_group_id`, `media_type`, and a `reference` path relative to the YAML file. Group derived clips, extracted frames and repeated specimens before splitting.

```bash
uv run --no-sync octopus data acquire --sources configs/local-sources.yaml --output data
```

Replace `configs/local-sources.yaml` with the path to your manifest. Acquisition checks configured sizes and checksums, copies the media under `data/raw`, and writes `data/manifests/review-queue.json`. The review queue reflects annotation status at acquisition time. If you acquire or review more footage, use the media manifest for current annotation status.

Automatic splitting requires reviewed labels and rights for both training and evaluation on each train, validation or test candidate. `data prepare` freezes recording-group assignment in `data/manifests/split.json` and records versioned exports in `data/manifests/prepared.json`. It samples reviewed detection frames at 1.5 Hz by default, generates YOLO labels and MOT ground truth, and fingerprints canonical labels. Empty YOLO files represent explicitly reviewed negatives. Use a separate dataset root for a new split version.

The first prepared dataset uses three exhaustively reviewed video clips and seed 42. Rebuild it
from the acquired corpus in a separate dataset root such as `data/reviewed-pilot`.
[Reviewed cohort and setup](annotation.md#first-reviewed-cohort)

## Detector checkpoint

YOLOX-Nano uses the original Megvii COCO transfer checkpoint from release `0.1.1rc0` under the upstream Apache 2.0 distribution. The LibreYOLO adapter is MIT-licensed. YOLO11n was replaced because deployment licensing requirements were unspecified and Ultralytics states its trained models fall under AGPL by default. Keep the upstream notices with redistributed derivatives and verify footage and training-data terms independently before distributing a fine-tuned model. [Megvii license](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) · [Megvii checkpoint release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) · [LibreYOLO YOLOX license table](https://www.libreyolo.com/docs/v1.6.0/models/yolox) · [Ultralytics terms](https://www.ultralytics.com/license)

`train detector` retrieves and verifies the default upstream file after validating the dataset. Its SHA-256 is `cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b`. The COCO checkpoint has 80 generic classes and cannot serve as the project's octopus detector.
