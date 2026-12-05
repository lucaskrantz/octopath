# Dataset and asset provenance

Three supplementary clips from the `Callistoctopus furvus` ethogram comprise the local acquisition pilot. The footage is CC BY 4.0. Attribute C. E. O'Brien, Emily Lekas and Tatiana Leite, *Videos used in creating ethograms for Callistoctopus furvus*, v2, Zenodo, July 7, 2025, and disclose any edits or overlays when sharing a derived clip. [Zenodo footage and rights](https://zenodo.org/records/15863053)

| Asset | Bytes | Duration |
| --- | ---: | ---: |
| `furvus-bipedal-04` | 31,811,821 | 31.40 s |
| `furvus-eyebrow-01` | 62,585,366 | 24.18 s |
| `furvus-trumpetfish-06` | 98,464,470 | 38.18 s |

Their download URLs, publisher MD5 values and locally verified SHA-256 values live in [configs/sources.yaml](../configs/sources.yaml). Acquisition records actual file sizes and SHA-256 in `data/manifests/media.json`. Keep the pilot clips in one recording group until their recording and specimen relationships establish otherwise. The Dryad tables and listed third-party media are separate from the acquired footage. [Dryad record](https://doi.org/10.5061/dryad.83bk3jb2x)

The Roboflow candidates contain octopus or related labels, but original media rights, independent groups and exhaustive whole-octopus labels remain unverified. UVOT400 describes reviewed single-object boxes. Rights need review per source clip and other octopuses may be unlabelled. FathomNet's challenge is positive-unlabeled and requires permission checks per image and annotation. The Davidson Seamount release supplies CC BY 4.0 multi-view expedition recordings and point tracks, which require visible-extent boxes and recording-group review before use. [Roboflow Octopus workspace](https://universe.roboflow.com/octopus-dataset) · [UVOT400](https://github.com/BasitAlawode/UVOT400) · [FathomNetCLEF](https://www.imageclef.org/FathomNetCLEF2026) · [Davidson Seamount release](https://zenodo.org/records/10795493)

## Add local recordings

Use the source manifest structure in [configs/sources.yaml](../configs/sources.yaml) with `schema_version: 1` and a `sources` list. Give each source a unique `source_id`, a reference, creator, version, license, attribution, notes, permitted uses and `access: local`. For a verified source, set `status: verified` and list the assets. Each asset needs an `asset_id`, `recording_group_id`, `media_type`, and a `reference` path relative to the YAML file. Group derived clips, extracted frames and repeated specimens before splitting.

```bash
uv run --no-sync octopus data acquire --sources configs/local-sources.yaml --output data
```

Replace `configs/local-sources.yaml` with the path to your manifest. Acquisition checks configured sizes and checksums, copies the media under `data/raw`, and writes `data/manifests/review-queue.json`. The review queue reflects annotation status at acquisition time. If you acquire or review more footage, use the media manifest for current annotation status.

Automatic splitting requires reviewed labels and rights for both training and evaluation on each train, validation or test candidate. `data prepare` freezes recording-group assignment in `data/manifests/split.json` and records versioned exports in `data/manifests/prepared.json`. It samples reviewed detection frames at 1.5 Hz by default, generates YOLO labels and MOT ground truth, and fingerprints canonical labels. Empty YOLO files represent explicitly reviewed negatives. Use a separate dataset root for a new split version.

## Detector checkpoint

YOLOX-Nano uses the original Megvii COCO transfer checkpoint from release `0.1.1rc0` under the upstream Apache 2.0 distribution. The LibreYOLO adapter is MIT-licensed. YOLO11n was replaced because deployment licensing requirements were unspecified and Ultralytics states its trained models fall under AGPL by default. Keep the upstream notices with redistributed derivatives and verify footage and training-data terms independently before distributing a fine-tuned model. [Megvii license](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) · [Megvii checkpoint release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) · [LibreYOLO YOLOX license table](https://www.libreyolo.com/docs/v1.6.0/models/yolox) · [Ultralytics terms](https://www.ultralytics.com/license)

`train detector` retrieves and verifies the default upstream file after validating the dataset. Its SHA-256 is `cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b`. The COCO checkpoint has 80 generic classes and cannot serve as the project's octopus detector.
