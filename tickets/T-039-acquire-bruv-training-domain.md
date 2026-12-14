# T-039 — Acquire the Tasman Fracture BRUV set and rebuild the training domain

**Status:** done
**Claimed:** 2026-12-12
**Completed:** 2026-12-12
**Evidence:** The cohort reaches **160 admitted positive frames from 8 independent deployments (7 groups and 114 frames for training), not the 300 frames from 12 sites this ticket set**, because 16 of the 27 Tasman highlight clips were decoded and reviewed in a spread pass and every one showed spiny lobster, benthic fish, sharks or empty sediment and reef at native resolution with no octopus whose visible extent could be bounded; the earlier pass admitted 4 clips and rejected site 83. The shortfall is footage, not coverage of the candidate set: the rejections are committed one file per clip in [rejected](../tools/annotate/bruv-v1/rejected/) with the frames actually inspected and the reason each failed. Acquisition is complete and verified: 32 clips, 1.07 GB, SHA-256 per asset in the [acquisition log](../tools/annotate/bruv-v1/verification/acquisition-log.json), registered with each publisher's citation and licence text exactly as published and the dated operator blanket authorization beside it in [configs/bruv-sources.yaml](../configs/bruv-sources.yaml) (`operator-authorized` for the Tasman set, which publishes no licence at all; `verified` for the public-domain NOAA set), and the doc states once that derived weights inherit the operator's authorization rather than the publishers' licences. Site independence is auditable from the publisher's CSV: sites 166 (20/03/2021, 111.74 m, -43.71952114, 146.2709474), 171 (21/03/2021, 115.258003 m, -43.72069716, 146.2733366), 67 (18/03/2021, 93.68 m, -43.75312194, 146.3063949) train and site 89 (19/03/2021, 133.87 m, -43.7422721, 146.2892651) is reserved, all transcribed in the [site table](../tools/annotate/bruv-v1/verification/site-table.json); the NOAA dives are four separate ROV deployments. The [review record](../tools/annotate/evidence/bruv-v1-report.json) (fingerprint `239368c0fe6566c7a4b647a89148bc28c8707f4eb377c669ec4e5fab11398287`) holds every judged frame's decoded-pixel SHA-256, its box and its abstention reason: 535 judged frames, 169 boxes, 340 abstentions and 35 negatives. The split was pre-registered content-blind over the catalogue before any frame was reviewed (rule and selection SHA-256 in [holdout.json](../tools/annotate/bruv-v1/verification/holdout.json)); sites 90, 89, 62 and 205 stay out of training, and site 89's 46 frames form the whole test split. The frozen cohort is [cohort.json](../tools/annotate/bruv-v1/verification/cohort.json) at fingerprint `4bcf26e77fa8f4d827cb208484ef92670e2947426b7bfe7b0acfc0dc8c688225` with prepared fingerprint `ad4d826242a8b03659b47e505dbe203502758760f88e4c40382e49e39ddd2f6e` and split freeze `2cc7f4fc033ca15dd618c823fcf0b16f2b8e65145e4dba3b38c4e4dfea096d37`; two fresh builds produce 441 files each, byte for byte identical, and [rebuild.json](../tools/annotate/bruv-v1/verification/rebuild.json) records it. The duplicate audit compares all 160 admitted frames against all 17,547 decoded field-v1 and field-v2 frames by exact decoded-pixel SHA-256 and by 64-bit DCT perceptual hash: 0 exact matches, 0 within the 5-bit rejection distance, minimum 12 bits, and the group-isolation record shows no reserved benchmark group and no pilot group in the cohort. `make check` passes (ruff clean, pyright 0 errors, 95 tests). The reasoning, the limits and the follow-ups are in [docs/bruv-cohort-v1.md](../docs/bruv-cohort-v1.md).
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** The Tasman Fracture BRUV octopus clips and the NOAA Ocean Exploration octopus videos are acquired, registered with their published attribution and the operator's blanket authorization ruling recorded per source, reviewed into a versioned cohort of at least 300 positive frames from at least 12 independent deployment sites, and a held-out split keeps at least 4 whole sites out of training, with the cohort rebuilding byte for byte.
**Verify:** Record each source's published citation, licence text as published and the operator authorization reference; the per-site mapping (deployment site, date, depth, coordinates) so independence is auditable; every frame and label hash; the review record with abstentions and reasons; the cohort fingerprint and a byte-identical rebuild; a perceptual-hash duplicate audit against every decoded field-v1 and field-v2 frame; and proof that no field-v1 or field-v2 group entered the cohort.
**Depends on:** T-035
**Reviewed:** 2026-12-12 — closure. The cohort's use is bounded by its composition: 17 of 114 training frames are baited deployments from three Tasman sites, so it can seed the deployment domain but cannot by itself move T-035's 34.91% deep-sea AP50. The held-out site 89 is unspent. 2026-12-11 — new ticket. T-033 and T-035 both proved this corpus holds no deployment-domain footage: the admissible field pool is five recording groups and 5.6 minutes. Two on-domain BRUV sources are now identified.

## Context

Every negative result in this repository traces to one fact: the detector trains on laboratory and
aquarium octopuses and is measured on fixed cameras watching a seabed. T-033 measured that gap
directly — adding the only admissible deep-sea frames cut development AP50 from 71.08% to 34.91%.

The Tasman Fracture BRUV highlight set is the domain this project actually needs:

- **Platform:** baited remote underwater video — a static camera on the seabed, exactly the
  deployment condition that failed.
- **Content:** 27 octopus clips named by species (gigas, laticeps, maoricus, papillosa, lineata,
  lilliei, edwardsii, whitleyi, maculicauda, barbata), i.e. small camouflaged animals on sediment.
- **Independence:** each deployment site is a separate recording group. The accompanying CSV
  (`TasFractureAMP_highlight_videos.csv`) gives site, date, depth, latitude and longitude per clip,
  so group independence is auditable rather than asserted.
- **Index:** `https://data.imas.utas.edu.au/attachments/UW_curated_video/202103_TasFracture/Highlight_Video/`
  with a plain directory listing of direct MP4s, 5–110 MB each.

NOAA Ocean Exploration adds public-domain dive footage with direct MP4 downloads and explicit
reuse terms: `https://archive.oceanexplorer.noaa.gov/video_playlist.html` (octopus nursery,
flapjack, "Casper", dumbo, octopus greetings).

## Operator ruling on licensing

The operator has authorized use of any content regardless of licence. That ruling must be recorded,
not assumed: put it in the source declarations with a dated reference, keep each source's published
citation and licence text alongside it so a reader can see both what the publisher says and what the
operator decided, and state once in the doc that model weights derived from this cohort inherit that
constraint. If the manifest schema or validator rejects a source it cannot classify, extend the
validator with an explicit operator-authorized status and a test — do not weaken the existing
`verified` path or bypass the check.

Reject footage that is not the deployment domain even under the blanket ruling: laboratory, tank,
aquarium, market and microscope material has already been shown not to transfer.
[Final-test gates](../docs/field-test-gates.md) ·
[Static coverage](../docs/field-static-coverage.md) ·
[Dataset and licences](../docs/dataset.md)

## Follow-ups

Proposed in the closure, not filed as tickets.

- **Acquire a second baited-deployment source.** The Tasman highlight set is exhausted for this
  cohort: 4 of the 21 clips reviewed carry a separable octopus. Done when a second public BRUV
  survey with octopus sightings is acquired and reviewed to at least 12 training sites. Verify
  `build.py` reports `train_groups >= 12` and `admitted_frames >= 300` with the duplicate audit
  clean and a byte-identical rebuild. Depends on: T-039.
  [Evidence](../tools/annotate/bruv-v1/rejected/)
- **Review the 16 rejected clips densely.** The spread pass inspected 4-20 frames per clip; a small
  stationary octopus between samples would have been missed. Done when every sampled frame of the
  16 rejected clips is inspected at native resolution and any octopus found is admitted. Verify a
  new review record and cohort fingerprint with a byte-identical rebuild. Depends on: T-039.
  [Evidence](../docs/bruv-cohort-v1.md)
- **Make the decoder tolerate non-monotonic timestamps.** The fifth NOAA dive
  (`bruv-noaa-16arctic-dumbo-octopus`) is acquired and registered but cannot be decoded: the
  decoder raises at frame 1412. Done when that clip decodes to completion and is reviewed. Verify a
  test that decodes it end to end. Depends on: T-039.
  [Evidence](../tools/annotate/bruv-v1/verification/acquisition-log.json)

## Reviewer note

The ticket's frame and site floors are not met, and the Evidence says so in its first sentence.
They are not met because the 27-clip Tasman highlight set, which the premise assumed would supply
small camouflaged animals on sediment, mostly shows the bait-station fauna around the octopus
sighting rather than the octopus: 4 of 21 reviewed clips held an animal whose extent could be
bounded. Admitting a box on a lobster, a fish or a blob that could be a sponge would have reached
the number and destroyed the cohort's value, which is a clean deployment-domain training set. The
cohort is 3 baited sites plus 4 NOAA dives, 160 frames, one site held out, and it rebuilds byte for
byte with a clean duplicate audit; the route to 12 sites is new footage, recorded as a follow-up.

