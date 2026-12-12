# T-039 — Acquire the Tasman Fracture BRUV set and rebuild the training domain

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-12
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-test-gates.md
**Done when:** The Tasman Fracture BRUV octopus clips and the NOAA Ocean Exploration octopus videos are acquired, registered with their published attribution and the operator's blanket authorization ruling recorded per source, reviewed into a versioned cohort of at least 300 positive frames from at least 12 independent deployment sites, and a held-out split keeps at least 4 whole sites out of training, with the cohort rebuilding byte for byte.
**Verify:** Record each source's published citation, licence text as published and the operator authorization reference; the per-site mapping (deployment site, date, depth, coordinates) so independence is auditable; every frame and label hash; the review record with abstentions and reasons; the cohort fingerprint and a byte-identical rebuild; a perceptual-hash duplicate audit against every decoded field-v1 and field-v2 frame; and proof that no field-v1 or field-v2 group entered the cohort.
**Depends on:** T-035
**Reviewed:** 2026-12-11 — new ticket. T-033 and T-035 both proved this corpus holds no deployment-domain footage: the admissible field pool is five recording groups and 5.6 minutes. Two on-domain BRUV sources are now identified.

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
