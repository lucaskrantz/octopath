# BRUV cohort v1 and the deployment-domain gap

Cohort `cohort-bruv-v1` is the first training domain in this repository built from footage of the
condition the detector actually fails on: a camera set on the seabed with bait, watching a small
camouflaged octopus work over sediment. T-033 measured the gap directly — the only admissible
deep-sea frames in the corpus cut development AP50 from 71.08% to 34.91% — and the corpus's field
pool held five recording groups and 5.6 minutes, none of them baited deployments.

[frozen cohort manifest](../tools/annotate/bruv-v1/verification/cohort.json) ·
[review record](../tools/annotate/evidence/bruv-v1-report.json) ·
[acquisition log](../tools/annotate/bruv-v1/verification/acquisition-log.json) ·
[site table](../tools/annotate/bruv-v1/verification/site-table.json) ·
[source registration](../configs/bruv-sources.yaml)

## What was acquired

32 clips, 1.07 GB, from two publishers, downloaded once and verified by SHA-256 into
`data/staging/` (`access: local`, because neither distribution point publishes checksums).

| Source | Clips | Content |
| --- | ---: | --- |
| `bruv-tasfracture` | 27 | 202103 Tasman Fracture Marine Park survey highlight clips, named by species (gigas, laticeps, maoricus, papillosa, lineata, lilliei, edwardsii, whitleyi, maculicauda, barbata) |
| `bruv-noaa-ocean-exploration` | 5 | NOAA Ocean Exploration ROV dives: octopus nursery, flapjack, "Casper", dumbo and octopus greetings |

Both sources are registered with their published citation and licence text exactly as the
publisher states them, and each carries the operator's dated blanket authorization
(`status: operator-authorized` for the Tasman set, `verified` for the public-domain NOAA set).
The IMAS distribution point publishes no licence statement at all; that absence is recorded rather
than resolved. **Model weights derived from footage in this cohort inherit the operator's
authorization, not the publishers' licences.**

## Composition

160 admitted positive frames with 169 boxes, 340 abstentions and 35 negatives, over 535 judged
frames from 8 clips and 8 independent deployments.

| Recording group | Split | Site | Date | Depth | Positive frames |
| --- | --- | --- | --- | ---: | ---: |
| `bruv-tasfracture-site-166` | train | 166 | 20/03/2021 | 111.7 m | 5 |
| `bruv-tasfracture-site-171` | train | 171 | 21/03/2021 | 115.3 m | 8 |
| `bruv-tasfracture-site-67` | train | 67 | 18/03/2021 | 93.7 m | 4 |
| `noaa-ex1603-casper-octopus` | train | NOAA EX1603 dive 01 | 27/02/2016 | ROV | 27 |
| `noaa-ex2103-octopus-greetings` | train | NOAA EX2103 dive 09 | 24/06/2021 | ROV | 42 |
| `noaa-ex2301-flapjack-octopus` | train | NOAA EX2301 dive 09 | 2023 | ROV | 19 |
| `noaa-ex2306-octopus-nursery` | train | NOAA EX2306 dive 12 | 2023 | ROV | 9 |
| `bruv-tasfracture-site-89` | **test** | 89 | 19/03/2021 | 133.9 m | 46 |

Seven groups and 114 frames train; one whole site and its 46 frames are reserved for measurement.
Every site's date, time on station, depth, latitude and longitude are transcribed from the
publisher's CSV in the [site table](../tools/annotate/bruv-v1/verification/site-table.json), so
independence is auditable rather than asserted: each Tasman site is one deployment with its own
position, and the stereo camera unit identifiers are reused across deployments and are not a
grouping key.

## Held-out split

Sites 90, 89, 62 and 205 were chosen content-blind before any frame was reviewed: the rule hashes
`bruv-holdout-v1:<recording_group_id>` over the acquisition catalogue and takes the four BRUV sites
that sort first, reading group identifiers only — never a frame, a label, a detector score or a
duration. The ranking, the rule's SHA-256, the chosen-before note and the selection fingerprint are
committed in [holdout.json](../tools/annotate/bruv-v1/verification/holdout.json). Only site 89 of
the four has reviewed footage (46 frames, admitted at every sampled frame, assigned the test
split); sites 90, 62 and 205 have no admitted clip and are recorded as held out without material.
The NOAA dives are ROV transects rather than baited deployments, so they stay in training and the
reserved measurement stays on the deployment domain.

## Review method and its limits

Every staged clip was decoded once at 1.5 Hz with the exporter's own greedy stride, so the review
grid and the prepared export agree frame for frame. Each clip was triaged on half-scale contact
sheets across its whole span, with a 100-pixel native grid, and each candidate animal was then
measured at 1:1 over a 25-pixel grid — or read off a native-resolution crop montage when the animal
was too large for one crop. A frame is admitted only when exactly one octopus is confidently
identified and its visible extent, including arms, is bounded; a frame whose identity, count or
extent is uncertain abstains with its reason; a frame with no octopus tissue is a negative. Boxes
are zero-based xyxy pixel edges at native resolution and carry `truncated=true` at the frame edge.
No detector, model score or existing label was consulted while placing a box.

One visual reviewer with no independent second pass and no agreement measurement is the limit of
this record. Boxes are visual estimates, within roughly ten to twenty-five native pixels, and the
camouflaged animals are exactly the hard case. The abstention tally by reason is in the review
record; the largest entries are frames outside a clip's reviewed window (whose visible extent was
not bounded or whose animal was too close to the lens to separate), the ROV close-up that fills the
frame, and burned-in captions or watermarks crossing the animal.

## Coverage and the shortfall

**The cohort reaches 160 positive frames from 8 independent deployments (7 for training), not the
ticket's 300 frames from 12 sites.** The shortfall is footage, not effort. Of the 27 Tasman clips,
16 were decoded and reviewed in this pass (sites 143, 161, 170, 182, 206, 207, 208, 210, 211, 212,
214, 215, 217, 218) and every one was rejected: at native resolution the activity at the bait is
spiny lobster (*Jasus*), benthic fish, sharks and rays, or empty sediment and reef, with no
octopus whose extent could be bounded. The earlier pass rejected site 83 (dusk, no confident
animal) and admitted four clips. That is 4 of the 21 clips reviewed to date carrying a separable
octopus at the 1.5 Hz sampling grid; the 6 clips left unreviewed belong to the four held-out sites
(62, 89, 90, 205, of which 89 is reviewed) and a second site-67 clip. The rejections are committed
one file per clip in
`tools/annotate/bruv-v1/rejected/`, each naming the sampled frames actually inspected and the
reason, so a later pass can re-open any of them without re-decoding.

Two further limits are worth stating. The fifth NOAA dive
(`bruv-noaa-16arctic-dumbo-octopus`) cannot be decoded: its presentation timestamps are
non-monotonic and the decoder refuses frame 1412, so the dumbo material is acquired and
registered but not reviewed. And the review sampled roughly 4 to 20 spread frames per clip rather
than every sampled frame, so a small stationary octopus between two samples could have been
missed — which would have raised the count, never lowered the confidence of an admitted frame.

A deep cohort with few sites is worth less than a shallower one with many, which is why the
training domain now spans three baited deployments in the Tasman Fracture marine park plus four
NOAA dives rather than one site reviewed exhaustively. What it still cannot do is train the
static-camera detector: 17 of the 114 training frames come from three baited deployments, and
T-035's measured AP50 of 34.91% on deep-sea frames will not move far on 17 frames.

## Reproducibility and disjointness

`build.py` rebuilds the cohort from the review record alone: it re-verifies each staged asset's
SHA-256 against the registration, refuses any reserved field-v1 or field-v2 group, and re-exports
the frames at 1.5 Hz. `rebuild.py` then builds twice into fresh directories: both builds produce
441 files with the same tree, byte for byte, and the same cohort fingerprint — `4bcf26e7…` for the
cohort and `ad4d8262…` for the prepared dataset, with the split freeze at `2cc7f4fc…`.

The duplicate audit compares every admitted frame against every decoded frame of both frozen field
benchmarks — 17,547 frames — first by exact decoded-pixel SHA-256 and then by the project's 64-bit
DCT perceptual hash. It finds 0 exact matches and no frame within the 5-bit near-duplicate
distance; the closest pair is 12 bits apart, and no field-v1 or field-v2 group entered the cohort.
The group-isolation record shows zero overlap with the reserved benchmark groups, with the pilot
group and with the held-out selection unchanged.

## Proposed follow-ups

These are gaps this cohort's evidence raises; none of them belong in this ticket.

1. **Another baited-deployment source.** *Done when* a second public BRUV survey with octopus
   sightings is acquired and reviewed to at least 12 train sites, *Verify* `build.py` reports
   `train_groups >= 12` and `admitted_frames >= 300` with the duplicate audit clean, *Depends on*
   T-039. Evidence: only 4 of 27 Tasman highlight clips carried a separable octopus here.
2. **Dense review of the rejected clips.** *Done when* the 16 rejected clips are re-reviewed at
   every sampled frame at native resolution (not a spread) and any octopus found is admitted,
   *Verify* a new review record and cohort fingerprint with a byte-identical rebuild, *Depends on*
   T-039, no other ticket. Evidence: the sample-grid limit stated above.
3. **Decode tolerance for non-monotonic timestamps.** *Done when* the decoder can present the dumbo
   dive's frames in order and the clip is reviewed, *Verify* a test that decodes
   `bruv-noaa-16arctic-dumbo-octopus` to completion, *Depends on* T-039. Evidence: `decode.py`
   raises at frame 1412 of that acquired clip.
