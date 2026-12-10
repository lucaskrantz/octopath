# T-023 — Acquire a broader empty-interval negative pool

**Status:** owner
**Claimed:** 2026-12-10
**Evidence:** The [review record](../tools/annotate/evidence/empty-interval-pool-report.json) and [frozen cohort](../tools/annotate/field-v1/verification/empty-interval-pool-cohort.json) audit 27 candidate clips across 23 recording groups and admit 6 independent empty scenes in 3 disjoint training-permitted groups - `figshare-1558261` (the two spans T-020 already reviewed, re-decoded here), `figshare-825718` (Octopolis, frames 1960-2078 at 81.75-86.67 s) and `commons-auv-flinders` (three disjoint AUV transit reaches, frames 0-660, 720-1300 and 1400-2040) - with 36 reviewed frames whose hashes, timestamps and perceptual hashes are re-derived from the corpus before the cohort is written. The cohort fingerprint is `ee45fba72eb182c80c17559cc5ae670c5b4b4218a3c1d2f6956faa73fa140390`; the closest pair of scenes is 18 bits apart and no scene pair is within the 12-bit independence threshold. The duplicate audit decodes 21,098 frames of the 12 field-v1 source videos, finds no recording-group or media overlap, no exact duplicate, and a minimum field perceptual distance of 10 bits against the 5-bit rejection threshold. The ticket's target of twenty scenes is **not** reached: the licensed material examined does not supply it, and the 23 rejected clips and the three abstained intervals are recorded with their reasons rather than loosened. `make check` passed with 38 tests and one deselected.
**Follow-up:** Reported here and not filed as a ticket: the acquisition target stays open, so the next attempt should start from the negative result rather than repeat it. (1) Twenty scenes across three groups: institutional underwater footage on Wikimedia Commons burns in logos, campaign titles or ROV instrument HUDs in every frame (Ifremer, NOAA, Natural Resources Wales), contributor dive footage from the Croatian Quahadi series is shot close to the rock in poor visibility, and a figshare sweep of 578 habitat and behaviour articles returned only 14 with video, almost all laboratory or single-animal. Done when: a training-permitted source with at least twenty octopus-absent scenes is registered and reviewed under the T-020 abstention rules and the cohort fingerprint is rebuilt. Verify: `freeze_empty_pool.py` reports `target_reached: true` with the duplicate audit unchanged. (2) Repeat the matched-update ablation on the six scenes frozen here, because they are the first admissible material outside one recording group. Done when: both arms run at 270 matched optimizer updates and the false-positive counts on the development negatives and held-out empty frames are reported. Verify: the T-020 ablation commands with `--corpus` pointed at a corpus carrying this cohort.
**Milestone:** M1
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/field-empty-intervals.md
**Done when:** At least twenty independent empty underwater scenes across at least three recording groups with verified training rights and no broadcast overlay are acquired, registered and reviewed under the T-020 abstention rules, and the cohort is frozen with its fingerprint and duplicate audit.
**Verify:** Record the acquisition manifest entries with source, licence and version; prove recording-group isolation from every field-v1 train, development and test group and from `commons-kora27-red-sea`; record the overlay audit, per-frame hashes and timestamps, the admitted and abstained counts with reasons, and a perceptual-hash duplicate check against every decoded field-v1 frame.
**Depends on:** T-020

**Question:** Which additional sources may Octopath license for empty underwater interval negatives, and where from? This ticket reached 6 independent scenes across 3 disjoint training-permitted groups against a 20-scene target, after auditing 27 candidate clips in 23 recording groups and sweeping 578 figshare habitat articles (14 with video). The reachable licensed pools that were audited supply no further admissible material: institutional underwater uploads burn in logos, campaign titles or timestamps, and the remaining clips show the animal in every frame.
**Owner action:** Name the sources or licences that may be used for training-permitted underwater footage - a specific repository, an institutional contact, or an acquisition budget - or approve lowering the target to the evidenced ceiling of 3 groups and 6 scenes. Reply with the source list and this ticket resumes acquisition; nothing else blocks it.
**Reviewed:** 2026-12-10 — new ticket from T-020. The candidate audit proved the present corpus supplies admissible empty spans from a single recording group, so a broader negative pool requires acquisition.

## Context

T-020's audit enumerated 64 training-permitted, group-disjoint video assets across 43 recording
groups. Exactly one group supplied admissible empty spans, yielding 38 training negatives from
two scenes, so no claim about negative-training generality can be supported and no further
material exists in the present corpus. Broader negatives also matter beyond that ablation: the
0.10 operating point still produced 46 false positives on empty development frames with the
current supplement, and deployment footage will contain long empty intervals.
[Empty-interval negatives](../docs/field-empty-intervals.md) ·
[Acquisition sources](../configs/sources.yaml)
