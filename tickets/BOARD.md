# Work board

**Status:** current — the queue of finishable work; regenerate with
`tickets write`.

> Generated from the ticket files in this directory. Do not hand-edit.
> Remote claims may be newer than this snapshot.
> Ready to build is ordered by priority, then by ticket ID.

> See the [roadmap](<../docs/status.md>) for project milestones.

20 tickets: 4 open, 0 doing, 0 owner, 0 blocked, 15 done, 0 obsolete, 1 superseded.

## Owner inbox — only a human can settle these

Each states the question and the decision it unblocks. Nothing below can be closed by
an agent.

_Empty._

## Ready to build — open, safe, unblocked, premise current

| Ticket | Priority | Milestone | Done when |
| --- | --- | --- | --- |
| [`T-018`](T-018-remove-broadcast-overlays-from-hard-clips.md) Remove broadcast overlays from the hard-clip cohort and repeat the ablation | high | M2 | The three T-017 hard clips are rebuilt with the publisher's broadcast logo and caption regions removed, and a matched-optimizer-update RF-DETR Nano ablation reports whether the confidence-0.50 recall loss and the 0.10 camouflage gain survive that change on the four independent field-v1 development recordings. |
| [`T-019`](T-019-bound-seed-variance-in-hard-clip-ablation.md) Bound seed variance in the hard-clip ablation | high | M2 | Each T-017 arm is fitted under at least three process seeds, and the report states whether the confidence-0.50 recall collapse, the early development checkpoints and the confidence-0.10 camouflage gain survive the seed change, together with the spread of each operating point. |
| [`T-011`](T-011-measure-sam-assisted-annotation.md) Measure whether SAM 2.1 reduces video review effort | normal | M1 | A reproducible offline pilot compares timed direct review, SAM 2.1 with reviewed anchors, and SAM 2.1 with specialist detector re-prompting. It scores the original frozen 84-frame pilot and checks the result on independently reviewed continuous development excerpts. The report records whether either assisted route meets the existing interior and boundary IoU rule and whether it reduces review time at comparable quality. |
| [`T-020`](T-020-harvest-empty-interval-negatives.md) Harvest explicit empty-interval negatives and measure false-positive control | normal | M2 | A reviewed cohort of empty underwater intervals from training-permitted recording groups is frozen, and a matched-optimizer-update ablation reports false positives on the 44 field-v1 development negatives and on those recordings' own empty frames, with and without the negative frames in training. |

## In progress

_None._

## Blocked on something external

_None._

## Open but waiting on another ticket

_None._

## Done

| Ticket | Completed | Evidence |
| --- | --- | --- |
| [`T-002`](T-002-measure-hybrid-annotation-route.md) Measure a hybrid annotation route against the frozen pilot set | 2026-12-08 | `run-hybrid` and `score` completed on all 84 frozen frames, with 28 window starts reviewed. The [pilot report](../tools/annotate/evidence/pilot-report.json) records 92.9% box coverage, 196.1 s wall time, and IoU ≥ 0.50 on 26/26 interior and 8/20 pre-reset boundary references. The [route decision](../docs/annotation-automation.md) records the failed boundary requirement. `make check` passed (15 tests, 1 opt-in test deselected). No dataset labels were written. |
| [`T-003`](T-003-agent-review-evidence-gate.md) Fail validation when an agent-signed label has no evidence | 2026-12-08 | `make check` passed with 25 tests, including 10 evidence cases. `uv run --no-sync octopus data validate --dataset data --pre-split` exited 0 on all 1,673 assets. The worktree's `data/manifests/quality.json` reports zero errors and matches the pre-existing report byte for byte. |
| [`T-004`](T-004-draft-labels-seven-pilot-clips.md) Write draft labels for the seven pilot clips | 2026-12-08 | The [seven canonical drafts](../tools/annotate/drafts/labels) contain 78 positive frames and three explicit negatives. Three uncertain frames remain outside the ranges. The [agent evidence](../tools/annotate/drafts/evidence) matches the source videos and frozen frames. Import returned seven labels, the manifest check printed `7 {'draft'}`, and pre-split validation reported seven `unassigned:video:draft` assets and zero errors over all 1,673 assets. `make check` passed 26 tests. |
| [`T-005`](T-005-agent-signed-reviewed-labels.md) Agent-sign reviewed labels for three independent recording groups | 2026-12-08 | Visually reviewed all 1,091 decoded frames across three independent groups and agent-signed 1,069 positive frames and 22 explicit negatives. Both `data validate --dataset data --pre-split` and `data prepare --dataset data --seed 42` exited 0 in the ticket worktree. The [pre-split output](../tools/annotate/reviewed/verification/pre-split.json), [frozen split](../tools/annotate/reviewed/verification/split.json), and [final quality report](../tools/annotate/reviewed/verification/quality.json) record one group per split and zero validation errors. The frame ranges and hashes cover every decoded frame. `make check` passed 26 tests with one opt-in test deselected. |
| [`T-008`](T-008-first-detector-training-run.md) Train the first octopus detector on agent-signed labels | 2026-12-09 | The Verify command exited 0 after 40 CPU epochs and wrote `best.pt`, `last.pt` and `selection.json`. The [pilot report](../docs/detector-pilot.md) and [run evidence](../docs/detector-pilot.json) identify the sole training asset, agent signer, frozen split and checkpoint hashes. At confidence 0.50 and IoU 0.50, validation precision was 14.8% and recall was 28.6%. Both were 0.0% on the six-frame pilot test. `make check` passed 26 tests with one opt-in test deselected. |
| [`T-010`](T-010-independent-field-benchmark.md) Freeze an independently reviewed underwater field benchmark | 2026-12-08 | The [field-v1 manifest](../tools/annotate/field-v1/verification/benchmark.json) freezes 429 visually reviewed frames across four development recording groups and two final-test groups. The [review package](../tools/annotate/field-v1/README.md) records independent judgments, adjudication, 44 explicit negatives, five unresolved presence frames, challenge counts, 12 development and 139 test disagreement frames, and six development and eight test complete moving forecast windows. `octopus data validate --require-splits` reported [zero errors](../tools/annotate/field-v1/verification/quality.json) and the installer found no decoded duplicates crossing splits. The fingerprint is `0ab35ceea32bbffbdd164e5f91bfec6606aa36d04e163962aa1660da1c4e3c20`. `make check` passed 26 tests with one opt-in test deselected. |
| [`T-013`](T-013-field-tracking-camera-reference.md) Measure field tracking and camera-reference error | 2026-12-09 | The [field audit](../docs/field-tracking.md) replayed one scored detection stream across four development recording groups. Both trackers measured HOTA 10.89% and IDF1 10.23%, with 31 of 208 reference instances matched and zero matched forecast-ready histories. The [audit record](../tools/annotate/field-v1/verification/tracking-audit.json) includes DetA, AssA, occlusion recovery, held-out landmark residuals, reference resets, and mantle-versus-box displacement. The report selects ByteTrack and an audited per-clip camera policy. `make check` passed 26 tests. |
| [`T-015`](T-015-benchmark-field-forecasts.md) Benchmark causal two-second forecasts on field footage | 2026-12-09 | The [field forecast report](../docs/field-forecasts.md), [metrics](../tools/annotate/field-v1/verification/forecast-benchmark.json) and [origin ledger](../tools/annotate/field-v1/verification/forecast-origins.json) compare four models on 14 paired RF-DETR development origins. Constant velocity with 0.8 seconds of history won the configured selection rule. The paired moving GRU improvement was 1.28%. The frozen test split yielded zero deployed forecasts across 83 requests and eight reviewed two-second targets. Calibration yielded zero residuals and ten null radii. Two runs reproduced the checkpoint, training logs, selection, calibration and evaluation byte for byte. Verified disjoint forecaster groups, 86 causal histories and frozen manifests with zero dataset validation errors. `make check` passed 28 tests with one opt-in case deselected. |
| [`T-017`](T-017-test-hard-video-detector-coverage.md) Test whether hard video examples improve detector coverage | 2026-12-10 | The [hard-clip report](../docs/field-hard-clips.md), [versioned cohort](../tools/annotate/field-v1/verification/hard-clips-ablation-cohort.json), [paired metrics](../tools/annotate/field-v1/verification/hard-clips-ablation-report.json) and [ByteTrack replays](../tools/annotate/field-v1/verification/hard-clips-replay-video-only.json) record 37 video samples in both matched arms plus 38 train-only hard-clip frames in the supplemented arm, at 270 matched optimizer updates each. The control reproduced T-014's checkpoint scores and per-clip metrics exactly. At confidence 0.50 the supplement fell from 110 to 10 matched boxes, precision dropped from 93.22% to 90.91%, empty-frame false positives fell from one to zero, and no small or camouflaged box matched. At 0.10 it gained three camouflaged matches and 21 empty-frame false positives. ByteTrack matched instances fell from 128 to 22 and matched forecast-ready histories from 71 to zero. An equal-epoch rerun selected the same epoch-6 checkpoint and reproduced every score. Kept the video-only recipe and queued T-018, T-019 and T-020. Cohort rebuilds matched byte for byte, review, rights and duplicate checks passed, and `make check` passed 28 tests. |
| [`T-006`](T-006-assign-camera-modes.md) Assign a camera mode to every acquired video | 2026-12-08 | The [per-clip review](../docs/camera-modes.md) records 30 static and 43 moving videos. Acquisition backfilled the existing media manifest without downloading any files. The ticket's manifest check printed `73 []`. Pre-split validation exited 0 with zero errors over all 1,673 assets in `data/manifests/quality.json`. `make check` passed 26 tests. |
| [`T-007`](T-007-inaturalist-stills-route.md) Decide how the 1,600 iNaturalist stills enter training | 2026-12-08 | The [stills review report](../tools/annotate/evidence/inat-stills-report.json) records 48 photos from 48 recording groups, 39 boxed photos (81.3% coverage), 50.6% median box area, seven abstentions (14.6%), and 34 underwater training candidates. Asset hashes, selection order, box bounds and metrics were verified against the acquired dataset. The [dataset decision](../docs/dataset.md#inaturalist-stills-in-detector-training) reserves eligible stills for supplemental boxed positives in a later training dataset. `uv run --no-sync octopus data validate --dataset data --pre-split` exited 0 with zero errors over all 1,673 assets. `make check` passed 26 tests with one opt-in test deselected. |
| [`T-009`](T-009-queue-research-followups.md) Queue the underwater vision research follow-ups | 2026-12-08 | The six linked ticket records specify acceptance criteria, verification, sources, and dependencies. Topic validation passed for all 15 records, and the board preview showed T-010 ready alongside T-008 and the other five additions waiting on their stated dependencies. |
| [`T-012`](T-012-compare-field-detectors.md) Compare YOLOX-Nano and RF-DETR Nano on field footage | 2026-12-09 | The [field comparison](../docs/field-detectors.md) and [run evidence](../tools/annotate/field-v1/verification/detector-comparison.json) record the frozen training and development cohorts, schedules, model licenses, checkpoint hashes, detection scores, and matched CPU benchmark. RF-DETR Nano reached 71.16% AP50 and 52.32% AP50–95 versus 20.66% and 6.15% for field-trained YOLOX-Nano. At confidence 0.50 it matched 113 of 208 boxes with one false positive on the explicit negatives. Its decode-plus-inference p50 was 81.8 ms versus 48.8 ms. The report selects RF-DETR for offline evaluation. `make check` passed 26 tests. |
| [`T-014`](T-014-measure-underwater-stills-ablation.md) Measure whether reviewed underwater stills improve video detection | 2026-12-09 | The [ablation report](../docs/field-stills.md), [versioned cohort](../tools/annotate/field-v1/verification/stills-ablation-cohort.json) and [paired metrics](../tools/annotate/field-v1/verification/stills-ablation-report.json) record 37 video samples in both arms plus 34 train-only stills in the supplemented arm. Both seeded fits completed 30 epochs. T-012 checkpoint replay reproduced its development predictions and scores exactly. At confidence 0.50 the stills raised recall from 52.88% to 59.13%, lowered precision from 93.22% to 83.11%, and increased empty-frame false positives from one to nine. Both runs missed all small and camouflaged boxes at that threshold. Kept the video-only recipe for the next default training run. Cohort rebuilds matched byte for byte, the duplicate and rights checks passed, and `make check` passed 28 tests. |
| [`T-016`](T-016-review-implementation-followups.md) Review implementation results for follow-up work | 2026-12-09 | [AGENTS.md](../AGENTS.md) now requires comparing verified results with the roadmap and open tickets, drafting evidence-backed follow-ups, and recording the closure decision. `git diff --check` and `tickets check --topic` passed. This documentation change adds no separate implementation work. |

## Closed without building

Kept deliberately: a ticket that became redundant is a finding about the plan, not
noise to delete.

| Ticket | Status | Why |
| --- | --- | --- |
| [`T-001`](T-001-review-pilot-annotations.md) Review and import annotations for the three pilot clips | superseded | replaced by T-005 |
