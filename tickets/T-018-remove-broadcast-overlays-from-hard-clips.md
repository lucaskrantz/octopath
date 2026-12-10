# T-018 — Remove broadcast overlays from the hard-clip cohort and repeat the ablation

**Status:** doing — claimed in a ticket worktree.
**Claimed:** 2026-12-10
**Milestone:** M2
**Priority:** high
**Safe to build:** yes
**Derived from:** docs/field-hard-clips.md
**Done when:** The three T-017 hard clips are rebuilt with the publisher's broadcast logo and caption regions removed, and a matched-optimizer-update RF-DETR Nano ablation reports whether the confidence-0.50 recall loss and the 0.10 camouflage gain survive that change on the four independent field-v1 development recordings.
**Verify:** Record the mask or crop rule and its per-frame geometry, the rebuilt frame and label hashes, the cohort fingerprint, both arms' checkpoint hashes and matched optimizer-update counts, dense development scores at confidence 0.50 and 0.10 with IoU 0.50, per-clip deltas, and ByteTrack replay counts of matched instances and matched forecast-ready histories. Confirm that field-v1 test groups stay reserved and that the duplicate and rights checks still pass.
**Depends on:** T-017
**Reviewed:** 2026-12-10 — new ticket from T-017. Both cohort clips that carry the broadcast logo and captions must be rebuilt before hard deep-sea footage is judged unusable.

## Context

Two of the three clips in the T-017 cohort carry a baked-in "Ocean Exploration" broadcast logo in every frame, and `graneledone-boreopacifica-flees` also carries intermittent title captions. The field-v1 development recordings carry neither, so the supplement taught a feature that cannot transfer, and any real gain is understated while the model also shifts its confidence distribution. T-017 measured 4.81% recall at confidence 0.50 against 52.88% for the control and no matched forecast-ready histories. [Hard-clip ablation](../docs/field-hard-clips.md) · [Paired metrics](../tools/annotate/field-v1/verification/hard-clips-ablation-report.json)

Remove the overlay before deciding that hard deep-sea footage is unusable: paint the logo and caption bands with the surrounding background, or crop every frame to a rectangle inside the overlays and record the reduced field of view. Keep the review's frame judgments and re-check each box against the new geometry. Reuse `tools/annotate/field-v1/ablate_hard_clips.py` unchanged so the comparison stays comparable with T-017.
