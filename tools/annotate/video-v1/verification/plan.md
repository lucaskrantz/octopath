# T-044 development comparison, registered 2026-12-14

Reuse T-042's Linux control and its existing development scores, known before this experiment.
Check the training inventory, final checkpoint and tensor hashes against the committed T-042 report.
Require the T-042 gate before training (AP50 0.6908–0.7188, AP50–95 0.5059–0.5181,
precision 0.9322–0.9828 and 110–119 matches of 208 at confidence 0.50).
Stop on any mismatch.

Match T-042's supplement size to keep the schedule fixed across supplemental experiments.
Select 83 of 300 frames by largest remainder proportional to scene counts, resolving ties by
source ID then zero-padded scene number. Use T-042's evenly spaced stride over sample indices
within each scene, including endpoints, or the first sample for a singleton.
Add these to all 37 control images. Use the same 23 validation images and frozen RF-DETR
Nano recipe, process seed 42, batch four, final last.pt only, 30 × 9 updates for control and
9 × 30 for treatment. Ignore best-epoch scores.

Primary outcome is treatment minus control AP50 over all reviewed field-v1 development rows.
Report precision, recall and empty-frame false detections at confidence 0.30 and IoU 0.50,
with 0.50 and 0.10 confidence diagnostics, pooled and per recording. No test inference,
test image selection or threshold tuning. Check the existing T-041 duplicate audit against
the rebuilt images without reopening reserved footage.
