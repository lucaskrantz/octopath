# Native keyframe review

## Social Life pilot

Two Codex agents independently reviewed four deliberately selected intervals
from the [discovery pilot](discovery.md#social-life-pilot). They saw only the
images and request, inspected rendered proposals, and returned eight responses.
The [ledger](../tools/annotate/video-v1/verification/annotation-pilot.json)
includes their reasons, native boxes, source times, hashes and agreement scores.

| Source frame | Clip frames | Result | Evidence |
| --- | ---: | --- | --- |
| 311 | 72 | Abstain | Both saw suckers but could not trace the arm into shadow. |
| 361 | 28 | Abstain | Black transition with a logo. No habitat was visible. |
| 431 | 24 | Positive draft | Boxes differed by one pixel on the left edge, IoU 0.99887. |
| 467 | 48 | Exclude | Both boxes covered the entire frame, including the logo. |

All 172 decoded frames matched their source pixels and relative presentation
times. Only frame 431 (clip frame 12) has a canonical draft. No negatives or
training samples were admitted. Agreement between two instances of one model
does not measure accuracy or representative yield. The first pair of intervals
touch at 14.473 s and end in a fade. Keep the view after the fade separate.
The last pair touch at a cut at 18.477 s. Neither pair supplies tracking
endpoints. [T-057](../tickets/T-057-propagation-references.md) covers the missing
reference windows. Three candidates, three native reviews and 499 original
discovery sheets remain queued on dev.

## Run one job

Use the harvest database and job IDs from `octopus harvest status --db "$db"`.
Select a candidate or native_review and supply native overlay rectangles for
the source. Repeat --overlay for multiple regions. This example uses the
1920 × 1080 Social Life logo bounds. Check geometry for each new source.

```bash
octopus harvest extract --db "$db" --job "$job" --stage candidate \
  --domain wild_underwater --overlay 1720 900 1840 1040
```

The extraction directory contains a lossless FFV1 clip, map.json and packet/.
Frame zero begins at the first sampled image, including a frame already on
screen at the start of a dense recheck. The map retains the requested interval,
scene boundaries, source and clip PTS with rational time bases, source SHA-256,
and decoded BGR hashes. The middle sampled tile is the keyframe. Adjacent spans
retain separate source intervals and local IDs. Resolve continuity before
tracking and deduplicate by source and frame before counting coverage.

Give each reviewer a separate copy of packet/ only. The request supplies the
schema and native dimensions. The grid and chronological strip are visual aids.
Render proposals against key.png, optionally adding --crop X1 Y1 X2 Y2.

```bash
octopus harvest preview --packet "$packet" --response a.json --output preview.png
octopus harvest annotate --db "$db" --job "$review_a" --slot a --owner codex-a --response a.json
octopus harvest annotate --db "$db" --job "$review_b" --slot b --owner codex-b --response b.json
octopus harvest reconcile --db "$db" --job "$job" --output artifacts/keyframe-drafts
```

Use the extraction's two reviews IDs in order. Each worker verifies the media,
map, request and image checksums before accepting JSON. The queue retains both
raw responses. Reconciliation writes decisions/ and, for agreed drafts only,
annotations/canonical/ and annotations/evidence/. Only the keyframe is reviewed.
Two explicit negatives give an empty reviewed frame. An abstention never does.

Any overlay intersection excludes the frame. Compare local IDs in left-to-right
order. Presence, count, truncation or occlusion disagreement or any IoU below
0.65 requires adjudication. IoU from 0.65 to below 0.85 requires refinement.
Otherwise retain A's box and visibility estimate and preserve B's independent
estimate. These thresholds are provisional. Refinement and adjudication are
decision records for further review. No command here approves training data.

## Command reviewers and Pi

Replace --response with --reviewer followed by an absolute command and arguments
as the final option. A trusted command receives request.json on stdin, runs in
a fresh directory with only the four packet files, and must emit one JSON
answer on stdout within 1,500 seconds. The directory separates inputs but does
not sandbox the process. Use distinct instance IDs and independent sessions.

```bash
octopus harvest annotate --db "$db" --job "$review_a" --slot a --owner "$model-a" \
  --reviewer "$PWD/.venv/bin/python" "$PWD/tools/annotate/pi_reviewer.py" "$model"
```

Choose the configured Pi provider/model ID only after testing image support on
a known fixture. The intended DeepSeek-v4.1-1214 deployment has not been tested.
The adapter starts ephemeral tool-free Pi sessions, attaches the three images
and asks for a second pass with a rendered preview for any positive proposal.
Run a separate instance for B. Keep unsupported models offline. Invalid output
fails the job and follows the queue retry policy.

Reproduce the VFR, cut, overlapping shapes, overlay, uncertainty, negative,
reviewer isolation and simulated Pi checks with
`uv run --no-sync pytest tests/unit/test_annotation.py`.
