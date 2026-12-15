# Social Life propagation reference

The [endpoint file](../tools/annotate/video-v1/verification/references/inputs.json)
covers one animal receding over sand in source frames 419–442. Feed only the
clip and endpoint file to propagation. Save predictions before opening the
[scoring references](../tools/annotate/video-v1/verification/references/reference.json)
or the [review audit](../tools/annotate/video-v1/verification/references/audit.json).
Score clip frames 6, 12 and 17 (source 425, 431 and 436). Keep track 1 throughout.
Report misses on these frames. The remaining 19 unlabeled frames have no box targets.

Two independent Codex sessions inspected native images and rendered proposals.
The original frame 431 responses were reused verbatim. A separate Codex inspector
checked the paired boxes and continuity on a sheet of all 24 frames. All five
box pairs agreed at IoU 0.9978 or higher. The lower edge truncates the arms
at frames 419 and 425. By frame 431 the animal is entirely visible. The inspector
retained reviewer A's proposals throughout. These are agent-reviewed references.
No human labels, model propagation or training admission were involved.

This one-second example tests changing scale and truncation. It cannot measure
multi-animal identity switches or establish model quality across scenes.
Keep the entire published shot out of the blind T-058 comparison.

## Exclusions

The [selection](../tools/annotate/video-v1/verification/references/selection.json)
records source-specific exclusions for uncertain extent at 311, the conservative
fade interval 347–382, the first frame across the edit at 443, and the graphic
at 467. These are boundary probes outside the accepted shot. An exclusion
anywhere between endpoints vetoes a window even between sampled labels.
A map can miss a fade. Inspect all frames for continuity and mark ambiguous
shots uncertain before freezing. Automatic fade handling belongs to T-056.

## Replay

Set SOURCE to the original Social Life video and EXTRACTION to the directory
containing the T-049 map and clip for frame 431. Use fresh output paths.

```bash
root=tools/annotate/video-v1/verification/references
uv run --no-sync python tools/annotate/references.py --source "$SOURCE" \
  --extraction "$EXTRACTION" --selection "$root/selection.json" --output artifacts/packets
for run in one two; do
  uv run --no-sync python tools/annotate/references.py --source "$SOURCE" \
    --extraction "$EXTRACTION" --selection "$root/selection.json" \
    --audit "$root/audit.json" --output "artifacts/$run"
  for file in inputs.json reference.json; do
    cmp "$root/$file" "artifacts/$run/$file"
  done
done
```

For another shot, pin the source and map file hashes in a new selection.
List increasing source frame numbers with at least one interior. Supply all
known exclusion ranges for that source. Review each numbered packet separately
using the [native review procedure](keyframe-annotation.md). Copy the printed
selection fingerprint into the audit, with each request file hash, two original
answers, the inspector's choice and visual observations. The command replays
source and clip pixels, frame indices and times before accepting the audit.
It uses no queue writes.

Both dev builds produced byte-identical files. SHA-256 values follow.

| File | SHA-256 |
| --- | --- |
| inputs.json | `3d55ff278387dffd0c4b97cad52eb884bdf58cbdb67f6883ae2a60049ce9c00e` |
| reference.json | `1ad5525b281e22ba815a6dffdf0897d0343325553ee7b229844ff3c624b65674` |
