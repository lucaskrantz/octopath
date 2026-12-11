# Real-inference demo on licensed footage

T-029 ran the shipped pipeline end to end on one licence-permitted wild underwater clip with the
detector the field reports measure, and recorded what it produced. The run wrote `frames.jsonl`,
`trajectories.parquet`, `summary.json` and an FFprobe-valid H.264 `annotated.mp4`, an independent
replay reproduced the encode byte for byte, and the detector's behaviour on the clip is known:
it fires above the display threshold on 36.0% of frames, keeps six tracks through confirmed
status, and misses the animal in 18 of the 26 sampled frames where a reviewer can see it, because
the animal is camouflaged for most of the take. The gap this run exposed — the `octopus process`
CLI entry point loaded YOLOX-Nano checkpoints only — is closed: T-030 made the CLI load the
checkpoint's family, and its closing run is recorded below.

[Machine-readable record](../tools/annotate/field-v1/verification/real-inference-demo.json) ·
[Presence review](../tools/annotate/evidence/real-inference-demo-presence.json) ·
[Field benchmark](../tools/annotate/field-v1/README.md) · [Runbook](runbook.md) ·
[Input-size reconciliation](../tools/annotate/field-v1/verification/cli-input-size-reconciliation.json)

## Which input resolution each number was measured at

Every behaviour table in this document, and every field-v1 table that scores RF-DETR Nano, was
measured at **384-pixel inputs**, the model's native resolution, which the field-v1 adapter passes
explicitly
(`RF_INPUT_SIZE` in `tools/annotate/field-v1/compare_detectors.py`) and which `DetectorConfig` now
resolves for `detector.model: rfdetr-nano`. `detector.model: yolox-nano` keeps 416. T-030's CLI
run was measured at **416 pixels** because the shipped config pinned `detector.input_size: 416`
and the CLI honours the configured size; T-032 removed that pin so each family resolves its
published operating point.

A run cannot hide which size it used: `run.json` records the resolved size in
`detector.input_size` and the size the checkpoint was trained at in `detector.checkpoint_input_size`,
and `build_detector` warns when the two differ instead of scoring at the wrong resolution
silently. Two CLI runs of the clip below pin the change down. The 416-pixel run, the operating
point T-030 recorded, emitted 1,201 detections, 15 tracks and 821 track-frames. The 384-pixel run
emitted 1,243 detections, 17 tracks and 897 track-frames, reproduced every detection count the
field-v1 records report for this clip, and wrote the same `trajectories.parquet` and
`annotated.mp4` bytes as the adapter run. The T-029 record keeps the `configs/pipeline.yaml`
SHA-256 of the config as it stood at run time, before T-032 removed the pin.

## The clip and why it was chosen

`commons-misc-octopus-clips` / `octopus` (group `commons-octopus`, corpus path
`data/raw/commons-misc-octopus-clips/octopus.ogv`) is a hand-held wild reef take of one common octopus: camouflaged on rock for the first half, then
dark on open sand, then swimming. It was chosen on licence and provenance grounds before any
detector output was seen, and it is deliberately older, low-resolution footage rather than the
best-looking clip in the corpus.

| Property | Value |
| --- | --- |
| Source | `commons-misc-octopus-clips`, status `verified`, version `retrieved 2026-12-05` |
| Source licence | Mixed Creative Commons and public domain, stated per clip |
| Per-clip licence and credit | `prilfish (Silke Baron) (CC BY 2.0)` |
| Permitted uses | `annotation`, `training`, `evaluation`, `demo` |
| Source reference | <https://commons.wikimedia.org/wiki/Category:Videos_of_octopuses> |
| Recording group | `commons-octopus` |
| Media | Theora 960 × 720 yuv420p with Vorbis audio, 23.976 fps, 1,278 frames, 53.303 s, 24,069,030 bytes |
| SHA-256 | `92ff3b916666b911f521fbb54f78fa58780fbdbb33dcc9f941214048c2b63f44` |

The input hash matches the acquired manifest entry, and the run re-checks it against
`configs/sources.yaml` before it starts. No field-v1 footage was touched: the clip's recording
group is disjoint from all seven field-v1 groups — training `furvus-tci-ethogram-pilot`,
development `commons-octopus-vulgaris-5919`, `commons-an-octopus-is-visiting-00384-49520`,
`commons-kora27-red-sea`, `commons-mimic-octopus-video`, and the reserved test groups
`commons-noaa-wk215-deep-sea-octopuses` and `figshare-34021392` — and its media SHA-256 appears in
no partition of split fingerprint `7bffe11f07ba1671…` under benchmark fingerprint
`0ab35ceea32bbffb…`. The clip was never annotated, is in no split, and was not used for the
T-008 pilot validation or test. The T-005 review cohort and the T-008 pilot test group
(`commons-arm-kinematics`) are also untouched.

## Detector: frozen video-only recipe, refitted here

The demo checkpoint is the field-v1 video-only control, refitted in this worktree through the
T-024 runner rather than inherited (37 prepared training images, 9 minibatches per epoch, batch 4,
30 epochs and 270 optimizer updates, 384-pixel inputs, frozen `backbone.encoder` — 223 tensors,
8,325,892 of 30,147,076 parameters trainable — AdamW at 1e-4, process seed 42, final epoch).
Training took 17.4 minutes on the CPU and its last epoch validated at COCO mAP50 0.6487 and
mAP50–95 0.4787, so the selection rule and the final epoch coincide at epoch 30.

The instrument check reproduces the published control exactly:

| Check | Expected | Observed |
| --- | ---: | ---: |
| Development AP50 | 71.08% | 71.08% |
| Development AP50–95 | 50.93% | 50.93% |
| Precision at confidence 0.50 | 93.22% | 93.22% |
| Recall at confidence 0.50 | 110/208 (52.88%) | 110/208 (52.88%) |

Its observations hash `83db7e455053813c…` is T-017's, T-021's and T-024's control observation
fingerprint, and its `model` weight-group digest `1d8b3431a645d4e5…` is the published control
digest, so the numbers are read from the same instrument those reports measured. The checkpoint
used for the demo is `fit-video-only/training/weights/last.pt`, file SHA-256
`186e3d97296d79c24a9455a34d8bd1b9051eba5c8aa294a73f96064f5042387d`; the file hash is
path-dependent because the trainer serialises absolute paths, which is why the weight-group digest
is the identity that travels.

## Forecast model: an explicit baseline, not a forecaster

The demo uses `--forecast-model`-equivalent `Baseline("constant_velocity")`. It needs no forecaster
or calibration artifact, and constant velocity with 0.8 s of history led the field development
baseline comparison while the reserved test groups still carry no deployed forecast, so a GRU fit
here would add a forecast measurement this ticket does not claim. The run directory records
`forecast.name = constant_velocity`, `checkpoint_sha256 = null` and `calibration_sha256 = null`.

## The exact commands

```bash
UV_PROJECT_ENVIRONMENT="$PWD/artifacts/rfdetr-env" uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'

# instrument check: refit the frozen video-only recipe and score development
artifacts/rfdetr-env/bin/python tools/annotate/field-v1/real_inference_demo.py fit \
  --dataset /Users/lucas/PythonProjects/octopath-artifacts/field-v1 \
  --checkpoint /Users/lucas/PythonProjects/octopath-artifacts/pretrained/rf-detr-nano.pth \
  --output artifacts/real-inference-demo

# the demo: same config, camera mode auto, two-second horizon, annotated MP4
artifacts/rfdetr-env/bin/python tools/annotate/field-v1/real_inference_demo.py run \
  --dataset /Users/lucas/PythonProjects/octopath-artifacts/field-v1 \
  --fit artifacts/real-inference-demo \
  --clip /Users/lucas/PythonProjects/octopath/data/raw/commons-misc-octopus-clips/octopus.ogv \
  --config configs/pipeline.yaml --output artifacts/real-inference-demo/outputs

# independent replay and the recorded properties
artifacts/rfdetr-env/bin/octopus render \
  --input /Users/lucas/PythonProjects/octopath/data/raw/commons-misc-octopus-clips/octopus.ogv \
  --records artifacts/real-inference-demo/outputs/run-edd20aaa49ff3c3a/frames.jsonl \
  --metadata artifacts/real-inference-demo/outputs/run-edd20aaa49ff3c3a/run.json \
  --output artifacts/real-inference-demo/outputs/run-edd20aaa49ff3c3a/rerendered.mp4
artifacts/rfdetr-env/bin/python tools/annotate/field-v1/real_inference_demo.py verify \
  --run-dir artifacts/real-inference-demo/outputs/run-edd20aaa49ff3c3a \
  --clip /Users/lucas/PythonProjects/octopath/data/raw/commons-misc-octopus-clips/octopus.ogv \
  --presence tools/annotate/evidence/real-inference-demo-presence.json \
  --replay artifacts/real-inference-demo/outputs/run-edd20aaa49ff3c3a/rerendered.mp4 \
  --cli-log artifacts/real-inference-demo/cli-attempt.log \
  --output tools/annotate/field-v1/verification/real-inference-demo.json
```

`run` calls the shipped `octopus.pipeline.process_video` with `PipelineConfig` from
`configs/pipeline.yaml` and camera mode `auto`, exactly as `octopus process` does, and differs from
the CLI in one line: it passes the field-v1 `RFDETRDetector` adapter
(`tools/annotate/field-v1/compare_detectors.py`) instead of `YoloDetector`. Run
`run-edd20aaa49ff3c3a`, identity fingerprint `a2af53ec918837d8…`, was produced at 08:52–08:56 local
on 2026-12-11 from source commit `ec4ddc958f353c02…`.

## Artifacts

Large files stay under gitignored `artifacts/`. Recorded hashes are the pipeline's own
`run.json → output_sha256` values, re-read from disk.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `frames.jsonl` | 1,526,302 | `81cc010581dddd200e735c64cdb3df6d60b067a1f19931f644eb58dd77076228` |
| `trajectories.parquet` | 44,710 | `200f54cfae3c83152c3304ab8fec1eb05132d44311d6f0327705fc656532fdc1` |
| `summary.json` | 1,223 | `ea26d33f9cb4b9f516934820214335cd587bf6bf166960d9b35c3bf8e937c454` |
| `annotated.mp4` | 28,627,814 | `52372598938fb0ebf388e537b76e33b91bab6fa32e3d24d6fc65505af7131cef` |
| `resolved-config.yaml` (sidecar) | 1,463 | `752e1660e1b904ea94775c7d366d3c4ae9915e02f838b20354291b725c9d5a4a` |
| `rerendered.mp4` (independent replay) | 28,627,814 | `52372598938fb0ebf388e537b76e33b91bab6fa32e3d24d6fc65505af7131cef` |

`frames.jsonl` holds 1,278 typed per-frame records and `trajectories.parquet` 897 rows over 13
columns. The independent replay is **byte-identical** to the pipeline's own encode: `octopus
render` re-decodes the source, re-renders from the saved records without any model, and lands on
the same file hash.

## FFprobe properties of `annotated.mp4`

| Property | Value |
| --- | --- |
| Container | `mov,mp4,m4a,3gp,3g2,mj2` |
| Codec / profile | `h264` / High |
| Pixel format | `yuv420p` |
| Resolution | 960 × 720 |
| Frame rate | `24000/1001` (23.976), time base `1/90000` |
| Frames (`-count_frames`) | 1,278 |
| Duration | 53.303256 s |
| Bit rate | 4,294,872 bit/s |

The source carries a Vorbis track and the output does not: `render.audio` is `false` in
`configs/pipeline.yaml`, so the MP4 is video only, and the run made no audio copy.

## Presentation-timestamp replay

Replaying `frames.jsonl` against the encode independently: 1,278 frames in the MP4 for 1,278
records, origin 0.0 s, last expected stamp 53.261542 s against 53.261544 s observed, maximum
absolute deviation 6 µs, zero non-monotonic pairs, and a container duration of 53.303256 s against
53.303250 s composed from the last stamp plus the final inter-frame gap, so the last-frame duration
survives the encode. Source PTS spacing is preserved rather than resampled to a constant rate.

## Throughput probe

Measured inside the run by `process_video` itself (no warm-up exclusion, 1,278 frames, 960 × 720
decode, 384-pixel inference), Apple M3, 8 cores, CPU only, `torch.set_num_threads(4)`. Other agent
work was running on the host: load average 4.89 / 7.13 / 7.95 and one concurrent Python process
holding about 2.2 cores, so treat these as a loaded-host probe.

| Stage | ms per frame |
| --- | ---: |
| decode | 3.755 |
| detector (RF-DETR Nano, 384) | 190.709 |
| camera estimation | 15.229 |
| renderer and H.264 encode | 8.850 |
| tracker | 0.102 |
| forecaster | 0.107 |

| Run summary | Value |
| --- | ---: |
| Elapsed | 286.275 s |
| Effective throughput | 4.464 fps (4.568 fps after warm-up) |
| Latency p50 / p90 / p95 / p99 | 222.063 / 253.942 / 272.499 / 308.102 ms |
| Peak process memory (`ru_maxrss`) | 945,029,120 bytes (901.3 MiB) |

## What the detector actually found

Measured at **384-pixel inputs** on the T-029 adapter run `run-edd20aaa49ff3c3a`; the T-032
`octopus process` run at the same resolution reproduces every count in this table.

No reviewed ground truth exists for this clip, so the miss rate below comes from one reviewer's
frame-level presence judgment on every 50th decoded frame (26 frames), written before any detection
record was read. It is a presence measure, not a box measure.

| Quantity | Value |
| --- | ---: |
| Frames with at least one detection at the 0.10 floor | 1,053 / 1,278 (82.4%) |
| Frames with a detection at the 0.50 display threshold | 460 / 1,278 (36.0%) |
| Detections emitted | 1,243 (0.97 per frame) |
| Detection confidence mean / median / max | 0.4113 / 0.3935 / 0.8243 |
| Track IDs | 17 (six reach confirmed status, 11 of one or two frames) |
| Track-frames | 897 (confirmed 766, lost 103, tentative 28) |
| Forecasts available | 151 / 897 (16.83%) |
| Forecast suppression | `insufficient_history` 489, `camera_unreliable` 129, `lost` 103, `unconfirmed` 25 |
| Sampled frames with a visible octopus | 26 / 26 |
| Detected at 0.50 on those frames | 8 / 26 — **miss rate 69.23%** |
| Detected at the 0.10 floor on those frames | 22 / 26 — miss rate 15.38% |

The failure is camouflage, not tracking: while the animal crosses open sand the detector finds it
and ByteTrack confirms long tracks (track 4 across frames 14–168, 15 across 657–900, 16 across 903–1092, and 17 across 1111–1277,
which is the swimming segment to the end of the clip), and the renderer draws the box, track id and
confidence — `octopus 0.65` on track 15 at 29.2 s. Over the camouflaged first half
the detector returns nothing above the display threshold for stretches of 100 frames or more,
which is the same weakness the dev split reports at box level (0 of 22 camouflaged boxes matched at
confidence 0.50).

Camera estimation is the second finding: 1,010 frames are `stabilized` and 268 `unreliable`
(`reference_warmup` 144, `insufficient_background_match` 112, `reference_drift` 11,
`initial_frame` 1),
and the reference changes 143 times across 144 distinct reference ids on a hand-held 960 × 720 take.
Each change clears trajectory histories, which is why 489 of 897 track-frames are suppressed as
`insufficient_history` and only 16.83% of track-frames carry a forecast.

## The `octopus process` gap

T-030 closed this gap: `detector.model` now selects the detector family, so the CLI loads a field
checkpoint itself. The commands and artifacts of the closing run, and of the T-032 run at the
tables' resolution, are recorded here.

### The T-030 run, at 416-pixel inputs

```console
$ PYTHONPATH=$PWD/src artifacts/rfdetr-env/bin/octopus process \
    --input /Users/lucas/PythonProjects/octopath/data/raw/commons-misc-octopus-clips/octopus.ogv \
    --output artifacts/scratch/cli-rfdetr-committed --config configs/pipeline.yaml \
    --detector artifacts/real-inference-demo/fit-video-only/training/weights/last.pt \
    --detector-model rfdetr-nano --forecast-model constant_velocity --camera-mode auto \
    --predict-horizon 2.0 --visualize
{"run": "artifacts/scratch/cli-rfdetr-committed/run-c0d5e875c34ee9cd"}
```

`PYTHONPATH` pointed the T-029 environment at the closing commit `79180ec`; an environment
installed from that commit needs no override. The checkpoint records `model_family='rfdetr'` and
has file SHA-256 `186e3d97…`, which `run.json` carries as the detector digest. The run wrote
`frames.jsonl` (`0028282c…`, 1,351,071 B), `trajectories.parquet` (`3b4fd454…`, 821 rows),
`summary.json` (`fa211697…`) and `annotated.mp4` (`cb48ba36…`, H.264 yuv420p, 1,278 frames,
53.303 s) at 416-pixel inputs, 1,278 frames in 136.4 s of CPU. `octopus render` reproduced the
encode byte for byte and replaying `frames.jsonl` against it gives a maximum deviation of 6 µs
with zero non-monotonic pairs, the same properties reported for the adapter run above. Without
`--detector-model` the same command now exits 1 with
`octopus: checkpoint …/last.pt was trained with model_family='rfdetr' but detector.model is
'yolox-nano'; set detector.model to 'rfdetr-nano' in the pipeline config (process and benchmark
also accept --detector-model rfdetr-nano)` instead of the libreyolo loader error quoted below.

That run's `frames.jsonl` and `summary.json` carry per-frame inference timing, so their digests
move between runs while the encode and the trajectories do not.

### The T-032 run, at 384-pixel inputs

T-032 removed the pinned 416, so the shipped config resolves RF-DETR Nano's 384 and the CLI now
runs the same operating point as every table above. Both runs in the table used the frozen
video-only recipe refitted in this worktree (`last.pt` file SHA-256 `d0d34955…`, model weight
digest `1d8b3431a645d4e5…` — the T-030 file hash differs because the trainer serialises absolute
paths), and the command quoted is the shipped-config one.

```console
$ artifacts/rfdetr-env/bin/octopus process \
    --input /Users/lucas/PythonProjects/octopath/data/raw/commons-misc-octopus-clips/octopus.ogv \
    --output artifacts/cli-input-size/after --config configs/pipeline.yaml \
    --detector artifacts/real-inference-demo/fit-video-only/training/weights/last.pt \
    --detector-model rfdetr-nano --forecast-model constant_velocity --camera-mode auto \
    --predict-horizon 2.0 --visualize
{"run": "artifacts/cli-input-size/after/run-55c7f85733148daa"}
```

| Quantity | 416-pixel run `run-0574cc8b5af714bf` | 384-pixel run `run-55c7f85733148daa` |
| --- | ---: | ---: |
| `run.json → detector.input_size` | 416 | 384 |
| `run.json → detector.checkpoint_input_size` | 384 | 384 |
| Detections emitted | 1,201 (0.94 per frame) | 1,243 (0.97 per frame) |
| Frames with a detection at the 0.10 floor | 1,056 (82.6%) | 1,053 (82.4%) |
| Frames with a detection at the 0.50 display threshold | 454 (35.5%) | 460 (36.0%) |
| Confidence mean / median / max | 0.4045 / 0.4089 / 0.8161 | 0.4113 / 0.3935 / 0.8243 |
| Track IDs | 15 | 17 |
| Track-frames (`trajectories.parquet` rows) | 821 | 897 |
| Forecasts available | 11.57% | 16.83% |
| Camera statuses (stabilized / unreliable) | 1,011 / 267 | 1,010 / 268 |
| CPU time for 1,278 frames | 98.239 s | 90.478 s |
| `trajectories.parquet` | `3b4fd454…`, 41,391 B | `200f54cf…`, 44,710 B |
| `annotated.mp4` | `cb48ba36…`, 28,563,990 B | `52372598…`, 28,627,814 B |

The 384-pixel run reproduces the T-029 adapter run's `annotated.mp4` and `trajectories.parquet`
byte for byte (`52372598…` and `200f54cf…` above are that run's recorded digests), so the CLI and
the field-v1 adapter now score one operating point; `octopus render` re-encoded the run's own
records to the same `annotated.mp4` hash. The 416-pixel run reproduces the T-030 digests
(`3b4fd454…` and `cb48ba36…`) from the same weights, which is what makes the row-to-row comparison
a measurement of the input size rather than of the checkpoint. The 416-pixel run also reports the
mismatch instead of hiding it:

```console
UserWarning: checkpoint …/last.pt records 384-pixel training inputs but detector.input_size is 416;
set detector.input_size: 384 to infer at the resolution the checkpoint was trained at
```

[Input-size reconciliation](../tools/annotate/field-v1/verification/cli-input-size-reconciliation.json)
carries both run records, the checkpoint digest each used, the before-and-after counts and the
check that the 384-pixel run matches the field-v1 counts and artifacts.

### The gap as T-029 recorded it

The literal command from the brief, with the required forecast option added, could not run this or
any other field-v1 checkpoint:

```console
$ artifacts/rfdetr-env/bin/octopus process --input .../octopus.ogv --output artifacts/scratch/cli-attempt \
    --config configs/pipeline.yaml \
    --detector artifacts/real-inference-demo/fit-video-only/training/weights/last.pt \
    --forecast-model constant_velocity --camera-mode auto --predict-horizon 2.0 --visualize \
    > artifacts/real-inference-demo/cli-attempt.log 2>&1; echo $?
octopus: Failed to load model weights from .../last.pt: Checkpoint was trained with
model_family='rfdetr' but is being loaded into 'yolox'. Use the correct model class for this checkpoint.
```

`octopus.cli.runtime` instantiates `octopus.detection.yolo.YoloDetector`, which wraps
`LibreYOLOX` and rejects anything but a one-class YOLOX checkpoint; `DetectorConfig.model` is
`Literal["yolox-nano"]`, and `octopus/evaluation/run.py`, `octopus/forecasting/train.py` and
`octopus/forecasting/calibration.py` share the same constructor. The field-v1 detector therefore
reaches the pipeline only through a `Detector` adapter, as it has in every field report since
T-012, and the shipped CLI path is still verified with YOLOX-Nano and synthetic or pilot footage
only. `octopus process` also requires exactly one of `--forecaster`/`--forecast-model`; the demo
command in the runbook shows a `--forecaster` run, so a baseline run needs the explicit flag. At the
time of that recording the CLI was a single-package module, `octopus/cli.py`, which holds the
runtime both commands share.

## Proposed follow-ups

Not filed; recorded for the roadmap owner.

1. **Choose how the RF-DETR dependency ships.** T-030 closed the dispatch half of this
   follow-up: `detector.model` selects the family, `process`, `benchmark`, `evaluate`,
   `train forecaster` and `calibrate` load through `build_detector`, and the import stays lazy so
   the core install remains transformers-free. The environment is still the gap: RF-DETR needs
   `transformers==5.4.0`, which `uv.lock` omits, so this run used the hand-built T-029 environment.
   Done when a locked install (`uv sync --locked --extra ml` plus a documented extra) runs
   `octopus process --detector <video-only control last.pt> --detector-model rfdetr-nano` on a
   licensed clip and writes the four artifacts with replay-identical timestamps. Evidence: the CLI
   run and the lazy-import error recorded above.
2. **Audit a camera policy for hand-held low-quality clips.** 268 unreliable frames, 143 reference
   changes and 489 `insufficient_history` suppressions on this take. Done when a policy experiment
   on non-test hand-held clips reports reference churn and forecast availability against the
   current `auto` setting, the way T-013 did for the development clips.
3. **Decide the annotated-output operating point for wild footage.** At `visible_confidence` 0.50
   the renderer annotates 36.0% of frames and hides detections it emits at 0.10–0.50; the
   camouflage strata in the dev split suggest this is a threshold decision, not a bug. Done when a
   matched-precision or matched-recall operating-point analysis states which threshold an exported
   demo should use and why.
4. **Route the field-v1 runners through `build_detector`.** `compare_detectors.py` and the runners
   that import from it build their own `RFDETRDetector` and score at `RF_INPUT_SIZE`, so they do
   not honour `DetectorConfig.input_size` and cannot emit the mismatch warning T-032 added. The
   adapter and the CLI agree at 384 because `RF_INPUT_SIZE` reads `DetectorConfig`'s `rfdetr-nano`
   default, which is a shared constant rather than a shared code path. Done when every field-v1
   runner loads its detector through `build_detector`, so a config change reaches the reports and a
   checkpoint/config size mismatch is reported there too. Evidence: the adapter class and
   `RF_INPUT_SIZE` in `compare_detectors.py`, and the T-032 reconciliation record.

## Doc wording for the roadmap owner

`README.md` currently says "The CPU pipeline, detector training and independent replay have been
verified with synthetic data." and `docs/status.md` M5 reads "Synthetic gate complete, real
inference pending". Both are now out of date for the shipped `Pipeline` and still true for the
`octopus process` entry point. Suggested replacements, left unapplied because the roadmap is the
supervisor's file:

- README: "The CPU pipeline, detector training and independent replay have been verified with
  synthetic data and with one licensed wild clip processed end to end; the `octopus process` entry
  point still loads YOLOX-Nano checkpoints only."
- M5 row: status "Synthetic gate and one licensed real-inference run complete, CLI detector
  coverage pending", evidence "A 45-frame VFR test produced JSONL, Parquet, and a 2.25-second H.264
  MP4 with replay-identical presentation timestamps. The field-v1 video-only control then ran
  end to end on a CC BY 2.0 wild clip (1,278 frames, 960 × 720): 36.0% of frames annotated at 0.50,
  six confirmed tracks, 16.83% forecast availability, a 69.23% miss rate on camouflaged sampled
  frames, and a byte-identical independent replay. [Real-inference demo](real-inference-demo.md)"

## Reproduce from clean

```bash
UV_PROJECT_ENVIRONMENT="$PWD/artifacts/rfdetr-env" uv sync --locked --extra ml --extra evaluation
uv pip install --python artifacts/rfdetr-env/bin/python 'transformers==5.4.0'
# then the commands in "The exact commands" above, in order
```

The two CLI runs in "The T-032 run, at 384-pixel inputs" are the same command with and without a
`detector.input_size: 416` line added to a copy of the shipped config; the script's docstring in
`tools/annotate/field-v1/cli_input_size_reconciliation.py` shows the call that turns both run
directories into the committed reconciliation record.

`make check` and `.venv-tickets/bin/tickets check --topic` pass on the closing commit.
