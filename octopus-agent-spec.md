# OCTOPUS — Autonomous implementation specification

**Document type:** Executable implementation brief / coding-agent prompt  
**Version:** 1.0  
**Project:** Octopus detection, multi-object tracking, and short-horizon trajectory forecasting  
**Primary language:** Python  
**Execution model:** Offline training and streaming, causal video inference

## 0. Agent directive

Act as the lead machine learning engineer and software engineer responsible for implementing this repository from an empty project through a reproducible, tested, evaluated release. This document is both the implementation prompt and the source of truth for requirements.

Do not return only a plan, architecture description, pseudocode, or recommendations. Create the repository, implement the CLI and modules, acquire and validate permitted data, train the models where compute and data are available, execute tests and benchmarks, generate the specified artifacts, and document actual results. Work through the milestones in dependency order. Preserve intermediate artifacts and experiment metadata so interrupted runs can be resumed.

Inspect the existing working directory, repository instructions, available disk space, Python environment, GPU and video tools before modifying anything. Preserve existing user work. Use version control when available. Make routine, reversible engineering decisions autonomously; document material deviations. Do not initiate paid training, create cloud resources that incur charges, publish code or footage externally, or obtain restricted assets without explicit authorization.

Do not invent datasets, licenses, annotations, training results, metrics, pretrained weights, or benchmark outputs. Distinguish implementation completeness from model-performance completeness. If real data, annotation labor, connectivity, compute, or authorization is unavailable, finish every independent component and report the precise remaining blocker, its impact, and the reproducible command needed to complete it. Synthetic fixtures are permitted for tests only and must never be represented as genuine training or evaluation data.

## 1. Objective and scope

Build an end-to-end computer vision pipeline that accepts an underwater video containing zero or more octopuses and produces:

1. Per-frame octopus detections with bounding boxes and confidence scores.
2. Persistent, stream-local tracking IDs and timestamped position histories.
3. Short-term predictions of each eligible track's future two-dimensional position, with measured uncertainty when calibrated.
4. An annotated playback video and machine-readable results suitable for downstream rendering and analysis.
5. A reproducible training, evaluation, and inference workflow with dataset and model provenance.

The system must use actual video content. All overlay positions, IDs, confidences, trails, forecasts, and uncertainty regions must derive from real inference records rather than decorative animation.

### 1.1 Required MVP

- Single detection class: `octopus`; all other objects are background.
- Transfer-learned lightweight bounding-box detector.
- Multi-object tracking using detection association.
- Causal 2D trajectory forecasting over a maximum horizon of 2.0 seconds.
- Initial support for stationary and sufficiently stabilised underwater footage.
- CLI-based local inference on MP4 and other supported video inputs; no web service required.
- Offline rendering of an annotated MP4 and export of inference records.
- CPU functionality for smoke tests and inference; CUDA acceleration where available. Use compatible devices only, and report unsupported operations accurately.
- Model training, evaluation, error analysis, and release reproducibility.

### 1.2 Explicit exclusions from MVP

Do not implement 3D localisation, geographic coordinates, physical speed in metres per second, species recognition, individual identification across separate recordings, behavioural intent classification, arm pose tracking, live network cameras, web uploads, or a hosted dashboard. These features require separate validation or calibration.

The prediction target is short-term **image-plane position**, not a claim about the octopus's destination, intentions, or real-world path. Do not predict a visible trajectory when the camera reference frame cannot be established.

## 2. Architecture and component boundaries

Implement the following directed pipeline:

```
Video decoder (frames + presentation timestamps)
    -> optional camera-reference estimation / stabilisation
    -> octopus detector
    -> association tracker
    -> per-track causal state and sampled trajectory history
    -> forecast eligibility + trajectory model
    -> structured inference records
    -> independent overlay renderer
    -> playback MP4 + JSONL + summary
```

Keep components independently replaceable. A detector must not depend on rendering; a tracker must not require future detections; a forecaster must consume only causal track state; a renderer must be able to reproduce overlays from saved inference records without loading any model.

Use typed interfaces and dependency injection for the detector, tracker, camera-motion estimator, forecaster, decoder, and renderer. Permit test doubles at those boundaries. Avoid introducing microservices or databases for the MVP.

### 2.1 Default technical stack

- Python 3.11 or a compatible pinned version; target Linux for CUDA training.
- PyTorch for detector training and trajectory networks.
- Ultralytics YOLO11n as the initial detector backend, subject to the license gate below.
- ByteTrack as the initial tracker; BoT-SORT as a comparison backend.
- OpenCV for image processing and camera-motion estimation.
- PyAV or an equivalent FFmpeg-based decoder that preserves presentation timestamps.
- FFmpeg for encoding and FFprobe for validation.
- CVAT for video annotation and polygon/point support if required later.
- NumPy, Pandas/PyArrow where appropriate; PyYAML and typed configuration validation.
- `pytest`, static checking, formatting, and a pinned dependency lock.

Resolve compatible dependency versions before training, record platform-specific constraints, and pin exact resolved versions. Do not assume every PyTorch backend supports the same operations. Keep CPU-only installation and tests available without requiring a GPU.

### 2.2 License gate

Before selecting a detector implementation, verify the licenses of its runtime, code, pretrained weights and resulting model, and determine whether the intended use is compatible. Ultralytics publishes AGPL-3.0 and enterprise licensing information at https://www.ultralytics.com/license. Do not infer that publishing only the weights or only the video resolves every license issue.

If the selected license is incompatible or the deployment requirements are unknown, isolate the backend behind the detector interface, document the decision, and use an appropriately licensed alternative such as a PyTorch-based detector whose code and weights have been verified. Do not purchase a license. Preserve the remainder of this specification when replacing the detector.

Verify the license and provenance of every dataset, checkpoint, and footage asset independently. Do not bypass authentication, download restrictions or usage conditions. Store raw restricted assets locally and exclude them from published release artifacts unless explicitly permitted.

## 3. Repository and configuration contract

Use the following layout, adapting only where required by existing repository conventions:

```
octopus/
  pyproject.toml
  dependency-lock.*
  README.md
  LICENSE
  .gitignore
  Makefile
  Dockerfile
  configs/
    detector.yaml
    tracker.yaml
    forecast.yaml
    pipeline.yaml
    sources.yaml
  src/octopus/
    __init__.py
    cli.py
    config.py
    types.py
    video/
      decode.py
      encode.py
      camera.py
    datasets/
      acquire.py
      manifest.py
      validate.py
      split.py
      convert.py
      trajectories.py
    detection/
      interface.py
      yolo.py
      train.py
    tracking/
      interface.py
      association.py
      history.py
    forecasting/
      interface.py
      baselines.py
      gru.py
      train.py
      calibration.py
    evaluation/
      detection.py
      tracking.py
      forecasting.py
      benchmark.py
    visualization/
      renderer.py
    pipeline.py
  tests/
    unit/
    integration/
    fixtures/
  data/
    raw/
    annotations/
    processed/
    manifests/
  artifacts/
    detector/
    forecaster/
    calibration/
    evaluation/
  outputs/
  docs/
    dataset.md
    annotation.md
    architecture.md
    evaluation.md
    runbook.md
    status.md
```

Files shown are expected responsibilities; combine modules only when doing so preserves the interfaces. Do not generate empty placeholder modules or unused directories as a substitute for implementation. The wildcard in the lockfile name denotes the chosen package manager’s actual lockfile; create that concrete file. Keep large media, datasets, credentials and checkpoints out of Git by default. Provide checksums and reconstruction instructions for excluded dependencies.

All paths must be resolved explicitly and portably, with clear errors for missing inputs. Use deterministic experiment IDs, seeded pseudo-random generators where supported, and run-specific output directories. Record exact command lines, source revision, configuration, split manifest hash, dependency versions, hardware and checkpoint hashes.

Configuration precedence: built-in defaults < YAML configuration < explicit CLI overrides. Reject unknown configuration keys and invalid ranges rather than silently ignoring them.

## 4. Data acquisition and governance

Maintain distinct but related datasets:

- **Detection dataset:** still images or extracted frames, with exhaustive visible-octopus bounding-box labels and intentional backgrounds.
- **Sequential dataset:** continuous clips with verified track identities, frame timestamps and position labels; used for tracking evaluation and trajectory training.
- **Demo dataset:** representative footage with verified permission for the intended release; reserved independently from training and parameter tuning when used as a generalisation demonstration.

Still-image annotations alone cannot support tracker evaluation or trajectory learning.

### 4.1 Initial sources to investigate

The following are leads, not pre-approved or verified downloads:

| Source | URL | Candidate role |
|---|---|---|
| Roboflow Octopus Dataset workspace | https://universe.roboflow.com/octopus-dataset | Octopus detection imagery; verify each project and its classes |
| Underwater Objects Dataset | https://universe.roboflow.com/underwater-jofhu/annotation_of_underwater_objects | Supplementary positives and negatives |
| Dryad, Videos used in creating ethograms for Callistoctopus furvus | https://doi.org/10.5061/dryad.83bk3jb2x | Behavioural footage and metadata; verify that actual videos are accessible, not only tabular ethograms |
| Underwater Detection Dataset | https://universe.roboflow.com/object-detection-in-underwater-marine-environment/underwater-detection-irtsw-dljx0 | Supplementary images containing various marine classes |

Also accept user-provided footage from a local directory. Only automatically acquire sources with verified permission and supported acquisition routes. Never implement an acquisition step that depends on scraping unauthorised or inaccessible video platforms.

Create a source manifest before ingestion. Each source entry must record a stable internal source ID, URL or local input reference, publisher/creator, dataset or asset version, original license and attribution, acquisition date, permitted uses, access method, review status and notes. Record actual file size and SHA-256 for every acquired asset. Unknown license or provenance is grounds for quarantine, not silent inclusion.

### 4.2 Acquisition targets

These are initial planning targets, not reported totals or reasons to fabricate data:

| Dataset element | Target |
|---|---:|
| Positive detection images | 2,000–5,000 |
| Verified negative detection images | 500–1,000 |
| Independently sourced or recorded continuous clips | 50–100 |
| Annotated continuous footage | 30–60 minutes |
| Visibility and motion diversity | Stationary, crawling, swimming, camouflage, partial occlusion, varying scale and lighting |

Prioritise independent videos and diversity over near-duplicate frames. Detect exact duplicates by hash and investigate visually similar media using perceptual hashes or another reproducible method. Maintain counts per source, species when known, recording group, split, visibility and motion category.

Include difficult negatives: rock textures, coral, kelp, sand, other cephalopods, crabs, fish, artificial objects and genuinely empty underwater scenes. Do not relabel images with unannotated octopuses as negatives.

### 4.3 Canonical dataset schema

Use versioned manifests with explicit relative asset paths. Required media manifest fields:

| Field | Meaning |
|---|---|
| `asset_id` | Stable unique identifier |
| `source_id` | Reference to source provenance |
| `recording_group_id` | Shared ID for related/derived media from a capture session or source video |
| `video_id` | Parent video identifier, nullable for independent images |
| `relative_path` | Path relative to the dataset root |
| `sha256` | Content checksum |
| `media_type` | image or video |
| `width`, `height` | Decoded source dimensions |
| `duration_s`, `nominal_fps` | Nullable for images; nominal FPS is descriptive only |
| `split` | train, val, test, or demo; null until group assignment |
| `license_status` | verified, restricted, or unknown |
| `annotation_status` | unannotated, draft, reviewed, or excluded |
| `camera_mode` | static, moving, stabilised, or unknown |

Store video annotations in a canonical frame/instance format containing `video_id`, decoded `frame_index`, `timestamp_s`, `track_id`, `class_name`, `bbox_xyxy`, `visibility`, `occluded`, `truncated`, and nullable `mantle_xy`. Use `track_id` only within its associated video. Store annotations in source-pixel coordinates. The canonical format must preserve video identity and visibility; conversions to YOLO image labels must not overwrite or replace it.

### 4.4 Annotation protocol

Create documented CVAT tasks and import/export tooling. Use video track mode for continuous sequences. Label one bounding box around the visible extent of each individual octopus. Do not include shadows, detached objects or arbitrary surrounding habitat. If a specimen is partly outside the frame, clip the box to image bounds and mark it truncated. Mark partial occlusions explicitly. Mark fully invisible intervals as absent/outside; do not draw speculative ground-truth boxes for unseen animals.

Preserve a single ground-truth track ID across temporary occlusion only when the identity can be established confidently; otherwise mark the identity as ambiguous and exclude the affected interval from ID and trajectory ground truth as documented by the evaluation protocol. Never silently reuse an identity for another animal.

Use video interpolation only as an annotation aid. Inspect keyframes and intermediate frames, correcting for changes in silhouette, direction and visibility. Review all test annotations and a representative sample of training annotations. For mantle annotations, mark the centre of the mantle only when visible and sufficiently identifiable; leave it null otherwise.

Pseudo-labels may accelerate drafting only. Do not use unreviewed pseudo-labels as test ground truth. If annotation requires human judgement beyond available capability, export a complete review queue and explicit instructions, then mark real-model training/evaluation as blocked where applicable.

### 4.5 Validation, conversion and splitting

Implement automated validation for missing files, corrupt media, invalid dimensions, NaN/Inf coordinates, non-monotonic timestamps, duplicate labels, unknown classes, zero-area or out-of-bounds boxes, inconsistent track IDs, missing source provenance and split leakage.

Assign splits by `recording_group_id` before extracting frames, augmenting, or constructing trajectory windows. Default proportions: 70% train, 15% validation, 15% test, applied to independent groups rather than individual frames. Keep derived clips, duplicate images, recording sessions and known repeated specimens together. Freeze a deterministic split manifest. Do not move test examples into training after results are inspected.

Extract detection frames at a configurable rate, initially 1–2 Hz with additional reviewed hard examples and negative frames. Preserve temporal continuity for sequential evaluation and trajectory construction. Reconcile decoded timestamps and annotations; never guess frame alignment from nominal FPS for variable-frame-rate video.

Convert reviewed detection labels to single-class YOLO format using valid normalised centre-x, centre-y, width and height. When collapsing other labelled classes to background, verify the source contains exhaustive octopus annotations. Preserve empty label files for verified negative samples. Export tracking ground truth into the format required by the chosen MOT evaluator, retaining the mapping back to canonical timestamps.

The validation command must emit a machine-readable quality report and exit non-zero on fatal errors. Support validation of pre-split imports; require complete split assignments and leakage checks for the final training-ready data validation. Warn about insufficient coverage, class imbalance and small splits. Do not continue to real training with invalid or unreviewed mandatory data.

## 5. Detector

Implement an initial one-class lightweight YOLO detector using verified pretrained weights rather than training from random initialisation by default.

### 5.1 Training configuration

```yaml
model: yolo11n
num_classes: 1
class_names: [octopus]
input_size: 640
max_epochs: 100
patience: 20
batch_size: auto
seed: 42
pretrained: true
```

Map configuration fields accurately to the actual backend; resolve automatic batch size to a value compatible with available memory. Parameterise device, checkpoint, optimizer settings, learning rate, resolution, batch size and augmentations. Begin with reasonable backend defaults for unspecified training parameters, and record their resolved values.

Apply plausible underwater augmentations to training only: moderate colour/white-balance shifts, brightness/contrast adjustment, mild blur, scale, translations and horizontal flips. Avoid transformations that create implausible training scenes or invalid labels. Validation and test use deterministic preprocessing without random augmentations.

### 5.2 Inference contract

Input a decoded image and timestamp. Return zero or more typed detections:

```text
Detection:
  class_name: "octopus"
  confidence: float in [0, 1]
  bbox_xyxy: [x1, y1, x2, y2] in source pixels
```

Map resized/letterboxed detector coordinates back to the source image correctly, clip to valid image bounds, remove invalid boxes, and ensure no model-specific tensor objects leak into the public contract.

Expose detection confidence and NMS IoU thresholds in configuration. The tracker must receive sufficiently low-confidence detections for association recovery; do not discard them at the detector boundary using the stricter visible-overlay threshold. Tune both thresholds and association parameters on validation footage, never on test footage.

Save the best and last checkpoints, epoch metrics, validation plots, resolved training configuration, metadata and dataset fingerprint. Benchmark lightweight and higher-capacity variants only if justified by validation failure or available compute.

## 6. Tracking and camera reference

### 6.1 Association tracker

Use ByteTrack initially. Provide BoT-SORT as a comparison or fallback for scenes with camera motion and more difficult association. Validate the effective tracker mode against installed backend documentation, including whether global camera-motion compensation is enabled. Do not mistake improved association for corrected physical trajectory coordinates.

Implement independent tracker state per video. Reset state at the beginning of each file, on discontinuity or explicit reset, and after scene cuts. IDs must be unique within the complete output stream, including after a reset; use a stream-level ID namespace if backend IDs are reused.

Each active track maintains the latest matched detection, tentative/confirmed/lost status, timestamps, age, last observed position, missing-observation duration, and a bounded history. Parameterise confirmation and loss thresholds. Initial defaults: minimum three matched observations before forecasting; maximum lost-track lifetime 0.8 seconds, mapped to the selected track-update cadence. Tune on validation clips.

Do not represent a tracker-estimated position during an occlusion as a new visual detection. Distinguish detector-observed state from tracker extrapolation; suppress new public forecasts when a track is lost or observations are stale. A tracker ID can persist through a short gap, but forecasting requires renewed valid observation history.

### 6.2 Position definition

The MVP position reference is the centre of the visible bounding box, explicitly labelled `bbox_center`. Keep the interface extensible to `mantle_center`, but do not mix reference types inside a trajectory without resetting history. A future mantle estimator must be separately trained and validated.

Bounding-box centre changes can result from arm deformation rather than whole-body motion. Quantify this limitation during evaluation. When mantle landmarks exist, compare centre-based motion with the anatomical reference.

Store both source-pixel position and reference-coordinate position. Define the forecasting coordinate system consistently:

- In verified static footage, reference coordinates equal source-pixel coordinates.
- In stabilised footage, reference coordinates are obtained using the causal frame-to-reference transform.
- Use a fixed reference image width and height and scale both spatial axes by the reference-image diagonal for model inputs and normalised Euclidean error. Do not independently scale x and y for Euclidean distances.
- Never infer physical dimensions or physical speed without calibration.

### 6.3 Camera motion policy

Support `static`, `auto` and `stabilized` modes. Default to `auto`; an explicit `static` override is a user assertion and must be recorded in metadata.

In auto mode, estimate background image motion using a reproducible method such as robust feature correspondences and affine/homography fitting with outlier rejection. Exclude tracked foreground boxes from background feature selection where feasible. Assess match count, inlier ratio, residual error, transform magnitude, transform consistency, and scene-cut likelihood. Keep thresholds configurable and validate them on known static and moving samples.

Use camera status `static`, `stabilized`, or `unreliable`. If reliable stabilisation is implemented, accumulate a causal transform into a stable reference coordinate system, reset on scene cuts, and validate drift. If that capability is not reliable on the input, continue detector and tracker inference, but mark forecasts unavailable. Do not use transforms estimated from future frames.

A forecast in a stable reference frame may be projected back onto the current source image with the inverse current transform for rendering. That projection assumes the current view, not knowledge of future camera motion. Document parallax and depth limitations; a planar image transform cannot generally correct arbitrary underwater 3D camera movement.

## 7. Trajectory forecasting

### 7.1 Temporal sampling and eligibility

Initial settings:

```yaml
sample_rate_hz: 5
observation_seconds: 2.0
prediction_seconds: 2.0
min_valid_history_fraction: 0.8
max_observation_gap_seconds: 0.4
minimum_confirmed_observations: 3
```

At an eligible forecast origin `t`, define a regular past-time grid from `t - 2.0` through `t`, inclusive: 11 historical samples at 0.2-second intervals. Forecast ten future samples at `t + 0.2`, `t + 0.4`, ..., `t + 2.0`.

Use decoded presentation timestamps, not assumed frame indices. Reconstruct past-grid observations causally from detections available on or before each sample time, with explicit validity, age and missingness. A causal hold or filter may supply a numerical estimate for a missing point; do not mark it observed. No smoothing or interpolation using observations later than the point being estimated at inference.

Precompute or stream bounded per-track history. Require a full observation horizon, confirmed track, reliable camera reference, at least 80% valid history, current fresh matched detection and no excessive observation gap. Reset history at scene cuts, coordinate-system changes, reference-point changes and identity discontinuities.

Use explicit forecast statuses: `available`, `insufficient_history`, `unconfirmed`, `lost`, `stale_observation`, `camera_unreliable`, `model_unavailable`, and `invalid_input`. If multiple conditions hold, apply a deterministic priority and record reasons. Only available forecasts have future coordinates.

### 7.2 Training examples

Build windows from canonical sequential annotations after split assignment. Generate training, validation and test windows independently. Ground-truth target timestamps must align to the regular grid; allow offline interpolation of labels only between trustworthy annotations in the same continuous identity segment, with a small documented maximum gap. Exclude target intervals with ambiguous identity, unreliable camera reference or missing ground truth. Never use offline target interpolation to provide future information to runtime history features.

Define the forecast target as displacement from the origin position in reference coordinates divided by the fixed reference-image diagonal. Keep reference origin and scale in each sample so predictions can be inverted exactly. Store sample IDs, video and recording group, track ID, origin timestamp, history tensor, target tensor, and observation/target masks.

Use ground-truth histories to establish forecasting capacity and predicted detector/tracker histories to establish deployed performance. For model training on noisy predicted histories, produce those histories using models trained only on permitted training data; preferably use out-of-fold predictions, or explicitly document the risk of in-sample detector performance. Do not construct training samples from held-out test clips.

### 7.3 Baselines

Implement the following independent forecasters first, all using the same horizon, coordinate system, eligibility contract and evaluation cohort:

1. **Stationary:** predict the last observed position at all future timesteps.
2. **Constant velocity:** estimate recent velocity from timestamped valid positions using robust regression or a documented recent-window estimator; extrapolate linearly.
3. **Kalman:** causal state-space filter with state `[x, y, vx, vy]`, timestamp-dependent transition matrix and configured process/measurement noise. Propagate the state for each future timestep.

Tune baseline parameters only on validation data. Always retain the stationary and constant-velocity models as genuine comparisons. Return explicit availability status if the required observations are unavailable.

### 7.4 Learned model

Implement a lightweight GRU forecaster. Begin with one recurrent layer, hidden size 64, a small MLP output head, and a residual forecast relative to the constant-velocity baseline. The network is not responsible for tracking identities.

Per historical sample, provide the following eleven features, consistently scaled and finite:

```text
relative_x, relative_y,
velocity_x, velocity_y,
acceleration_x, acceleration_y,
bbox_width, bbox_height,
observation_valid,
observation_age_s,
elapsed_sample_time_s
```

Position is relative to the forecast origin; spatial features are scaled by the fixed reference-image diagonal, and derivative units retain seconds. Derivatives must be calculated causally using valid timestamps. Bounding-box dimensions derive from observed or explicitly masked previous estimates; include a validity convention and test it. Fit any additional normalisation statistics only on training samples. Define the fallback feature values for invalid observations and encode them with the validity flag.

Model input shape: `[batch, 11, 11]` (history steps × features). Output shape: `[batch, 10, 2]` (future steps × x/y displacements). Use masked Smooth L1 or equivalent robust position loss, averaged over valid targets, and optionally a validation-selected acceleration or smoothness regularizer. Do not penalise legitimate abrupt turns simply to make overlays appear smooth.

Initial defaults: AdamW, learning rate 0.001, batch size 64 (memory dependent), maximum 100 epochs, patience 15, seeded data loading and gradient clipping. Record exact resolved hyperparameters, checkpoints, learning curves and data fingerprint.

Compare all candidates on the validation split. Promote the GRU only if it improves meaningful moving-track performance relative to simple baselines without unacceptable stationary or complete-cohort deterioration. Otherwise deploy the best validated baseline and retain the GRU as an explicitly documented experimental result. A neural model is not mandatory for production selection if it fails to add predictive value, but training and evaluating it remains a project objective when data permits.

### 7.5 Uncertainty

Do not interpret detection confidence as trajectory confidence. Initially calibrate forecast uncertainty on a held-out validation calibration subset or another independent calibration partition drawn without using the test set.

For each forecast horizon, estimate empirical radial position-error quantiles in the same coordinate system; provide a configurable nominal coverage, initially 90%. Require sufficient independently grouped calibration samples per horizon and report sample counts. For small or nonrepresentative calibration sets, emit null uncertainty and a reason rather than a fabricated confidence region. If feasible, compare stationary and moving calibration strata using a causal, origin-observable motion condition.

Represent uncertainty as a per-step radius in reference coordinates. Clearly label the radius as an empirical marginal prediction region; do not claim that the entire multi-step trajectory is contained with the same probability. Evaluate actual per-horizon empirical coverage and average radius on the untouched test set. If using covariance or distributional model outputs later, calibrate and evaluate them separately.

## 8. Data contracts and outputs

Persist initial run metadata JSON before inference, followed by streamable JSON Lines. Treat configuration, inputs and provenance as immutable; atomically update only completion status and final output metadata when the run terminates. One JSON object per decoded frame, including frames with no detections. Every file must include or reference schema version 1. Validate against a typed schema. JSON must contain no NaN or Infinity.

### 8.1 Run metadata (`run.json`)

Required fields: schema version, run ID, input path/reference and checksum, video ID, dimensions, decoder metadata, device, detector name/version/checkpoint hash, tracker backend/version, forecasting model name/checkpoint hash (nullable for baseline), calibration hash (nullable), camera mode and reference convention, full resolved configuration or an attached configuration path, source commit identifier, start time, output filenames, and final completion status.

### 8.2 Frame record (`frames.jsonl`)

Example record (illustrative values define shape only; never write these values as fake inference):

```json
{
  "schema_version": 1,
  "video_id": "video-001",
  "frame_index": 412,
  "timestamp_s": 13.733333,
  "image_width": 1920,
  "image_height": 1080,
  "camera": {
    "status": "static",
    "reference_id": "scene-001",
    "image_to_reference": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  },
  "detections": [
    {
      "detection_id": 0,
      "class_name": "octopus",
      "confidence": 0.91,
      "bbox_xyxy": [604.0, 386.0, 928.0, 694.0]
    }
  ],
  "tracks": [
    {
      "track_id": 1,
      "status": "confirmed",
      "observed": true,
      "matched_detection_id": 0,
      "bbox_xyxy": [604.0, 386.0, 928.0, 694.0],
      "position_reference": "bbox_center",
      "position_xy": [766.0, 540.0],
      "reference_position_xy": [766.0, 540.0],
      "last_observed_timestamp_s": 13.733333,
      "forecast_status": "insufficient_history",
      "forecast": null
    }
  ]
}
```

Detection IDs are frame-local; track IDs are video-local but never reused within a processed video. `observed=false` implies no matched detection, and any estimated box/position must be explicitly distinguished through status. Unreliable camera frames have nullable reference coordinates/transforms. Store raw detector confidence on detections, not synthetic tracker estimates.

### 8.3 Available forecast object

When a forecast is available, set `forecast_status="available"` and store:

- `model_id`, `origin_timestamp_s`, `reference_id`, `position_reference`, `sample_rate_hz`, `horizon_s`.
- Ordered `steps` containing `dt_s`, `target_timestamp_s`, `reference_xy`, nullable `projected_image_xy` and nullable `uncertainty_radius_reference_px`.
- `uncertainty` containing method, nominal coverage, validation calibration identifier and availability status; values must be null when unavailable.

Provide exactly ten future points for the default 2-second horizon, or an explicitly configured integer multiple of the sample interval up to the trained horizon. Reject unsupported extrapolation. The first point is strictly in the future, not a duplicate of the observed point. Forecast points may extend outside the frame; do not silently clip their data. Clip or omit off-screen visual elements during rendering.

### 8.4 Other outputs

Each successful processing run must contain:

```
outputs/<run-id>/
  run.json
  resolved-config.yaml
  frames.jsonl
  trajectories.parquet
  summary.json
  annotated.mp4             # when rendering requested
```

The trajectory table contains one row per track observation/estimate, retaining timestamps, validity, coordinate reference, and track ID. Provide an additional forecast table or retain forecast arrays in JSONL; do not lose provenance of prediction origins.

Summary fields must include frames decoded/processed, elapsed time, effective FPS, detector/tracker/forecaster/renderer timings, peak memory where measurable, track count, forecast availability rate, forecast suppression counts and warnings. Use a finished/failed/interrupted status and do not mark a partial output as successful. Stream records incrementally and validate output integrity. Use atomic finalisation or explicit partial filenames to prevent accidental consumption of incomplete output.

## 9. Evaluation and promotion gates

Use the same frozen held-out groups for final evaluation and compare hyperparameters on the validation split only. Report counts of independent groups, frames, trajectories, forecast windows and excluded cases. Report per-source and relevant challenge subsets. Avoid overinterpreting estimates from a small number of independent clips. Where feasible, obtain uncertainty intervals by resampling recording groups rather than overlapping trajectory windows.

### 9.1 Detection

Report mAP@0.50, mAP@0.50:0.95, precision, recall, PR curves, false positives and false negatives. Evaluate reviewed positive and negative examples. Identify the effects of camouflage, partial visibility, lighting, small object size, motion blur, and domain differences. Save representative failure cases with source references and attribution restrictions.

Initial release target: mAP@0.50 >= 0.75 on the held-out test data. Report actual performance even when this target is not met.

### 9.2 Tracking

Evaluate on continuous annotated test footage using a verified MOT evaluator (for example, TrackEval where compatible with dataset format). Use a consistent matching IoU threshold and evaluator conventions, documenting visibility/ignore-region handling. Report HOTA, IDF1, MOTA when useful, identity switches and fragmentations. Include detection failures rather than evaluating only hand-picked successful tracks.

Compare ByteTrack and BoT-SORT on validation data, then freeze the selected tracker for test evaluation. Initial release target: IDF1 >= 0.80. Report whether enough multi-instance and occlusion scenarios exist to support conclusions about identity association.

### 9.3 Forecasting

Compute displacement errors in reference pixels and in units of the fixed reference-image diagonal.

- ADE: mean Euclidean position error over valid future timesteps.
- FDE: Euclidean error at a specified endpoint, including 1.0-second and 2.0-second horizons.
- For each fixed horizon, report the number of eligible origins, number with forecasts, matched ground-truth coverage, missing-target exclusions, and error metrics.
- Report stationary and moving subsets independently. Define motion using a documented reference-space displacement threshold determined before test evaluation. A future-motion label may be used for evaluation strata only, never as a runtime input.
- Compare matched examples on identical origins and targets. Report the separate coverage rate for each model so abstention cannot artificially improve the benchmark.
- Report uncertainty coverage and width at each horizon. State the calibration sample size and any unavailable calibration results.

Evaluate forecasting in two modes: oracle histories derived from annotations, and deployed histories produced by the detector and tracker. For deployed histories, associate predicted tracks with ground truth using a deterministic MOT matching protocol, handle identity switches explicitly, report misses/false tracks and evaluate only the correspondences defined by the protocol. Do not quietly drop all difficult trajectories.

Initial learned-model promotion target: at least 10% reduction in ADE on the paired moving-track cohort relative to the validation-selected constant-velocity baseline, with complete-cohort and stationary performance assessed before promotion. Pre-register a non-inferiority tolerance on validation data before comparing candidates; report its justification and reject models that exceed it. Determine model selection on validation data; final test performance is reporting only. If the threshold is missed, document the failure and ship the best validated baseline if functional gates are satisfied.

### 9.4 Throughput

Benchmark decode + inference + tracking + forecasting separately from and together with rendering. Report hardware, resolution, codec, batch size, accelerated backend, precision, warm-up policy, throughput, latency distributions and memory use. Initial target: >= 15 decoded and processed frames per second for a representative video on a designated CUDA GPU. If a CUDA GPU is not available, record CPU/MPS measurements where supported and mark the GPU target unverified.

## 10. Video renderer

Implement an independent renderer consuming video frames and saved frame records, not neural model state. Match records to source frames using frame index and presentation timestamps; fail clearly on incompatible input or missing records. Preserve playback duration and timeline, including variable-frame-rate handling where supported; validate the encoded file with FFprobe. Do not silently speed up or slow down the source. Preserve audio only when explicitly configured and compatible with asset permissions.

Provide default overlays:

- Visible octopus bounding box, class, tracking ID and true detector confidence when observed.
- Historical path for each current track, computed from stored observed positions; use gaps or a clearly different style for estimated-only segments.
- Distinct dashed predicted future path, origin marker, and optional horizon labels.
- Optional uncertainty radii/regions derived from calibrated forecast values; omit when unavailable.
- Optional frame index, timestamp, active track count, and inference timing.
- A configurable cobalt-blue/electric-yellow palette and overlay density.

For moving/stabilised camera footage, project history and forecasts from the stable reference into the current view using the permitted transform. Never draw incompatible histories across scene/reference resets. Do not draw predicted trajectories for unavailable forecasts.

Support a compact overlay preset for embedding an actual inference clip on a website, and a diagnostic preset for debugging. Export standard H.264 MP4 with broadly compatible pixel format when available. If preparing a looping demo, select a coherent licensed segment and render a valid playback cut; do not falsify continuity of tracking or predictions across a loop seam. Do not deploy a website or publish the footage as part of this implementation.

## 11. CLI contract

Install an executable `octopus` command using Python package entry points. Every subcommand must support `--help`, typed arguments, actionable errors, and non-zero exit status on failure. No interactive UI is required. Paths in examples are repository-relative and refer to files/configurations produced by the corresponding prerequisites.

Implement the following commands:

```bash
# Validate environment and report device/codec capabilities
octopus doctor

# Discover/acquire approved sources into the raw data store
octopus data acquire --sources configs/sources.yaml --output data

# Import/convert reviewed labels from a local CVAT export or supported source
octopus data import --input data/annotations --dataset data

# Validate provenance, labels, temporal consistency and leakage
octopus data validate --dataset data

# Deterministically assign groups and produce detection/sequence manifests
octopus data prepare --dataset data --seed 42
octopus data validate --dataset data

# Fine-tune detector
octopus train detector --config configs/detector.yaml --dataset data \
  --output artifacts/detector

# Build causal windows and train forecasts, including baseline comparison
octopus train forecaster --config configs/forecast.yaml --dataset data \
  --detector artifacts/detector/best.pt --output artifacts/forecaster

# Calibrate the selected forecast estimator on validation data
octopus calibrate --dataset data --config configs/forecast.yaml \
  --detector artifacts/detector/best.pt --forecaster artifacts/forecaster \
  --output artifacts/calibration

# Evaluate components and end-to-end operation on frozen test split
octopus evaluate --dataset data --split test --config configs/pipeline.yaml \
  --detector artifacts/detector/best.pt --forecaster artifacts/forecaster \
  --calibration artifacts/calibration --output artifacts/evaluation

# Process a new video using selected detector/tracker/forecaster
octopus process --input specimen.mp4 --output outputs \
  --config configs/pipeline.yaml --detector artifacts/detector/best.pt \
  --forecaster artifacts/forecaster --calibration artifacts/calibration \
  --camera-mode auto --predict-horizon 2.0 --visualize

# Re-render saved inference without model execution
octopus render --input specimen.mp4 --records outputs/<run-id>/frames.jsonl \
  --metadata outputs/<run-id>/run.json --output outputs/<run-id>/rerendered.mp4

# Hardware performance benchmark
octopus benchmark --input specimen.mp4 --config configs/pipeline.yaml \
  --detector artifacts/detector/best.pt --forecaster artifacts/forecaster \
  --output artifacts/evaluation/benchmark
```

Support baseline inference through an explicit `--forecast-model stationary|constant_velocity|kalman` option without a learned checkpoint. When a learned model is requested but missing, fail with a precise error unless the operator explicitly enabled a documented baseline fallback. Provide a model-selection manifest under `artifacts/forecaster` identifying the validation-selected model, its required artifact files and the applicable data fingerprint. Calibration must be tied to that selection. Never silently load an unrelated calibration or incompatible checkpoint.

Ensure commands can be reproduced from a clean checkout. Include a single quick-start sequence in README, including install, explicit data setup, training, processing and tests. Implement a reproducible CPU smoke test that does not require downloading weights or accessing the network.

## 12. Testing and failure handling

Implement automated tests for:

- Bounding-box coordinate conversion, letterbox inversion, clipping, invalid labels and class mapping.
- Manifest validation, hashing, duplicate detection and group-level split leakage prevention.
- Timestamp monotonicity, variable-frame-rate alignment, frame/record matching and resampling accuracy.
- Tracker reset, persistent identity through short gaps, new identity assignment, namespace collisions, lost tracks and multi-object state isolation.
- Bounds on history memory; full history horizon and missingness eligibility rules.
- Stationary and constant-velocity forecasts on analytically known synthetic trajectories; Kalman output shape and timestamp-dependent updates.
- Learned input/output shapes, masked loss, finite outputs, checkpoint round trip and reproducible preprocessing.
- Causality: modifying frames or detections strictly after the prediction origin cannot change the forecast at that origin.
- Image/reference-coordinate transform inversion, camera-motion suppression, scene-cut resets and inconsistent reference detection.
- Forecast/uncertainty schema validation, applicable calibration checks, missing checkpoint rejection and unavailable-forecast semantics.
- Renderer independence from ML frameworks, off-screen path handling, absence of fake values, correct overlay timing and frame dimensions.
- CLI exit statuses, configuration precedence, clear missing-file errors, partial-run handling and reproducible output layout.

Use small generated geometrical videos and deterministic fake detections strictly as offline test fixtures. Label these tests as synthetic. Add an integration test running decode, test-double detector, tracker, forecast, serialisation and render into a temporary directory. Verify MP4 with FFprobe. Add an optional real-video integration test with a licensed fixture and actual detector checkpoint when available.

Run lint, type checks and tests on a clean environment. Continuous integration should not execute costly model training, require CUDA, or depend on unreviewed internet downloads. Include real-model regression tests separately when permitted assets and weights exist.

Handle zero detections, corrupted/unsupported video, empty dataset, insufficient annotated sequences, unavailable device, decoder errors, failed model loading, low-confidence tracking, identity uncertainty and unreliable camera motion explicitly. Never generate fabricated successful output in these cases.

## 13. Execution order and milestone gates

Maintain `docs/status.md` with explicit completed, failed, blocked and pending milestones, commands executed, actual evidence paths and material decisions. Update it after each milestone.

| Milestone | Required work | Gate before promotion |
|---|---|---|
| M0 — Bootstrap | Environment audit, repository/package, configuration schemas, initial working CLI and doctor command, tests, lockfile | Clean CPU installation; doctor reports capabilities; no placeholders used as implementation |
| M1 — Data | Source audit, permitted acquisition, annotation protocol, import, validation, split and conversion | Reviewed, fingerprinted datasets; no fatal validation or leakage; evidence of independent groups |
| M2 — Detection | Fine-tune real detector, evaluate on validation data, error analysis, checkpoint metadata | Working inference adapter and validated checkpoint; actual metrics available |
| M3 — Tracking | Integrate ByteTrack, compare BoT-SORT, camera policy, persistent tracks and canonical output | Real sequential inference plus MOT validation; camera/identity edge-case tests |
| M4 — Forecast | Baselines, causal dataset construction, GRU training, validation selection and uncertainty calibration | All baselines benchmarked; selected model and calibration status explicit; causality tests pass |
| M5 — End-to-end | Full CLI processing, structured output, independent renderer, integration tests | New input processed without manual intervention; exported output schema and playback validated |
| M6 — Evaluation | Frozen held-out test evaluation, failure analysis, throughput benchmark | Actual component metrics, coverage and failures; targets measured or explicitly unverified |
| M7 — Release | Reproducible setup, artifacts, documentation, licensed demo export | Acceptance checklist satisfied; no fake metrics, missing required assets or unsupported release claims |

If M1 is blocked, still implement and test M2–M7 code paths with clearly labelled test fixtures where possible. Do not mark real training or real evaluation milestones completed on the basis of synthetic tests.

If quantitative targets are missed, record actual values, diagnose failure categories, and perform a bounded, evidence-driven tuning cycle on validation data. Do not repeatedly tune against the test set. Retain the simpler baseline if it outperforms the learned model. Distinguish an engineering-ready prototype from a performance-validated release.

## 14. Release deliverables and acceptance criteria

Deliver the implementation repository with the following required artifacts:

- Pinned environment, install instructions, executable CLI, typed configurations, and CI/test configuration.
- Source and dataset manifests, annotation rules, split fingerprints, validation reports and dataset reconstruction instructions.
- Real trained detector checkpoint and its training/evaluation metadata when reviewed data and compute permit.
- Implemented ByteTrack and benchmarked alternative, canonical tracking exports and MOT evaluation.
- Implemented stationary, constant-velocity, Kalman and GRU forecast candidates; trained GRU and comparative results when trajectory data and compute permit; explicit selected estimator manifest.
- Calibration artifact with empirical coverage results, or documented unavailable-calibration status.
- Full end-to-end evaluation report, machine-readable metrics, failure examples and performance benchmark.
- At least one verified, licence-compatible annotated real-inference demonstration video where data permits, its structured outputs and replay instructions.
- Automated tests and their actual execution results.
- `docs/status.md` recording unresolved blockers and material deviations.

A completed, performance-validated release requires all of these conditions:

1. Genuine held-out underwater videos are processed without manual intervention.
2. Detection, tracking and forecasting are demonstrably executed on actual footage with correct timestamp and identity handling.
3. The model selection, split integrity, evaluation and uncertainty policy are reproducible and supported by real evidence.
4. The exported video and structured results correspond frame-for-frame, contain no fabricated predictions, and are valid for independent re-rendering.
5. Critical tests pass, the release instructions work from a clean environment, and all dependencies and assets have documented provenance.
6. Targets are measured against the frozen test set; misses and unverified performance are explicitly reported rather than represented as successes.

An implementation with unavailable data or compute may be functionally complete but is not a performance-validated release. Do not claim this project is fully complete until both functionality and required real-data evidence are present. If blocked, leave the functioning code, test results, the exact missing input or permission, and the command to resume.

## 15. Reference documentation

Verify installed-version compatibility against authoritative documentation before relying on external APIs:

- Ultralytics tracking: https://docs.ultralytics.com/modes/track/
- Ultralytics tracking datasets: https://docs.ultralytics.com/datasets/track/
- Ultralytics licensing: https://www.ultralytics.com/license
- CVAT video track annotation: https://www.cvat.ai/academy/track-mode
- PyTorch: https://pytorch.org/docs/
- TrackEval: https://github.com/JonathonLuiten/TrackEval
- FFmpeg: https://ffmpeg.org/documentation.html

Dataset links in Section 4 are candidates to investigate. Verify availability and rights before adding any assets to the final dataset.

## 16. Final agent execution instruction

Begin implementation immediately by completing M0 and auditing M1. Continue through all authorised, feasible milestones without waiting for discretionary approval. At the end, provide the repository location, exact commands executed, test outcomes, measured metrics, artifact paths, and a precise account of any blocked gates. Do not substitute a written implementation plan for the implementation and evidence.
