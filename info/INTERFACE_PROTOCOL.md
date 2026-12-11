# Better CRF interface protocol

Package 2.2.0; mathematical model 2.1. Default configuration selected
2026-11-18. All indices below are zero-based.

## Python Query

```python
from better_crf import Query
Query(xyz, roi_id=None, anchors={}, activity=None, time=None, velocity=None,
      volume_id=None, condition="unknown", coordinate_frame="AP_DV_LR",
      coordinate_unit="um", metadata={})
```

| Field | Shape / meaning |
|---|---|
| `xyz` | Finite float N×3, at least two ROIs; columns AP, DV, LR |
| `roi_id` | Unique native IDs, N; default 0…N−1 |
| `anchors` | `{row_index: canonical_identity}`; explicit known identities, unique |
| `activity` | Float N×T, already joined by native ROI ID; NaN is missing |
| `time` | Strictly increasing, finite T-vector of measured seconds, optional |
| `volume_id` | Original T-vector of volume IDs, optional; never silently called seconds |
| `velocity` | T-vector with forward positive and reverse negative; NaN unknown |
| `condition` | Experimental stratum; unknown values use pooled priors |
| `coordinate_frame` | `AP_DV_LR` for aligned coordinates, `native` otherwise |
| `coordinate_unit` | `um`; explicitly tagged empirical scale is accepted but uncalibrated |
| `metadata` | JSON object; no hidden truth labels or automatic anchors |

Anterior, dorsal and right are positive. `Model.predict`, `Model.predict_file`,
`Model.edit`, `annotate` and `run_annotation` share geometric preprocessing.
The default `scale_normalization="rms"` first matches the centered RMS radius
to `position_mean` in the selected training resource with one isotropic factor.
The rigid pose search then operates at that common scale.
At least four declared noncoplanar anchors allow anchor registration; otherwise
native-frame `auto` tries blind rigid hypotheses with reflections. A partially
anchored native input still needs four noncoplanar anchors.

With `registration="auto"`, `AP_DV_LR` is an explicit declaration that the input
pose is already aligned. `registration="blind"` forces pose search even for
that frame and requires zero anchors; `registration="anchors"` forces fitting
with at least four noncoplanar declared anchors. Blind selection does not verify
anatomical handedness. `scale_normalization="none"` retains the supplied scale
and is appropriate for physically calibrated partial fields of view. Pixel
units still require explicit physical calibration or an explicitly empirical
input unit; normalization does not infer microscope voxel dimensions.
See [the formula, limitations and provenance](PREPROCESSING.md).

All ROIs enter inference, including unlabeled ones. Named identities are
unique within an animal; `__unassigned__` may repeat. Missing identities in
the field of view are allowed. Bilateral observations are computed within
the current animal; synchronized traces are never compared across animals.

## Files

`load_query(path)` / `Model.predict_file(path, output_folder)` accept:

- **NPZ:** `xyz`, optional fields with the names above; anchors use
  `anchor_rows`, `anchor_names`; scalar strings `condition`,
  `coordinate_frame`, `coordinate_unit`; JSON string `metadata_json`.
- **H5:** `/xyz`, `/roi_id`, optional `/activity`, `/time`, `/velocity`,
  `/volume_id`, `/anchor_rows`, `/anchor_names`. Scalar conventions are root
  attributes; `metadata_json` may be a scalar UTF-8 dataset or root attribute.
  A full acquisition Session-H5 is a display source, not a Query
  until an explicit static geometry/native-ROI bridge has been prepared.
- **CSV/TSV:** columns `AP,DV,LR` and optional `roi_id`.
- **JSON:** corresponding array fields and an optional `anchors` object.

An `activity_file` NPZ sidecar needs explicit `roi_id` and N×T `activity`.
Its rows are joined by ID, not assumed to share the Query's row order.
Unmatched Query ROIs receive NaN traces. Duplicate sidecar IDs fail.

No input `truth`, `labels` or guessed identity field becomes a solver feature.
Only the explicit anchor fields fix identities.

## Output

`Model.predict(Query)` returns a dictionary:

- `prediction`: assigned identity string per ROI.
- `ranking`: assigned identity first, then final conditional-field candidates;
  `ranking[:, :5]` gives Top5. This is not a marginal-probability ranking.
- `xyz`, `states`, `beliefs`, `fields`, `labels`: aligned geometry and numeric
  structured inference outputs.
- `score`: normalized feasible local assignment contrast.
- `confidence`: NaN for this uncalibrated deployment fit.
- `diagnostics`: selected pose, optimization stages, timing and objective
  components; global optimality is not asserted.
- `preprocessing`: scale factor, source/reference/output RMS radii, pose method,
  reference fingerprint, and an affine transform reproducing the output XYZ.

File exports: `annotations.csv`, `annotations.npz`, `full_ranking.npz`,
`confidence_features.npz`, `inference.json`, plus pose alternatives when blind
registration is used. Scores and beliefs are not calibrated probabilities.
Additional files are `preprocessing.json`, `preprocessing_geometry.npz`
(`xyz_raw`, aligned `xyz`, `reference_xyz`, native `roi_id`, `matrix`, `offset`)
and a reusable `preprocessed.query.npz`. Non-unit empirical scale changes tag
the output Query as `empirical_um_like_not_physical_calibration`; they cannot
silently enter physical-unit confidence-calibration strata.

## Editor and display-only activity

`run_annotation(input_file, output_folder, file_type="auto",
display_activity=None, registration="auto", scale_normalization="rms",
port=0, resume=True)` is the notebook input/output
entry point. It accepts the Query file types above, exports
`annotations.csv` / `annotations.json` / `annotations.query.npz`, and returns
an `AnnotationRun` with `url`, `editor_html`, `csv`, `session_file`,
`query_file`, `save()`, `export_html()` and `close()`. The generated `annotation_editor.html`
opens the local editor while the Python process remains running. A matching
saved session is restored on rerun; mismatched input/model/pose fails without
overwriting saved annotations. The editor's Save button updates the same
`annotations.*` files. `annotation_run.json` records local output locations.

`Model.edit(input_file, output_folder, port=8765, display_activity=None)`
returns a running local HTTP server. `server.session` is the transactional
`InteractiveSession`. Later manual edits reuse cached observed activity and
fixed XYZ. Invalid edits or failed inference do not commit state.
Preprocessing is run once, before the pose is frozen; it is not repeated after
manual labels change. Session signatures include the preprocessing policy.
Older sessions remain on disk and may require a new output directory.

The editor shows real inference stages, BP iteration counts and elapsed time
for locking, unlocking, clearing, re-inference and session restoration. Its
percentage measures stage/iteration completion, not estimated wall time.
`GET /progress` is independent of the inference lock. The optional POST
`progress_id` (1–128 printable ASCII characters) is echoed as `operation_id`;
clients should ignore snapshots for other operations. Snapshots include
`status` (`idle`, `running`, `completed`, `failed`), `stage`, `fraction`,
`current`, `total`, `elapsed_seconds`, and `error`. Failures never report
100% completion.

Each `/state` ROI retains its string `topk` and adds aligned `topk_support`
values and `other_support`. These are a stable softmax of final pairwise
conditional-field scores at temperature 1 across **all** identities not
reserved by hard constraints, including `__unassigned__`. Top5 is not
renormalized separately. Other ROI assignments remain fixed while evaluating
these fields; the values do not marginalize unique-identity reallocations or
optional higher-order factors. They are relative support, not calibrated
correctness probabilities or full CRF marginals. The assigned identity stays
first even if another identity has greater local support. Hard-locked ROIs
display their constraint source with null support, never artificial 100%
model confidence. CSV exports add `candidate_1_support` … `candidate_5_support`
(fractions from 0 to 1) alongside the existing identity columns.

The live and offline pages provide a display threshold on the current
assignment's relative support. Both point coordinates/labels and the ROI
selection list use the same filter and retain immutable source row IDs.
The threshold is inclusive; zero means no support filtering, including
unassigned and missing-support rows. Positive thresholds exclude those rows.
Anchors, manual locks and pending edits follow a separate, initially enabled
retention checkbox, regardless of their support. Disabling it hides those
rows even at threshold zero. The displayed count separates automatic named
predictions from retained annotations. An empty result has an explicit message.
If the selected ROI becomes hidden, selection and its activity display are
cleared; entering a hidden row does not bypass the filter. Axis ranges still
use the complete cloud so filtering does not rescale the spatial reference.
The filter updates only the view, sends no inference request and leaves saved
predictions, constraints, native activity joins and export rows intact.
Support thresholds are not calibrated accuracy requirements. Re-inference
retains the selected threshold and applies it to the updated support values.

`AnnotationRun.export_html(path=None)` saves CSV/JSON/Query and captures
the same revision in an independent `annotations_viewer.html`. The
notebook uses `better_crf.editor.export.export_annotation_html(run)`;
this also works with an already running session. The result embeds
Plotly, state, native ROI joins, float64 activity samples, behavior,
and clock provenance. No server or network is needed to select ROIs,
rotate the cloud, inspect Top5/support, switch signals or download the
selected trace CSV. This is a read-only snapshot. Re-export after edits.

`--display-activity` does not replace the model's inference activity.

- Session-H5: `/aligned/ratio/<native_id>` and/or
  `/denoised/ratio/<native_id>`, group attribute `neuron_ids`,
  `volume_numbers`, and optional `behavior_motion_state_manual`, `laser_on`.
  The supported archived volume/LabJack clock layout is independently
  checked before displaying seconds. Otherwise native volume IDs are used.
- NPZ: explicit `roi_id`, N×T `ratio`; alternatively `reference` and `calcium`
  for an explicitly labeled calculated ratio. Optional `volume_id`, real
  `time`, `behavior`, and source `metadata_json`.
- An undeclared `activity` signal is displayed as activity, not called stored
  ratio. A nonpositive reference yields a missing calculated ratio.

ΔR/R₀ uses finite-sample P20 per ROI; nonpositive/invalid baselines yield a
gap. Smoothing operates within finite, consecutively acquired segments.
Unannotated behavior is not inferred to be forward. All trace joins use native
ROI IDs, regardless of the current predicted or manually locked identity.

| Method | Path | Payload |
|---|---|---|
| GET | `/health` | — |
| GET | `/state` | — |
| GET | `/progress` | Inference operation ID, stage/iteration completion and elapsed time |
| GET | `/activity/meta` | Shared axis, provenance and behavior intervals |
| GET | `/activity?row=0` | Cached native-ROI ratio/activity and ΔR/R₀ |
| GET | `/artifacts/<name>` | Download only `annotations.csv`, `annotations.json`, `annotations.query.npz`, `annotation_editor.html`, `annotation_run.json` or `annotations_viewer.html` from the declared output folder |
| POST | `/select` | `{"row":0}` |
| POST | `/constraints` | `{"action":"add","row":0,"identity":"AVAL"}` |
| POST | `/constraints` | `{"action":"remove","row":0}` or `{"action":"clear"}` |
| POST | `/constraints` | `{"action":"stage","row":0,"identity":"AVAL","draft_revision":0}` |
| POST | `/constraints` | `{"action":"stage_remove","row":0,"draft_revision":1}` |
| POST | `/constraints` | `{"action":"stage_replace","manual":{"0":"AVAL","1":"AVAR"}}` |
| POST | `/constraints` | `{"action":"stage_clear"}` or `{"action":"discard"}` |
| POST | `/infer` | `{"draft_revision":2}` applies the complete draft in one transaction |
| POST | `/save` | `{"path":"review.json"}` |
| POST | `/load` | `{"path":"review.json"}` |

Save/restore stays inside the declared output folder and checks the input,
model, config, native ROI IDs and frozen XYZ. Saved identity proposals are not
independent biological ground truth.

The browser uses `stage` actions, which validate the proposed hard constraints
without inference. The immediate `add`/`remove`/`clear` APIs remain available.
`draft_revision` is an optional integer stale-edit guard; a mismatch leaves
the applied result and pending draft intact. `stage_replace` replaces the
whole manual proposal atomically, including identity swaps.

`/state` adds `draft_revision`, `pending_count`, `pending_constraints` (the full
proposed anchor/manual list) and `pending_changes`. Each ROI has a separate
`pending_identity`/`pending_action` (`add`, `replace`, `remove`). Staging never
changes `prediction`, `topk`, support or scores. `/infer` commits all drafts
only after the resulting labels and frozen XYZ pass the existing checks.
Failure keeps the complete draft and prior result.

Session JSON v1 includes optional `pending_manual_constraints` and
`draft_revision`; old sessions without them still load. CSV retains applied
predictions and separate pending columns. Query-NPZ includes applied anchors
only. An offline HTML with pending edits labels them as a draft, separate
from its last completed inference. The final notebook save cell upgrades
an existing editor's page, batch handler and inference execution kernels
without rerunning initial inference or changing its current result.

`diagnostics.runtime_acceleration` reports the move backend, CUDA move calls
and elapsed kernel time, any CPU fallback reason, retained search/stages and
float64 move arithmetic. This is execution metadata, not a model weight or
confidence measure.

Neuron knowledge is embedded in both pages as `crf21-knowledge-data`.
`neuron_knowledge.json` is a display-only reference; it never modifies
candidate support, constraints, ROI/activity mapping, or CRF potentials.
Each summary has at most 50 Unicode characters, excluding the identity
heading and collapsible references. Candidate knowledge selection is
independent from ROI selection. Full provenance and connection rules are
documented in `info/NEURON_KNOWLEDGE.md`.
