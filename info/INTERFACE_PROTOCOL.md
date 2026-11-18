# Better CRF interface protocol

Package 2.1.1; mathematical model 2.1. Default configuration selected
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

Anterior, dorsal and right are positive. Native-frame registration performs
rigid fitting with reflections, without fitting scale. At least four declared
noncoplanar anchors allow anchor registration; otherwise `auto` tries blind
rigid hypotheses. Blind pose selection does not verify anatomical handedness.
Partially anchored native inputs need four noncoplanar anchors.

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
  attributes. A full acquisition Session-H5 is a display source, not a Query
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

File exports: `annotations.csv`, `annotations.npz`, `full_ranking.npz`,
`confidence_features.npz`, `inference.json`, plus pose alternatives when blind
registration is used. Scores and beliefs are not calibrated probabilities.

## Editor and display-only activity

`run_annotation(input_file, output_folder, file_type="auto",
display_activity=None, port=0, resume=True)` is the notebook input/output
entry point. It accepts the Query file types above, exports
`annotations.csv` / `annotations.json` / `annotations.query.npz`, and returns
an `AnnotationRun` with `url`, `editor_html`, `csv`, `session_file`,
`query_file`, `save()` and `close()`. The generated `annotation_editor.html`
opens the local editor while the Python process remains running. A matching
saved session is restored on rerun; mismatched input/model/pose fails without
overwriting saved annotations. The editor's Save button updates the same
`annotations.*` files. `annotation_run.json` records local output locations.

`Model.edit(input_file, output_folder, port=8765, display_activity=None)`
returns a running local HTTP server. `server.session` is the transactional
`InteractiveSession`. Later manual edits reuse cached observed activity and
fixed XYZ. Invalid edits or failed inference do not commit state.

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
| GET | `/activity/meta` | Shared axis, provenance and behavior intervals |
| GET | `/activity?row=0` | Cached native-ROI ratio/activity and ΔR/R₀ |
| GET | `/artifacts/<name>` | Download only `annotations.csv`, `annotations.json`, `annotations.query.npz`, `annotation_editor.html` or `annotation_run.json` from the declared output folder |
| POST | `/select` | `{"row":0}` |
| POST | `/constraints` | `{"action":"add","row":0,"identity":"AVAL"}` |
| POST | `/constraints` | `{"action":"remove","row":0}` or `{"action":"clear"}` |
| POST | `/infer` | `{}` |
| POST | `/save` | `{"path":"review.json"}` |
| POST | `/load` | `{"path":"review.json"}` |

Save/restore stays inside the declared output folder and checks the input,
model, config, native ROI IDs and frozen XYZ. Saved identity proposals are not
independent biological ground truth.
