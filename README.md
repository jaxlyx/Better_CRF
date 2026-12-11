# Better CRF

A portable **C. elegans head-neuron identity model**: geometry, locomotion
coupling, within-animal activity relationships, and a local manual annotation
editor. Model **2.1**, deployment package **2.2.0**.

The 2.2 release adds shared geometric preprocessing, batch review, CUDA move
evaluation, support filtering and independent offline annotation export.
Fitted priors are unchanged. See [changes](CHANGELOG.md) and the
[versioning and release workflow](RELEASE.md).

## Install

Python 3.11 or later; CPU or an appropriate PyTorch CUDA installation.

```bash
git clone https://github.com/jaxlyx/Better_CRF.git
cd Better_CRF
python -m pip install .
# Include the editor and notebooks:
python -m pip install ".[interactive,notebooks]"
```

The wheel includes the fitted priors and editor JavaScript. Inference does
not download a model and does not depend on this repository being the working
directory. PyTorch is the main external dependency; install its CPU/CUDA build
appropriate to your environment.

## Integrate in Python

```python
from better_crf import Model, Query
import numpy as np

model = Model()  # Load priors once; selected November 18, 2026 configuration.
query = Query(
    xyz=np.asarray(your_xyz_um),            # N x 3, columns AP, DV, LR
    roi_id=np.asarray(your_native_roi_ids), # Unique source IDs, N
    coordinate_frame="AP_DV_LR",
)
result = model.predict(query)
names = result["prediction"]                # N; "__unassigned__" is permitted
top5 = result["ranking"][:, :5]
scores = result["score"]                    # Diagnostic margins, not probabilities
```

For synchronized activity, add `activity` (N×T), `time` (T, measured seconds),
`volume_id` (T), and `velocity` (T, signed forward/reverse measurement).
Rows must already match the same native ROI IDs. Missing activity remains
NaN. With no signed behavior, the direction unary contributes no evidence.
Anatomical `anchors={row: "identity"}` are optional explicit inputs.
Native coordinates require declared noncoplanar anchors or blind registration.
Unverified pixels must be calibrated before inference.

Prediction and editor entry points now share geometric preprocessing.
By default, `scale_normalization="rms"` matches the input's centered RMS radius
to the fitted training mean cloud using one isotropic factor. Native inputs
then use declared anchors or blind signed-PCA/rigid-ICP candidates; supplied
`AP_DV_LR` coordinates retain their declared orientation with `registration="auto"`.
Use `registration="blind"` to explicitly recheck a supplied orientation.
Blind registration retains reflected alternatives; it cannot verify anatomical
left/right from an unlabeled cloud.

For a small ROI subset or a cropped field of view, use
`scale_normalization="none"` to preserve a calibrated scale. Matching a partial
cloud to the complete atlas can otherwise enlarge it. Empirical normalization
is not a physical pixel-size calibration and does not make cellwise covariance
or shape distributions equal. See [preprocessing details](info/PREPROCESSING.md).

```python
frame, result = model.predict_file("query.npz", "outputs/annotations")
print(result["preprocessing"]["scale"]["scale_factor"])
calibrated_result = model.predict(query, scale_normalization="none")
tuned_model = model.with_config(activity_unary=0.25)
```

## Command line and manual editor

```bash
better-crf query.npz --output outputs/annotations
better-crf query.npz --output outputs/annotations --config overrides.json
better-crf query.npz --output outputs/annotations --coordinate-frame native --scale-normalization rms
better-crf-editor --input query.npz --output outputs/review --port 8765
```

Open `http://127.0.0.1:8765/`. Select a point, inspect Top5, lock an identity
and re-infer; save or restore JSON/CSV/Query-NPZ. The aligned XYZ stays fixed
after initialization. Predictions remain proposals, including after editing.

Re-inference displays real computation stages, BP iteration counts and elapsed
time. Sidebar Top5 candidates show color-coded relative support, normalized
over the full available identity set including unassigned. This support is not
a calibrated probability of correctness. Saved CSV files include each
candidate's support; hard-locked identities are labeled as constraints.

Use **置信度筛选 · 当前身份相对支持度** above the cloud to show only
predictions meeting a selected threshold. The cloud, identity labels and ROI
list update together and report the displayed count. Anchors, manual locks
and pending edits can be retained separately; they are never assigned 100%
model confidence. The threshold uses support for the **currently assigned**
identity, not the largest candidate score. A 90% support threshold does not
imply 90% identification accuracy. **显示全部** resets the view.
The same controls work in exported offline HTML.

The editor includes the selected ROI's ratio, ΔR/R₀, behavior/stimulus bands,
finite-segment smoothing and CSV export. Supply a display-only recording when
the Query does not carry the original ratio:

```bash
better-crf-editor --input query.npz --output outputs/review \
  --display-activity recording.h5
```

Stored ratio and calculated calcium/reference ratio are labeled separately.
Native ROI IDs determine every join. Missing values are not filled; time is
shown in seconds only when a real clock is available.

Python embedding: `server = model.edit("query.npz", "outputs/review", port=8765)`.
Stop it with `server.shutdown(); server.server_close()`.

The desktop editor fits the 3D cloud and activity plot into the viewport.
Only the sidebar content scrolls; its batch action buttons stay visible.
Cloud marker size is adjustable, and behavior rows use stronger colors.

Manual edits are now staged: choose a ROI, select its identity, and click
**暂存此身份**. Repeat for other ROIs, then click **应用 N 项并推理** once.
Purple square markers show pending edits. Current predictions, Top5 and
support remain from the last completed inference until the batch succeeds.
**撤销暂存** keeps the applied annotations. Saving retains the draft in the
session JSON; Query-NPZ anchors describe the last completed inference.

CUDA inference also evaluates large swap/three-cycle neighborhoods on the
GPU using float64 arithmetic. It retains every candidate, solver stage,
iteration budget and hard constraint, and falls back to the original CPU
path if VRAM is insufficient. On the checked RTX 3090, frozen-pose W3 and W5
runs improved from 232.45/190.16 s to 38.39/33.59 s, with identical predictions,
complete rankings, scores and confidence features. These are two controlled
recording checks, not a universal runtime or independent accuracy estimate.
See [execution checks and scope](info/EDITOR_SPEED.md).

## Input data and export annotations

Open **`demo/03_annotate_data.ipynb`**, set `INPUT_FILE`, choose `INPUT_TYPE`
and set `OUTPUT_DIR`, then run the notebook. It writes the initial annotation
CSV and opens the local manual editor, including ratio and behavior.
The same workflow can be embedded directly:

```python
from better_crf import run_annotation

run = run_annotation("query.npz", "outputs/review", file_type="auto",
                     display_activity="recording.h5")  # display source is optional
print(run.csv, run.url, run.editor_html)
# After manual edits:
run.save()
viewer = run.export_html()  # Also saves CSV/JSON/Query of this same revision.
print(viewer)               # Independent offline 3D + ROI activity + behavior.
# When finished: run.close()
```

Outputs are `annotations.csv`, `annotations.json`, `annotations.query.npz`,
`annotation_editor.html` and `annotation_run.json`. The website's Save button
updates the same annotation files. The HTML file opens the local website;
keep the notebook kernel running. Repeating the workflow restores saved
constraints after checking the input, model and fixed pose.
Both file prediction and saved editor runs also export `preprocessing.json`,
`preprocessing_geometry.npz` (source, aligned and reference coordinates),
and `preprocessed.query.npz`. Geometry is normalized only at initialization;
manual identity edits retain the same coordinates. Use a new output folder
when switching preprocessing policy; existing sessions remain protected.

The final notebook save cell additionally writes `annotations_viewer.html`.
This independent offline snapshot embeds Plotly, the fixed 3D cloud,
current annotations, full-precision activity and behavior. Select a point
or search by native ROI/identity to view its trace, switch ratio channels,
show ΔR/R₀, smooth finite runs, and export the selected trace CSV.
It works after the kernel/server is closed. Further identity edits and
inference use the running editor; export again to update the snapshot.

## Core notebooks

| Notebook | Content |
|---|---|
| `demo/01_core_performance.ipynb` | Saved held-out Top1/Top2/Top5, per-animal results, controlled factor ablations, and a runnable synthetic integration check |
| `demo/02_learned_priors.ipynb` | Interactive 3D atlas, predictive position variation, geometric pair priors and activity priors |
| `demo/03_annotate_data.ipynb` | Input file/type, automatic CSV export, local annotation website, ratio/behavior and saved review files |
| `demo/data_transfomation.ipynb` | Configurable W2 activity/W3 explorer conversion to portable NPZ/H5, with source metadata |

The latest saved held-out experiment scored **300/377 Top1 (79.58%)** and
**94.43% Top5** across five animals, with six given anchors per animal excluded
from scoring. These animals were held out from the experiment's training-only
priors. The bundled deployment atlas uses the full 116-animal fit; it has no
new independent test here. The notebooks keep these scopes separate.
No confidence calibration is shipped after the refit.
These saved accuracy figures precede the shared automatic scale-normalization
change and have not been remeasured for that preprocessing policy.

Full default inference includes several structured optimization stages and
can take minutes on large clouds. Selective scores are diagnostic margins,
not CRF posteriors or guarantees of identification accuracy.

## Layout

```text
src/better_crf/        Python API, inference kernels, editor
  _model/             Current config and fitted prior matrices
demo/                 Two core checks and the data annotation entry notebook
info/                 Input/output and editor interface protocol
```

See [the interface protocol](info/INTERFACE_PROTOCOL.md) for schemas and
coordinate conventions. The selected pairwise pipeline is self-contained.
Experimental higher-order branches require external training observation
banks; those recordings are intentionally outside this deployment package.


The live editor and independent HTML also include a source-linked Chinese
knowledge note for every bundled neuronal identity (at most 50 Unicode
characters). Inspect the current identity or a Top5 candidate without
changing the annotation. Type/function descriptions are class-level;
upstream/downstream partners are cell-specific top-two chemical connections
from the adult hermaphrodite Cook2019 matrix corrected July2020. Connection
weights measure EM-section extent, not synapse count, functional coupling
or excitatory/inhibitory sign. Unknown functions remain explicitly unknown.
See [knowledge provenance](info/NEURON_KNOWLEDGE.md).
