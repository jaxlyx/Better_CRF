# Better CRF

A portable **C. elegans head-neuron identity model**: geometry, locomotion
coupling, within-animal activity relationships, and a local manual annotation
editor. Model **2.1**, deployment package **2.1.1**.

本仓库仅保留推理核心、当前最优参数、拟合先验、交互界面、接口协议、两个核心检验 Notebook 和一个数据标注入口。
原始成像、活动记录、个人标注、训练观测库及历史实验输出均不随包发布。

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

```python
frame, result = model.predict_file("query.npz", "outputs/annotations")
tuned_model = model.with_config(activity_unary=0.25)
```

## Command line and manual editor

```bash
better-crf query.npz --output outputs/annotations
better-crf query.npz --output outputs/annotations --config overrides.json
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
# After manual edits: run.save()
# When finished: run.close()
```

Outputs are `annotations.csv`, `annotations.json`, `annotations.query.npz`,
`annotation_editor.html` and `annotation_run.json`. The website's Save button
updates the same annotation files. The HTML file opens the local website;
keep the notebook kernel running. Repeating the workflow restores saved
constraints after checking the input, model and fixed pose.

## Core notebooks

| Notebook | Content |
|---|---|
| `demo/01_core_performance.ipynb` | Saved held-out Top1/Top2/Top5, per-animal results, controlled factor ablations, and a runnable synthetic integration check |
| `demo/02_learned_priors.ipynb` | Interactive 3D atlas, predictive position variation, geometric pair priors and activity priors |
| `demo/03_annotate_data.ipynb` | Input file/type, automatic CSV export, local annotation website, ratio/behavior and saved review files |

The latest saved held-out experiment scored **300/377 Top1 (79.58%)** and
**94.43% Top5** across five animals, with six given anchors per animal excluded
from scoring. These animals were held out from the experiment's training-only
priors. The bundled deployment atlas uses the full 116-animal fit; it has no
new independent test here. The notebooks keep these scopes separate.
No confidence calibration is shipped after the refit.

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
