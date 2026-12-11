"""Label-free inference contract and portable HDF5/NPZ/CSV/JSON adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

UNKNOWN = "__unassigned__"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                              default=lambda x: x.item() if isinstance(x, np.generic)
                              else x.tolist() if isinstance(x, np.ndarray) else str(x)) + "\n",
                    encoding="utf-8")


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def arrays(path):
    """Read an NPZ or its lossless, checksummed deployment parts."""
    path = Path(path)
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    manifest = read_json(path.with_name(path.name + ".parts.json"))
    if manifest.get("format") != "better_crf_npz_parts_v1":
        raise ValueError("Unsupported resource parts manifest.")
    names = manifest.get("parts")
    if not isinstance(names, list) or not names or names != [
            path.name + f".part{i:03d}" for i in range(len(names))]:
        raise ValueError("Invalid or noncontiguous resource parts.")
    payload = b"".join((path.parent / name).read_bytes() for name in names)
    if len(payload) != manifest.get("bytes") or (
            hashlib.sha256(payload).hexdigest() != manifest.get("sha256")):
        raise ValueError("Resource parts checksum mismatch: " + path.name)
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def default_resource_folder(root=None):
    """Installed resources; independent of the current working directory."""
    return Path(__file__).resolve().parent / "_model"


def load_resource(folder=None):
    from .advanced.engine import load
    return load(default_resource_folder() if folder is None else folder)


@dataclass
class Query:
    xyz: np.ndarray
    roi_id: np.ndarray | None = None
    anchors: dict[int, str] = field(default_factory=dict)
    activity: np.ndarray | None = None
    time: np.ndarray | None = None
    velocity: np.ndarray | None = None
    volume_id: np.ndarray | None = None
    condition: str = "unknown"
    coordinate_frame: str = "AP_DV_LR"
    coordinate_unit: str = "um"
    metadata: dict = field(default_factory=dict)

    def validate(self):
        self.xyz = np.asarray(self.xyz, dtype=float)
        n = len(self.xyz)
        if self.xyz.shape != (n, 3) or n < 2 or not np.isfinite(self.xyz).all():
            raise ValueError("xyz must be finite N x 3 with at least two ROI.")
        if self.coordinate_unit not in {"um", "empirical_um_like_not_physical_calibration"}:
            raise ValueError("Convert pixels to physical units explicitly before inference.")
        if self.coordinate_frame not in {"AP_DV_LR", "native"}:
            raise ValueError("coordinate_frame must be AP_DV_LR or native.")
        self.roi_id = np.arange(n) if self.roi_id is None else np.asarray(self.roi_id)
        if self.roi_id.shape != (n,) or len(set(map(str, self.roi_id))) != n:
            raise ValueError("ROI ids must be unique and preserve the source row order.")
        if self.roi_id.dtype.kind in "OS":
            self.roi_id = self.roi_id.astype(str)
        known={}
        for key,value in self.anchors.items():
            row=int(key)
            if isinstance(key,(bool,np.bool_)) or (isinstance(key,(float,np.floating)) and key!=row):
                raise ValueError('Anchor rows must be exact integers.')
            if row in known:raise ValueError('Multiple anchor keys refer to the same row.')
            known[row]=str(value)
        self.anchors=known
        if any(i < 0 or i >= n for i in self.anchors):
            raise ValueError("Invalid anchor row.")
        if len(set(self.anchors.values())) != len(self.anchors):
            raise ValueError("Anchors cannot repeat an identity.")
        if self.activity is not None:
            self.activity = np.asarray(self.activity, dtype=float)
            if self.activity.ndim != 2 or self.activity.shape[0] != n:
                raise ValueError("activity must be N x T, already joined by native ROI ids.")
            t = self.activity.shape[1]
            for name in ["time", "velocity", "volume_id"]:
                value = getattr(self, name)
                if value is not None:
                    value = np.asarray(value)
                    if value.shape != (t,):
                        raise ValueError(f"{name} must share the activity T axis.")
                    setattr(self, name, value)
            if self.time is not None and (not np.isfinite(self.time).all()
                                         or np.any(np.diff(self.time) <= 0)):
                raise ValueError("time must be finite, strictly increasing seconds.")
        elif self.velocity is not None:
            raise ValueError("velocity without activity is not an identity feature.")
        return self


def save_query(path, query):
    q = query.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = dict(xyz=q.xyz, roi_id=q.roi_id,
             anchor_rows=np.asarray(list(q.anchors), int),
             anchor_names=np.asarray(list(q.anchors.values()), str),
             condition=np.asarray(q.condition), coordinate_frame=np.asarray(q.coordinate_frame),
             coordinate_unit=np.asarray(q.coordinate_unit),
             metadata_json=np.asarray(json.dumps(q.metadata, ensure_ascii=False)))
    for name in ["activity", "time", "velocity", "volume_id"]:
        if getattr(q, name) is not None:
            a[name] = getattr(q, name)
    np.savez_compressed(path, **a)


def load_query(path, *, file_type="auto", anchors=None, activity_file=None,
               coordinate_frame=None, coordinate_unit=None):
    """No adapter reads a truth/name column. Anchors are explicit, separate inputs."""
    path = Path(path)
    kind = path.suffix.lower().lstrip(".") if file_type == "auto" else file_type.lower()
    if kind == "npz":
        a = arrays(path)
    elif kind in {"csv", "tsv"}:
        frame = pd.read_csv(path, sep="\t" if kind == "tsv" else ",",dtype={'roi_id':str})
        if not {"AP", "DV", "LR"} <= set(frame):
            raise ValueError("CSV/TSV needs AP,DV,LR and optional roi_id columns.")
        a = dict(xyz=frame[["AP", "DV", "LR"]].to_numpy(),
                 roi_id=frame.roi_id.to_numpy() if "roi_id" in frame else np.arange(len(frame)))
    elif kind == "json":
        a = read_json(path)
    elif kind in {"h5", "hdf5"}:
        with h5py.File(path) as h:
            if "xyz" not in h:
                raise ValueError("Query H5 needs /xyz; public Session-H5 needs an explicit ROI bridge.")
            a = {key: h[key][:] for key in
                 ["xyz", "roi_id", "anchor_rows", "anchor_names", "activity", "time", "velocity", "volume_id"]
                 if key in h}
            a.update({k: h.attrs[k] for k in ["condition", "coordinate_frame", "coordinate_unit"]
                      if k in h.attrs})
            if "metadata_json" in h:
                a["metadata_json"] = h["metadata_json"][()]
            elif "metadata_json" in h.attrs:
                a["metadata_json"] = h.attrs["metadata_json"]
            for k, v in list(a.items()):
                if isinstance(v, np.ndarray) and v.dtype.kind in "OS":
                    a[k] = v.astype(str)
                elif isinstance(v, (bytes, np.bytes_)):
                    a[k] = v.decode("utf-8")
    else:
        raise ValueError("Supported formats: NPZ, H5/HDF5, CSV/TSV, JSON.")
    known = (dict(zip(a.get("anchor_rows", []), a.get("anchor_names", []).astype(str)))
             if isinstance(a.get("anchor_names"), np.ndarray)
             else dict(zip(a.get("anchor_rows", []), a.get("anchor_names", []))))
    known.update({k: str(v) for k, v in a.get("anchors", {}).items()})
    if anchors is not None:
        known = {k: str(v) for k, v in anchors.items()}
    if activity_file is not None:
        extra = arrays(activity_file)
        if "roi_id" not in extra or "activity" not in extra:
            raise ValueError("Activity sidecar needs roi_id and activity.")
        lookup = {str(v): i for i, v in enumerate(extra["roi_id"])}
        ids = a.get("roi_id", np.arange(len(a["xyz"])))
        if len(lookup) != len(extra["roi_id"]):
            raise ValueError("Duplicate sidecar ROI ids.")
        activity = np.full((len(ids), extra["activity"].shape[1]), np.nan)
        for i, value in enumerate(ids):
            if str(value) in lookup:
                activity[i] = extra["activity"][lookup[str(value)]]
        a["activity"] = activity
        for key in ["time", "velocity", "volume_id"]:
            if key in extra:
                a[key] = extra[key]
    return Query(np.asarray(a["xyz"]), a.get("roi_id"), known,
                 a.get("activity"), a.get("time"), a.get("velocity"), a.get("volume_id"),
                 str(a.get("condition", "unknown")),
                 coordinate_frame or str(a.get("coordinate_frame", "AP_DV_LR")),
                 coordinate_unit or str(a.get("coordinate_unit", "um")),
                 json.loads(str(a.get("metadata_json", "{}")))).validate()


def align_anchors(xyz, anchors, geometry):
    """Rigid orthogonal fit, no scaling, no unknown identity labels."""
    labels = list(geometry["labels"].astype(str))
    if len(anchors) < 4:
        raise ValueError("Native-frame inference needs at least four noncoplanar declared anchors.")
    rows = np.asarray(sorted(anchors))
    x = np.asarray(xyz)[rows]
    y = np.asarray([geometry["mean"][labels.index(anchors[i])] for i in rows])
    xc, yc = x.mean(0), y.mean(0)
    if min(np.linalg.matrix_rank(x-xc), np.linalg.matrix_rank(y-yc)) < 3:
        raise ValueError("Anchors are coplanar/degenerate.")
    u, _, vt = np.linalg.svd((x-xc).T @ (y-yc))
    matrix = u @ vt
    offset = yc-xc@matrix
    return xyz@matrix+offset, dict(matrix=matrix, offset=offset,
                                  determinant=np.linalg.det(matrix),
                                  rms_um=np.sqrt(np.mean((x@matrix+offset-y)**2)))
