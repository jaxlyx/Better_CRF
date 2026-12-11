"""Convert the 2026-11-22 free-moving recordings to Better_CRF artifacts.

The two source files have different contracts:

* W2 is a dual-channel activity H5.  It has behavior intervals but no
  point-cloud coordinates or native ROI identifiers, so the conversion writes
  an activity sidecar only.
* W3 is a self-contained explorer HTML.  It contains the displayed point cloud,
  the causal activity traces, and behavior intervals, so it can be exported as
  a complete exploratory Query-NPZ/Query-H5.

The module intentionally keeps provenance and coordinate limitations in
``metadata_json``.  It does not invent W2 coordinates or physical calibration
for the W3 HTML cloud.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np


def sha256(path: Path) -> str:
    """Return a file checksum without loading the whole file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__} as JSON")


def _json_text(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def parse_html_data(path: Path) -> dict[str, Any]:
    """Extract the JSON object assigned to ``const DATA`` from an explorer."""
    text = Path(path).read_text(encoding="utf-8")
    matches = list(re.finditer(r"\bconst\s+DATA\s*=\s*", text))
    if len(matches) != 1:
        raise ValueError(f"Expected one `const DATA =` block in {path}, found {len(matches)}.")
    payload = text[matches[0].end():].lstrip()
    decoder = json.JSONDecoder()
    data, used = decoder.raw_decode(payload)
    if not isinstance(data, dict):
        raise ValueError("The HTML DATA payload is not a JSON object.")
    if not text[matches[0].end() + used:].lstrip().startswith(";"):
        raise ValueError("The HTML DATA block is not terminated by a semicolon.")
    return data


def _read_interval_group(handle: h5py.File, group_name: str) -> dict[str, list[list[int]]]:
    output: dict[str, list[list[int]]] = {}
    if group_name not in handle:
        return output
    for name, dataset in handle[group_name].items():
        rows = np.asarray(dataset[()])
        if rows.size == 0:
            output[str(name)] = []
            continue
        if rows.ndim == 1:
            if rows.shape[0] < 2:
                raise ValueError(f"{group_name}/{name} does not contain start and duration.")
            rows = rows.reshape(1, -1)
        if rows.ndim != 2 or rows.shape[1] < 2:
            raise ValueError(f"{group_name}/{name} has invalid interval shape {rows.shape}.")
        output[str(name)] = [
            [int(row[0]), int(row[1])] for row in rows if int(row[1]) > 0
        ]
    return output


def _normalise_intervals(
    events: Mapping[str, list[list[int]]],
) -> dict[str, list[list[int]]]:
    return {
        str(name): [[int(start), int(duration)] for start, duration in intervals]
        for name, intervals in events.items()
    }


def _label_and_velocity(
    n_frames: int,
    behavior_events: Mapping[str, list[list[int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build labels and signed velocity from explicit event names.

    Only reversal, forward and pause have a direction interpretation.  Turns
    remain labeled behavior but contribute NaN velocity, so the activity model
    does not mistake a turn for a sustained locomotion direction.
    """
    labels = np.full(n_frames, "unknown", dtype="<U32")
    velocity = np.full(n_frames, np.nan, dtype=float)
    priority = {
        "reversal": 0,
        "forward": 1,
        "pause": 2,
        "omegaturn": 3,
        "pushback": 4,
        "circle": 5,
        "turn": 6,
    }
    ordered = sorted(
        ((str(name), intervals) for name, intervals in behavior_events.items()),
        key=lambda item: priority.get(item[0].lower(), 100),
    )
    for name, intervals in ordered:
        lowered = name.lower()
        if lowered == "reversal":
            signed = -1.0
        elif lowered == "forward":
            signed = 1.0
        elif lowered == "pause":
            signed = 0.0
        else:
            signed = np.nan
        for start, duration in intervals:
            first = max(0, int(start))
            last = min(n_frames, first + max(0, int(duration)))
            if last <= first:
                continue
            free = labels[first:last] == "unknown"
            labels[first:last][free] = name
            if np.isfinite(signed):
                velocity[first:last][free] = signed
    return labels, velocity


def _time_axis(n_frames: int, vps: float) -> np.ndarray:
    if not np.isfinite(vps) or vps <= 0:
        raise ValueError(f"vps must be positive, got {vps!r}")
    return np.arange(n_frames, dtype=float) / float(vps)


def _write_string_dataset(handle: h5py.File, name: str, value: Any) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    array = np.asarray(value)
    if array.ndim == 0:
        handle.create_dataset(name, data=str(array.item()), dtype=dtype)
    else:
        # h5py's UTF-8 variable-length writer accepts Python string objects,
        # not NumPy's fixed-width Unicode dtype.
        strings = np.asarray([str(item) for item in array.flat], dtype=object).reshape(array.shape)
        handle.create_dataset(name, data=strings, dtype=dtype)


def write_h5(path: Path, arrays: Mapping[str, Any], attrs: Mapping[str, Any]) -> Path:
    """Write portable H5 datasets with UTF-8 strings and scalar metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for name, value in arrays.items():
            array = np.asarray(value)
            if array.dtype.kind in "UOS":
                _write_string_dataset(handle, name, array)
            else:
                handle.create_dataset(name, data=array)
        for name, value in attrs.items():
            if isinstance(value, (dict, list, tuple)):
                value = _json_text(value)
            handle.attrs[name] = str(value) if isinstance(value, Path) else value
    return path


def _write_npz(path: Path, arrays: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def _metadata_array(metadata: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(_json_text(metadata))


def _source_metadata(path: Path, *, source_kind: str) -> dict[str, Any]:
    path = Path(path).resolve()
    return {
        "source_file": str(path),
        "source_sha256": sha256(path),
        "source_kind": source_kind,
        "conversion_module": "Better_CRF/demo/data_transformation.py",
        "conversion_date": "2026-11-23",
    }


def load_reference_geometry(reference_path: Path | None = None) -> np.ndarray:
    """Load the bundled training mean cloud used for scale calibration."""
    if reference_path is None:
        reference_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "better_crf"
            / "_model"
            / "geometry"
            / "position_priors.npz"
        )
    reference_path = Path(reference_path)
    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference geometry is missing: {reference_path}")
    with np.load(reference_path, allow_pickle=False) as archive:
        if "position_mean" not in archive:
            raise ValueError(f"Reference geometry has no position_mean: {reference_path}")
        reference = np.asarray(archive["position_mean"], dtype=float)
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError(f"Reference geometry must be finite N x 3, got {reference.shape}.")
    return reference


def estimate_isotropic_scale(
    xyz: np.ndarray,
    reference_xyz: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Estimate one global scale from centered RMS radii.

    The model's registration is rigid and deliberately does not fit scale.
    An isotropic scale is therefore estimated before registration.  Centering
    removes the arbitrary image-origin translation; no neuron labels are used.
    """
    source = np.asarray(xyz, dtype=float)
    reference = np.asarray(reference_xyz, dtype=float)
    if source.ndim != 2 or source.shape[1] != 3 or not np.isfinite(source).all():
        raise ValueError(f"Source geometry must be finite N x 3, got {source.shape}.")
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError(f"Reference geometry must be finite N x 3, got {reference.shape}.")
    source_centered = source - source.mean(axis=0)
    reference_centered = reference - reference.mean(axis=0)
    source_rms = float(np.sqrt(np.mean(np.sum(source_centered ** 2, axis=1))))
    reference_rms = float(np.sqrt(np.mean(np.sum(reference_centered ** 2, axis=1))))
    if source_rms <= 0 or reference_rms <= 0:
        raise ValueError("Cannot estimate scale from a degenerate point cloud.")
    factor = reference_rms / source_rms
    return factor, {
        "source_rms_radius": source_rms,
        "reference_rms_radius": reference_rms,
        "scale_factor": float(factor),
    }


def convert_w2_activity(
    input_path: Path,
    output_dir: Path,
    *,
    vps: float | None = None,
    warmup_frames: int | None = None,
) -> dict[str, Any]:
    """Convert W2 dual-channel H5 to activity NPZ/H5 sidecars."""
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir)
    with h5py.File(input_path, "r") as handle:
        if "activity" not in handle:
            raise ValueError(f"{input_path} has no /activity dataset.")
        source_activity = np.asarray(handle["activity"][:], dtype=float)
        if source_activity.ndim != 3 or source_activity.shape[0] != 2:
            raise ValueError(
                f"W2 /activity must have shape (2, N, T), got {source_activity.shape}."
            )
        behavior_events = _read_interval_group(handle, "behavior")
        stimulus_events = _read_interval_group(handle, "stimulus")

    signal_slim_root = Path(r"E:\LYXbase\wormdata\signal_slim")
    if not signal_slim_root.is_dir():
        raise FileNotFoundError(f"signal_slim source directory is missing: {signal_slim_root}")
    import sys

    if str(signal_slim_root) not in sys.path:
        sys.path.insert(0, str(signal_slim_root))
    from src_online.pipeline import run_online

    processed, dff_causal, kept, actual_vps, _ = run_online(
        str(input_path), vps=vps, warmup_frames=warmup_frames
    )
    kept = np.asarray(kept, dtype=int)
    reference = source_activity[0, kept]
    calcium = source_activity[1, kept]
    labels, velocity = _label_and_velocity(source_activity.shape[2], behavior_events)
    time = _time_axis(source_activity.shape[2], actual_vps)
    roi_id = np.asarray([str(int(index)) for index in kept])

    metadata = {
        **_source_metadata(input_path, source_kind="dual_channel_activity_h5"),
        "condition": "free_moving",
        "activity_signal": "dff_causal",
        "activity_processing": "signal_slim.src_online.pipeline.run_online",
        "processing_warmup_frames": int(warmup_frames if warmup_frames is not None else 1000),
        "vps": float(actual_vps),
        "time_source": "derived from vps; source H5 has no verified acquisition clock",
        "roi_id_source": "original /activity row indices; no anatomical identity mapping",
        "behavior_events": _normalise_intervals(behavior_events),
        "stimulus_intervals": _normalise_intervals(stimulus_events),
        "velocity_source": "reversal=-1, forward=+1, pause=0; other frames NaN",
        "coordinate_status": "missing: W2 source contains no /xyz and no ROI-to-point-cloud bridge",
    }
    arrays = {
        "roi_id": roi_id,
        "activity": np.asarray(dff_causal, dtype=np.float32),
        "smooth": np.asarray(processed, dtype=np.float32),
        "reference": np.asarray(reference, dtype=np.float32),
        "calcium": np.asarray(calcium, dtype=np.float32),
        "time": time,
        "velocity": velocity,
        "volume_id": np.arange(source_activity.shape[2], dtype=np.int64),
        "behavior": labels,
        "metadata_json": _metadata_array(metadata),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = _write_npz(output_dir / "w2_20261122_activity.npz", arrays)
    h5_path = write_h5(
        output_dir / "w2_20261122_activity.h5",
        arrays,
        {
            "condition": "free_moving",
            "activity_signal": "dff_causal",
            "coordinate_status": metadata["coordinate_status"],
            "metadata_json": _json_text(metadata),
        },
    )
    return {
        "source": str(input_path),
        "npz": str(npz_path),
        "h5": str(h5_path),
        "n_source_roi": int(source_activity.shape[1]),
        "n_kept_roi": int(len(kept)),
        "frames": int(source_activity.shape[2]),
        "vps": float(actual_vps),
        "behavior_events": metadata["behavior_events"],
        "coordinate_status": metadata["coordinate_status"],
    }


def _html_signal_matrix(
    mapping: Mapping[str, Any],
    n_rows: int,
    n_frames: int,
) -> np.ndarray:
    matrix = np.full((n_rows, n_frames), np.nan, dtype=float)
    for key, values in mapping.items():
        row = int(key)
        if not 0 <= row < n_rows:
            raise ValueError(f"HTML signal row {row} is outside 0..{n_rows - 1}.")
        values = np.asarray(values, dtype=float)
        if values.shape != (n_frames,):
            raise ValueError(
                f"HTML signal row {row} has shape {values.shape}, expected {(n_frames,)}."
            )
        matrix[row] = values
    return matrix


def convert_w3_html(
    input_path: Path,
    output_dir: Path,
    *,
    scale_coordinates: bool = True,
    reference_geometry: Path | None = None,
) -> dict[str, Any]:
    """Convert a W3 explorer HTML to a scale-corrected Query-NPZ/Query-H5."""
    input_path = Path(input_path).resolve()
    data = parse_html_data(input_path)
    meta = data.get("meta", {})
    xyz = np.column_stack(
        [
            np.asarray(data.get("x"), dtype=float),
            np.asarray(data.get("y"), dtype=float),
            np.asarray(data.get("z"), dtype=float),
        ]
    )
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError(f"HTML point cloud must be finite N x 3, got {xyz.shape}.")
    raw_xyz = xyz.copy()
    scale_details = {
        "scale_applied": False,
        "scale_method": "none",
    }
    if scale_coordinates:
        reference_xyz = load_reference_geometry(reference_geometry)
        factor, details = estimate_isotropic_scale(raw_xyz, reference_xyz)
        source_centroid = raw_xyz.mean(axis=0)
        xyz = (raw_xyz - source_centroid) * factor + source_centroid
        scale_details = {
            "scale_applied": True,
            "scale_method": "centered_rms_radius_to_bundled_training_mean",
            "scale_center": source_centroid.tolist(),
            **details,
        }
    n_rows = len(xyz)
    n_frames = int(meta.get("T", 0))
    if n_frames < 2:
        raw_lengths = [len(values) for values in data.get("raw", {}).values()]
        n_frames = max(raw_lengths, default=0)
    if n_frames < 2:
        raise ValueError("HTML contains fewer than two activity frames.")
    activity = _html_signal_matrix(data.get("raw", {}), n_rows, n_frames)
    smooth = _html_signal_matrix(data.get("smooth", {}), n_rows, n_frames)
    behavior_events = {
        str(event["name"]): [
            [int(start), int(duration)] for start, duration in event.get("intervals", [])
        ]
        for event in data.get("behavior", [])
    }
    stimulus_events = {
        str(event["name"]): [
            [int(start), int(duration)] for start, duration in event.get("intervals", [])
        ]
        for event in data.get("stimulus", [])
    }
    labels, velocity = _label_and_velocity(n_frames, behavior_events)
    vps = float(meta.get("vps", 5.0))
    roi_id = np.asarray([str(index) for index in range(n_rows)])
    volume_id = np.arange(n_frames, dtype=np.int64)
    metadata = {
        **_source_metadata(input_path, source_kind="self_contained_activity_explorer_html"),
        "name": meta.get("name", input_path.stem),
        "condition": "free_moving",
        "activity_signal": "dff_causal",
        "smooth_signal": "processed_online",
        "vps": vps,
        "time_source": "derived from HTML meta.vps; HTML has no verified acquisition clock",
        "roi_id_source": "HTML display row index; native ROI identity is not verified",
        "behavior_events": _normalise_intervals(behavior_events),
        "stimulus_intervals": _normalise_intervals(stimulus_events),
        "coordinate_frame": "native",
        "coordinate_unit": "empirical_um_like_not_physical_calibration",
        "coordinate_status": (
            "point cloud isotropically rescaled to the bundled training spread; HTML "
            "still does not declare AP/DV/LR orientation, ROI identity, or physical calibration"
        ),
        **scale_details,
        "html_meta": meta,
    }
    arrays = {
        "xyz": xyz,
        "xyz_raw": raw_xyz,
        "roi_id": roi_id,
        "anchor_rows": np.asarray([], dtype=np.int64),
        "anchor_names": np.asarray([], dtype="<U1"),
        "activity": np.asarray(activity, dtype=np.float32),
        "smooth": np.asarray(smooth, dtype=np.float32),
        "time": _time_axis(n_frames, vps),
        "velocity": velocity,
        "volume_id": volume_id,
        "behavior": labels,
        "condition": np.asarray("free_moving"),
        "coordinate_frame": np.asarray("native"),
        "coordinate_unit": np.asarray("empirical_um_like_not_physical_calibration"),
        "metadata_json": _metadata_array(metadata),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = _write_npz(output_dir / "w3_20261122_query.npz", arrays)
    h5_path = write_h5(
        output_dir / "w3_20261122_query.h5",
        {
            key: value
            for key, value in arrays.items()
            if key not in {"condition", "coordinate_frame", "coordinate_unit"}
        },
        {
            "condition": "free_moving",
            "coordinate_frame": "native",
            "coordinate_unit": "empirical_um_like_not_physical_calibration",
            "metadata_json": _json_text(metadata),
        },
    )
    return {
        "source": str(input_path),
        "npz": str(npz_path),
        "h5": str(h5_path),
        "n_roi": int(n_rows),
        "frames": int(n_frames),
        "vps": vps,
        "behavior_events": metadata["behavior_events"],
        "scale_applied": bool(scale_details["scale_applied"]),
        "scale_method": scale_details["scale_method"],
        "scale_factor": float(scale_details.get("scale_factor", 1.0)),
        "source_rms_radius": float(scale_details.get("source_rms_radius", np.nan)),
        "reference_rms_radius": float(scale_details.get("reference_rms_radius", np.nan)),
        "coordinate_status": metadata["coordinate_status"],
    }


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def validate_artifact(path: Path, *, kind: str) -> dict[str, Any]:
    """Check the dimensions and required fields of an exported artifact."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        arrays = _read_npz(path)
    elif path.suffix.lower() in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as handle:
            arrays = {
                key: (handle[key][()] if handle[key].shape == () else handle[key][:])
                for key in handle.keys()
                if key != "metadata_json"
            }
    else:
        raise ValueError(f"Unsupported artifact suffix: {path.suffix}")
    required = {"roi_id", "activity", "time", "velocity", "volume_id", "behavior"}
    if kind == "query":
        required |= {"xyz", "anchor_rows", "anchor_names"}
        xyz = np.asarray(arrays["xyz"])
        if xyz.shape != (len(xyz), 3) or not np.isfinite(xyz).all():
            raise ValueError(f"{path.name}: xyz is not finite N x 3.")
    missing = sorted(required - set(arrays))
    if missing:
        raise ValueError(f"{path.name}: missing required fields {missing}.")
    activity = np.asarray(arrays["activity"])
    if activity.ndim != 2:
        raise ValueError(f"{path.name}: activity must be N x T, got {activity.shape}.")
    n, t = activity.shape
    for key in ("time", "velocity", "volume_id", "behavior"):
        if np.asarray(arrays[key]).shape != (t,):
            raise ValueError(f"{path.name}: {key} does not match activity T={t}.")
    if np.asarray(arrays["roi_id"]).shape != (n,):
        raise ValueError(f"{path.name}: roi_id does not match activity N={n}.")
    return {
        "path": str(path),
        "kind": kind,
        "fields": sorted(arrays),
        "shape_activity": [int(n), int(t)],
        "n_roi": int(n),
        "frames": int(t),
        "finite_activity_fraction": float(np.isfinite(activity).mean()),
    }


def write_manifest(
    path: Path,
    *,
    w2_summary: Mapping[str, Any],
    w3_summary: Mapping[str, Any],
    validations: list[Mapping[str, Any]],
) -> Path:
    payload = {
        "manifest_version": "data_transformation_v1",
        "created": "2026-11-23",
        "w2": dict(w2_summary),
        "w3": dict(w3_summary),
        "validations": [dict(item) for item in validations],
        "limitations": [
            "W2 has no coordinates or ROI bridge and is therefore an activity sidecar.",
            "W3 HTML row IDs are display indices, not verified native ROI IDs.",
            "W3 coordinates are isotropically rescaled to the bundled training spread, but AP/DV/LR orientation, ROI identity, and physical calibration remain unverified.",
            "Time is derived from vps because neither source supplies a verified acquisition clock.",
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
                    encoding="utf-8")
    return path
