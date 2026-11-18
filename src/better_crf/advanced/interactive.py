"""Fixed-pose CRF 2.1 sessions with transactional manual hard constraints.

Pose anchors are kept separately from manual identity constraints. After the
initial native-to-atlas registration, every edit uses the same aligned XYZ.
Only label-free Query fields and explicitly supplied anchors reach the solver.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import threading
import time
import uuid

import numpy as np
import pandas as pd

from ..data import load_query, read_json, write_json, save_query, sha256
from .engine import Config21, load, solve, feature_inputs
from .progress import InferenceProgress
from ..fingerprints import query_fingerprint, array_fingerprint
from ..fingerprints import model_signature


class ConstraintError(ValueError):
    """Invalid or conflicting manual annotation; the prior state is retained."""


def row_index(value):
    if isinstance(value, (bool, np.bool_)):
        raise ConstraintError("ROI row must be an integer, not a boolean.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    # JSON object keys in saved sessions are canonical nonnegative integers.
    if isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value):
        return int(value)
    raise ConstraintError("ROI row must be an exact nonnegative integer.")


class ConstraintBook:
    def __init__(self, identities, n_rows, pose_anchors=None):
        self.identities = tuple(map(str, identities))
        self.identity_set = set(self.identities)
        self.n_rows = int(n_rows)
        self.pose_anchors = self._normalise(pose_anchors or {})
        self.manual = {}

    def _normalise(self, values):
        if not isinstance(values, dict):
            raise ConstraintError("Constraints must be a row-to-identity object.")
        normalised = {}
        owners = {}
        for key, identity in values.items():
            row = row_index(key)
            if not 0 <= row < self.n_rows:
                raise ConstraintError(f"ROI row is outside the query: {row}")
            if row in normalised:
                raise ConstraintError(f"More than one key refers to ROI row {row}.")
            if not isinstance(identity, str) or identity not in self.identity_set:
                raise ConstraintError(f"Unknown named identity: {identity}")
            if identity in owners:
                raise ConstraintError(
                    f"Identity {identity} is already fixed at ROI row {owners[identity]}."
                )
            normalised[row] = identity
            owners[identity] = row
        return normalised

    def proposed(self, values):
        """Return a fully validated replacement; do not mutate live constraints."""
        manual = self._normalise(values)
        for row, identity in self.pose_anchors.items():
            if row in manual:
                if manual[row] != identity:
                    raise ConstraintError(f"ROI row {row} is a pose anchor fixed as {identity}.")
                del manual[row]
        self._normalise({**self.pose_anchors, **manual})
        return manual

    def combined(self, manual=None):
        return {**self.pose_anchors, **(self.manual if manual is None else manual)}

    def add(self, row, identity):
        row = row_index(row)
        proposal = self.proposed({**self.manual, row: identity})
        changed = proposal != self.manual
        self.manual = proposal
        return changed

    def remove(self, row):
        row = row_index(row)
        if not 0 <= row < self.n_rows:
            raise ConstraintError(f"ROI row is outside the query: {row}")
        if row in self.pose_anchors:
            raise ConstraintError(f"Pose anchor at ROI row {row} cannot be removed.")
        proposal = dict(self.manual)
        proposal.pop(row, None)
        changed = proposal != self.manual
        self.manual = proposal
        return changed

    def replace(self, values):
        proposal = self.proposed(values)
        self.manual = proposal


def _normalised_json(value):
    return json.loads(json.dumps(value, default=lambda x: x.tolist()
                                 if isinstance(x, np.ndarray) else x.item()))


def relative_candidate_support(fields, labels, owners, row):
    """Softmax over the whole non-hard-locked domain, including unassigned.

    Other ROIs retain their current identities in the pairwise conditional
    fields. This does not marginalize capacity-constrained reallocations and
    is not a calibrated probability of biological correctness.
    """
    values = np.asarray(fields, float)
    available = np.array([name == "__unassigned__" or name not in owners
                          or owners[name] == row for name in labels], bool)
    available &= np.isfinite(values)
    result = np.full(len(labels), np.nan)
    if available.any():
        weights = np.exp(values[available] - values[available].max())
        result[available] = weights / weights.sum()
    return result


class InteractiveSession:
    """Serialize edits, cache observed activity, and atomically commit inference."""

    def __init__(self, input_file, resource_folder, output_folder, *,
                 file_type="auto", anchors=None, activity_file=None, config=None,
                 coordinate_frame=None, registration="auto"):
        self._mutex = threading.RLock()
        self._progress = InferenceProgress()
        self.input_file = Path(input_file).resolve()
        self.resource_folder = Path(resource_folder).resolve()
        self.output_folder = Path(output_folder).resolve()
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.registration = registration
        if registration not in {"auto", "anchors", "blind"}:
            raise ConstraintError("registration must be auto, anchors, or blind.")
        self.config = (config if isinstance(config, Config21) else Config21(**(
            config if isinstance(config, dict) else
            read_json(self.resource_folder / "config.json")))).validate()
        self.resource = load(self.resource_folder)
        self.query = load_query(self.input_file, file_type=file_type, anchors=anchors,
            activity_file=activity_file, coordinate_frame=coordinate_frame)
        self.constraints = ConstraintBook(self.resource["prior"].labels, len(self.query.xyz),
                                          self.query.anchors)
        self.pose_anchors = dict(self.query.anchors)
        started = time.perf_counter()
        self.features = feature_inputs(self.query, self.resource)
        self.feature_seconds = time.perf_counter() - started
        self.pose_info = None
        started = time.perf_counter()
        self.initial_result = self._initial_inference()
        self.initial_seconds = time.perf_counter() - started + self.feature_seconds
        self._fixed_xyz = np.asarray(self.initial_result["xyz"], float).copy()
        self.base_query = replace(self.query, xyz=self._fixed_xyz.copy(),
                                  anchors=dict(self.pose_anchors),
                                  coordinate_frame="AP_DV_LR").validate()
        self.fixed_config = replace(self.config, shared_pose=False).validate()
        self._check_result(self.initial_result, self.pose_anchors, fixed=False)
        self.result = self.initial_result
        self.initial_prediction = np.asarray(self.result["prediction"], str).copy()
        self.selected_row = 0
        self.revision = 0
        self.changed_rows = []
        self.last_seconds = self.initial_seconds
        self.last_operation = "initial"
        self.history = []
        self.session_id = uuid.uuid4().hex[:16]
        self.signature = model_signature(dict(
            input=query_fingerprint(self.query),
            model=sha256(self.resource_folder / "metadata.json"),
            config=_normalised_json(asdict(self.config)),
            fixed_xyz=array_fingerprint(self._fixed_xyz)))

    def _initial_inference(self):
        q = self.query
        if q.coordinate_frame == "native" and (
                self.registration == "blind" or
                (self.registration == "auto" and len(q.anchors) < 4)):
            if q.anchors:
                raise ConstraintError("Native input with partial anchors needs at least four "
                                      "noncoplanar anchors; blind registration requires zero.")
            from ..geometry import registration_poses
            poses = registration_poses(q.xyz, self.resource["positions"]["position_mean"])
            results = [solve(self.resource,
                replace(q, xyz=p["xyz"], coordinate_frame="AP_DV_LR"),
                self.config, features=self.features) for p in poses]
            scores = [r["diagnostics"].get("final_augmented_score",
                r["diagnostics"]["final_score_parts"]["total"]) for r in results]
            chosen = int(np.argmax(scores))
            self.pose_info = dict(selected=chosen, model_scores=list(map(float, scores)),
                                  orientation_verified=False, scale_fitted=False)
            return results[chosen]
        return solve(self.resource, q, self.config, features=self.features)

    def _check_result(self, result, constraints, *, fixed=True):
        predictions = np.asarray(result["prediction"], str)
        if predictions.shape != (len(self.query.xyz),):
            raise RuntimeError("Solver returned an incompatible ROI axis.")
        named = predictions[predictions != "__unassigned__"]
        if len(named) != len(set(named)):
            raise RuntimeError("Solver repeated a named identity; no edit was committed.")
        if any(predictions[row] != identity for row, identity in constraints.items()):
            raise RuntimeError("Solver violated a hard constraint; no edit was committed.")
        if fixed and not np.array_equal(result["xyz"], self._fixed_xyz):
            raise RuntimeError("Solver changed the frozen XYZ; no edit was committed.")

    @property
    def identities(self):
        return list(self.constraints.identities)

    def _commit(self, manual, operation, *, selected=None, force=False):
        self._progress.report("validate", 0.)
        proposal = self.constraints.proposed(manual)
        if proposal == self.constraints.manual and not force:
            if selected is not None:
                self.selected_row = selected
            return self.state()
        started = time.perf_counter()
        if not proposal:
            self._progress.report("restore_initial", .90)
            result = self.initial_result
            operation += "_restore_initial"
        else:
            q = replace(self.base_query, xyz=self._fixed_xyz.copy(),
                        anchors=self.constraints.combined(proposal),
                        coordinate_frame="AP_DV_LR").validate()
            result = solve(self.resource, q, self.fixed_config, features=self.features,
                           progress=self._progress.report)
        self._progress.report("verify", .99)
        self._check_result(result, self.constraints.combined(proposal))
        previous = np.asarray(self.result["prediction"], str)
        prediction = np.asarray(result["prediction"], str)
        # Nothing above this line mutates the live result or constraints.
        self.changed_rows = np.flatnonzero(prediction != previous).tolist()
        self.last_seconds = time.perf_counter() - started
        self.result = result
        self.constraints.manual = proposal
        self.last_operation = operation
        self.revision += 1
        if selected is not None:
            self.selected_row = selected
        self.history.append(dict(revision=self.revision, operation=operation,
            utc=datetime.now(timezone.utc).isoformat(), seconds=self.last_seconds,
            manual_constraints={str(k): v for k, v in sorted(proposal.items())},
            changed_rows=self.changed_rows))
        return self.state()

    def progress(self):
        """Read progress without waiting for the inference transaction lock."""
        return self._progress.snapshot()

    def infer(self, *, progress_id=None):
        with self._mutex, self._progress.operation("infer", progress_id):
            return self._commit(dict(self.constraints.manual), "infer", force=True)

    def add_constraint(self, row, identity, *, progress_id=None):
        with self._mutex, self._progress.operation("lock", progress_id):
            row = row_index(row)
            return self._commit({**self.constraints.manual, row: identity}, "lock", selected=row)

    def remove_constraint(self, row, *, progress_id=None):
        with self._mutex, self._progress.operation("unlock", progress_id):
            row = self._validate_row(row)
            if row in self.pose_anchors:
                raise ConstraintError(f"Pose anchor at ROI row {row} cannot be removed.")
            proposal = dict(self.constraints.manual)
            proposal.pop(row, None)
            return self._commit(proposal, "unlock", selected=row)

    def clear_constraints(self, *, progress_id=None):
        with self._mutex, self._progress.operation("clear", progress_id):
            return self._commit({}, "clear", force=True)

    def _validate_row(self, row):
        row = row_index(row)
        if not 0 <= row < len(self.query.xyz):
            raise ConstraintError(f"ROI row is outside the query: {row}")
        return row

    def set_selected(self, row):
        with self._mutex:
            self.selected_row = None if row is None else self._validate_row(row)
            return self.state()

    def state(self):
        with self._mutex:
            predictions = np.asarray(self.result["prediction"], str)
            ranking = np.asarray(self.result["ranking"], str)
            labels = list(map(str, self.result["labels"]))
            label_index = {name: index for index, name in enumerate(labels)}
            fields = np.asarray(self.result["fields"], float)
            features = self.result.get("confidence_features", {})
            scores = np.asarray(features.get("normalised_full_score_margin",
                np.full(len(predictions), np.nan)), float)
            constraints = self.constraints.combined()
            owners = {name: row for row, name in constraints.items()}
            rois = []
            for i, xyz in enumerate(self._fixed_xyz):
                candidates = ([str(predictions[i])] if i in constraints else
                    [str(name) for name in ranking[i] if name == "__unassigned__"
                     or name not in owners or owners[name] == i][:5])
                support = (np.full(len(labels), np.nan) if i in constraints else
                           relative_candidate_support(fields[i], labels, owners, i))
                candidate_support = [float(support[label_index[name]])
                                     if np.isfinite(support[label_index[name]]) else None
                                     for name in candidates]
                rois.append(dict(row=i, roi_id=str(self.query.roi_id[i]),
                    AP=float(xyz[0]), DV=float(xyz[1]), LR=float(xyz[2]),
                    prediction=str(predictions[i]),
                    topk=candidates,
                    topk_support=candidate_support,
                    other_support=(max(0., 1.-sum(candidate_support))
                                   if all(v is not None for v in candidate_support) else None),
                    score=float(scores[i]) if np.isfinite(scores[i]) else None,
                    confidence=None,
                    lock="pose_anchor" if i in self.pose_anchors else
                         "manual" if i in self.constraints.manual else None,
                    changed=i in self.changed_rows))
            return dict(version="2.1", session_id=self.session_id, revision=self.revision,
                input_file=str(self.input_file), resource_folder=str(self.resource_folder),
                output_folder=str(self.output_folder), n_rois=len(rois), rois=rois,
                coordinate_frame="AP_DV_LR", coordinate_order=["AP", "DV", "LR"],
                coordinate_unit=self.query.coordinate_unit, fixed_pose=True,
                anatomical_orientation_verified=False if self.pose_info else None,
                pose_info=self.pose_info, selected_row=self.selected_row,
                constraints=[dict(row=row, roi_id=str(self.query.roi_id[row]), identity=name,
                    source="pose_anchor" if row in self.pose_anchors else "manual")
                    for row, name in sorted(constraints.items())],
                all_identities=self.identities,
                identities=[name for name in self.identities if name not in owners
                            or owners[name] == self.selected_row],
                changed_predictions=len(self.changed_rows),
                changed_from_initial=int(np.sum(predictions != self.initial_prediction)),
                inference_seconds=float(self.last_seconds),
                initial_seconds=float(self.initial_seconds),
                cached_activity_feature_seconds=float(self.feature_seconds),
                score_status="normalised local full-score margin; not a posterior probability",
                candidate_support_status=(
                    "softmax of final pairwise conditional fields over all candidates not "
                    "reserved by hard constraints, including unassigned; temperature=1; "
                    "not a calibrated correctness probability or full CRF marginal; "
                    "assigned identity remains first; hard-locked ROIs have null support"),
                confidence_status="manual-constraint calibration unavailable",
                last_operation=self.last_operation)

    def _session_path(self, path=None):
        target = Path(path) if path else self.output_folder / "interactive_session.json"
        target = (self.output_folder / target if not target.is_absolute() else target).resolve()
        if not target.is_relative_to(self.output_folder):
            raise ConstraintError("Session files must stay inside the declared output folder.")
        if target.suffix.lower() != ".json":
            raise ConstraintError("Session filename must end in .json.")
        return target

    def save(self, path=None):
        with self._mutex:
            target = self._session_path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(self.state()["rois"])
            for i in range(5):
                frame["candidate_" + str(i + 1)] = frame.topk.map(
                    lambda values: values[i] if i < len(values) else "")
                frame["candidate_" + str(i + 1) + "_support"] = frame.topk_support.map(
                    lambda values: values[i] if i < len(values) else None)
            frame.drop(columns=["topk", "topk_support"]).to_csv(target.with_suffix(".csv"), index=False,
                                             encoding="utf-8-sig")
            query_path = target.with_suffix(".query.npz")
            save_query(query_path, replace(self.base_query,
                       anchors=self.constraints.combined()))
            payload = dict(format="crf21_interactive_session_v1",
                signature=self.signature, input_file=str(self.input_file),
                resource_folder=str(self.resource_folder),
                config=_normalised_json(asdict(self.config)),
                session_id=self.session_id, revision=self.revision,
                selected_row=self.selected_row,
                manual_constraints={str(k): v for k, v in self.constraints.manual.items()},
                pose_anchors={str(k): v for k, v in self.pose_anchors.items()},
                fixed_xyz=self._fixed_xyz.tolist(), roi_ids=self.query.roi_id.astype(str).tolist(),
                predictions=np.asarray(self.result["prediction"], str).tolist(),
                history=self.history, saved_utc=datetime.now(timezone.utc).isoformat(),
                prediction_is_ground_truth=False,
                artifacts={query_path.name: sha256(query_path),
                           target.with_suffix(".csv").name: sha256(target.with_suffix(".csv"))})
            write_json(target, payload)
            return dict(path=str(target), csv=str(target.with_suffix(".csv")),
                        query=str(query_path), revision=self.revision)

    def restore(self, path=None, *, progress_id=None):
        with self._mutex, self._progress.operation("restore", progress_id):
            target = self._session_path(path)
            payload = read_json(target)
            if payload.get("format") != "crf21_interactive_session_v1":
                raise ConstraintError("Unsupported interactive session format.")
            if payload.get("signature") != self.signature:
                raise ConstraintError("Saved session belongs to a different input, model, "
                                      "configuration, or frozen pose.")
            if not np.array_equal(np.asarray(payload.get("fixed_xyz")), self._fixed_xyz):
                raise ConstraintError("Saved XYZ differs from the frozen pose.")
            if payload.get("roi_ids") != self.query.roi_id.astype(str).tolist():
                raise ConstraintError("Saved session ROI IDs differ from this input.")
            selected = payload.get("selected_row")
            selected = None if selected is None else self._validate_row(selected)
            result = self._commit(payload["manual_constraints"], "restore", selected=selected,
                                  force=True)
            return result
