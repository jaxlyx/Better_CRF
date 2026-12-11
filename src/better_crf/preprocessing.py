"""Shared geometric preprocessing for Python, files, and annotation sessions."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .data import save_query, write_json
from .fingerprints import array_fingerprint
from .geometry import centered_rms_radius, normalize_scale, registration_poses


def infer_query(resource, query, config, *, registration="auto", scale_normalization="rms",
                features=None, solver=None):
    """Normalize spread, align pose, and run the same inference at every entry point."""
    from .advanced.engine import solve
    from .advanced.geometric_prior_crf import rigid_anchor_alignment

    if registration not in {"auto", "anchors", "blind"}:
        raise ValueError("registration must be auto, anchors or blind.")
    query = query.validate()
    reference = np.asarray(resource["positions"]["position_mean"], float)
    scaled, scale = normalize_scale(query.xyz, reference, mode=scale_normalization)
    prepared = replace(query, xyz=scaled)
    solver = solve if solver is None else solver
    needs_pose = query.coordinate_frame == "native" or registration != "auto"
    blind = needs_pose and (registration == "blind" or
                            (registration == "auto" and len(query.anchors) < 4))
    alternatives = []
    pose_info = None
    if blind:
        if query.anchors:
            raise ValueError("Blind registration requires zero anchors; use at least four "
                             "noncoplanar declared anchors for anchor registration.")
        if features is None:
            from .advanced.engine import feature_inputs
            features = feature_inputs(query, resource)
        poses = registration_poses(scaled, reference)
        for pose in poses:
            candidate = replace(prepared, xyz=pose["xyz"], coordinate_frame="AP_DV_LR")
            alternatives.append(solver(resource, candidate, config, features=features))
        scores = [float(result["diagnostics"].get("final_augmented_score",
                        result["diagnostics"]["final_score_parts"]["total"]))
                  for result in alternatives]
        selected = int(np.argmax(scores))
        result = alternatives[selected]
        pose_info = dict(selected=selected, joint_scores=scores, model_scores=scores,
                         orientation_verified=False, scale_fitted=scale["scale_applied"],
                         method="signed PCA and rigid ICP; selected by CRF joint score",
                         candidates=[dict(cost=pose["cost"], determinant=pose["determinant"],
                                          median_distance_um=pose["median_distance_um"])
                                     for pose in poses])
        pose_method = "blind"
    else:
        transform = None
        if needs_pose:
            aligned, transform = rigid_anchor_alignment(
                scaled, query.anchors, resource["prior"].labels, reference)
            prepared = replace(prepared, xyz=aligned, coordinate_frame="AP_DV_LR")
        result = solver(resource, prepared, config, features=features)
        if transform is not None:
            result["diagnostics"]["transform"] = transform
        pose_method = "declared_anchors" if needs_pose else "declared_AP_DV_LR"
    output_xyz = np.asarray(result["xyz"], float)
    source_center, output_center = query.xyz.mean(0), output_xyz.mean(0)
    left, _, right = np.linalg.svd((scaled-scaled.mean(0)).T @ (output_xyz-output_center))
    rigid_matrix = left @ right
    matrix = scale["scale_factor"] * rigid_matrix
    offset = output_center - source_center @ matrix
    report = dict(
        format="better_crf_geometry_preprocessing_v1", scale=scale,
        registration=registration, pose_method=pose_method,
        input_coordinate_frame=query.coordinate_frame, output_coordinate_frame="AP_DV_LR",
        input_coordinate_unit=query.coordinate_unit,
        output_coordinate_unit=("empirical_um_like_not_physical_calibration"
                                if scale["scale_applied"] else query.coordinate_unit),
        reference_geometry_fingerprint=array_fingerprint(reference),
        reference_neuron_count=len(reference), input_roi_count=len(query.xyz),
        output_rms_radius=centered_rms_radius(output_xyz),
        affine_convention="output_xyz = input_xyz @ matrix + offset",
        matrix=matrix.tolist(), offset=offset.tolist(),
        transform_max_error=float(np.max(np.abs(query.xyz @ matrix + offset - output_xyz))),
        orientation_verified=False, unknown_truth_used=False,
        native_roi_order_preserved=True)
    result["preprocessing"] = report
    result["diagnostics"]["preprocessing"] = report
    if pose_info is not None:
        result["pose_hypotheses"] = pose_info
    prepared = replace(query, xyz=output_xyz.copy(), coordinate_frame="AP_DV_LR",
                       coordinate_unit=report["output_coordinate_unit"],
                       metadata={**query.metadata, "geometry_preprocessing": report})
    return result, prepared, alternatives


def save_preprocessing(folder, original, prepared, reference):
    """Export source coordinates, applied transform, and the reusable aligned Query."""
    report = prepared.metadata.get("geometry_preprocessing")
    if report is None:
        return
    folder = Path(folder)
    write_json(folder / "preprocessing.json", report)
    save_query(folder / "preprocessed.query.npz", prepared)
    np.savez_compressed(folder / "preprocessing_geometry.npz",
                        xyz_raw=original.xyz, xyz=prepared.xyz,
                        reference_xyz=np.asarray(reference),
                        roi_id=original.roi_id.astype(str),
                        matrix=np.asarray(report["matrix"]), offset=np.asarray(report["offset"]))
