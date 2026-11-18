"""Finite shared-pose latent states using only observed coordinates and anchors.

Pose candidates never inspect unknown identity labels. A rigid candidate keeps
the distance/activity graphs fixed. Priors below are explicit measurement-scale
assumptions to validate, not fitted biological certainties.
"""
from __future__ import annotations

import numpy as np

from .geometric_prior_crf import rigid_anchor_alignment


def finite_pose_candidates(query, labels, centroids, *, translation_sd_um=2.,
                           rotation_sd_degrees=5., reflection_cost=25.):
    xyz = np.asarray(query["xyz"], float)
    physical = np.asarray(query["physical_xyz"], float)
    anchors = dict(zip(query["anchor_rows"].tolist(), query["anchor_names"].tolist()))
    rows = sorted(anchors)
    lookup = {name: i for i, name in enumerate(labels)}
    target = np.asarray([centroids[lookup[anchors[i]]] for i in rows])
    # Recover only a rigid mapping between measured and baseline coordinates.
    pc, qc = physical.mean(0), xyz.mean(0)
    u, _, vt = np.linalg.svd((physical-pc).T@(xyz-qc))
    baseline_matrix = u@vt
    center = xyz[rows].mean(0)
    poses = []

    def add(name, points, matrix, *, omitted_anchor=None):
        relative = baseline_matrix.T@matrix
        reflected = bool(np.linalg.det(relative) < 0)
        if reflected:
            # Remove one reflection solely to quantify the remaining rotation.
            proper = relative@np.diag([1., 1., -1.])
        else:
            proper = relative
        angle = float(np.arccos(np.clip((np.trace(proper)-1)/2, -1., 1.)))
        shift = np.asarray(points)[rows].mean(0)-center
        penalty = (.5*float(shift@shift)/translation_sd_um**2
                   + .5*(angle/np.deg2rad(rotation_sd_degrees))**2
                   + reflection_cost*reflected)
        if name == "baseline":
            penalty, angle, shift, reflected = 0., 0., np.zeros(3), False
        residual = np.linalg.norm(np.asarray(points)[rows]-target, axis=1)
        # Exact same candidate clouds are one latent state, not extra votes.
        if any(np.max(np.abs(v["xyz"]-points)) < 1e-7 for v in poses):
            return
        poses.append(dict(
            name=name, xyz=np.asarray(points), prior_cost=float(penalty),
            translation_at_anchor_center_um=shift.tolist(),
            relative_rotation_degrees=float(np.rad2deg(angle)),
            reflected_relative_to_baseline=reflected,
            anchor_residual_um=residual.tolist(), omitted_anchor_for_proposal=omitted_anchor,
            all_declared_anchors_still_fixed_in_identity_inference=True,
            unknown_truth_used=False))

    add("baseline", xyz, baseline_matrix)
    for omitted in rows:
        subset = {i: name for i, name in anchors.items() if i != omitted}
        try:
            points, transform = rigid_anchor_alignment(physical, subset, labels, centroids)
        except ValueError:
            continue
        add("leave_anchor_"+str(omitted), points, np.asarray(transform["matrix"]),
            omitted_anchor=anchors[omitted])
    for axis, column in [("LR", 2), ("DV", 1)]:
        reflection = np.eye(3)
        reflection[column, column] = -1
        points = (xyz-center)@reflection+center
        add("reflect_"+axis, points, baseline_matrix@reflection)
    if not poses or poses[0]["name"] != "baseline":
        raise AssertionError("Baseline pose missing.")
    return poses


def select_pose(candidates):
    """Maximise identity score minus pose prior; never reads accuracy/truth."""
    if not candidates or any("joint_score" not in v for v in candidates):
        raise ValueError("Every pose requires a completed feasible identity solve.")
    return max(range(len(candidates)),
               key=lambda i: candidates[i]["joint_score"]-candidates[i]["prior_cost"])
