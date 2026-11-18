"""Feasible full-score contrasts for animal-held-out empirical calibration.

These are local assignment contrasts, NOT exact MAP exclusion margins and NOT
CRF posterior probabilities. Unknown/anchor claims are never given confidence.
"""
from __future__ import annotations

import itertools

import numpy as np


FEATURES = (
    "asinh_full_score_margin", "asinh_local_field_margin",
    "negative_log_position_mahalanobis", "baseline_assignment_agreement",
    "negative_log_candidate_rank")


def full_score_confidence_features(problem, assignment, *, position_mahalanobis=None,
                                   baseline_assignment=None):
    y = problem.validate(assignment)
    fields = problem.fields(y)
    free = problem.free
    best_gain = np.full(problem.n, -np.inf)
    occupied = np.bincount(y[y != problem.unknown], minlength=problem.k).astype(bool)
    available = ~occupied
    available[problem.unknown] = True
    singles = fields-fields[np.arange(problem.n), y, None]
    singles[~available[None] | ~problem.allowed] = -np.inf
    singles[np.arange(problem.n), y] = -np.inf
    best_gain[free] = singles[free].max(axis=1)
    for size in [2, 3]:
        rows = np.asarray(list(itertools.combinations(free, size)), int).reshape(-1, size)
        if not len(rows):
            continue
        permutations = [(1, 0)] if size == 2 else [(1, 2, 0), (2, 0, 1)]
        for permutation in permutations:
            states = y[rows[:, permutation]]
            gain = problem.move_gains(y, rows, states, fields=fields)
            for column in range(size):
                changed = states[:, column] != y[rows[:, column]]
                np.maximum.at(best_gain, rows[changed, column], gain[changed])
    spreads = []
    for i in free:
        values = fields[i, :-1][problem.allowed[i, :-1]]
        if len(values) > 1:
            spreads.append(float(np.subtract(*np.quantile(values, [.75, .25]))))
    scale = max(float(np.median(spreads)) if spreads else 1., 1e-8)
    eligible = (y != problem.unknown) & np.isin(np.arange(problem.n), free)
    finite_alternative = np.isfinite(best_gain)
    gap = np.where(eligible & finite_alternative, -best_gain, 0.)
    alternatives = np.where(problem.allowed, fields, -np.inf)
    alternatives[np.arange(problem.n), y] = -np.inf
    local_margin = fields[np.arange(problem.n), y]-alternatives.max(axis=1)
    local_margin[~np.isfinite(local_margin)] = 0.
    rank = 1+np.sum(
        (fields > fields[np.arange(problem.n), y, None]) & problem.allowed, axis=1)
    mahal = np.zeros(problem.n) if position_mahalanobis is None \
        else np.asarray(position_mahalanobis, float)
    agreement = np.ones(problem.n) if baseline_assignment is None \
        else (y == problem.validate(baseline_assignment)).astype(float)
    if mahal.shape != (problem.n,) or not np.isfinite(mahal).all():
        raise ValueError("Finite position Mahalanobis values required.")
    return dict(
        confidence_eligible=eligible, full_score_margin=gap,
        normalised_full_score_margin=gap/scale, margin_scale=np.full(problem.n, scale),
        finite_local_exclusion_alternative=finite_alternative,
        asinh_full_score_margin=np.arcsinh(gap/scale),
        asinh_local_field_margin=np.arcsinh(local_margin/scale),
        negative_log_position_mahalanobis=-np.log1p(np.maximum(mahal, 0.)),
        baseline_assignment_agreement=agreement,
        negative_log_candidate_rank=-np.log(rank))




def calibrated_probability(frame, model):
    x = frame[model["features"]].to_numpy(float)
    x = (x-np.asarray(model["mean"]))/np.asarray(model["scale"])
    logit = x@np.asarray(model["coef"])+model["intercept"]
    p = 1/(1+np.exp(-np.clip(logit, -700, 700)))
    p[~frame.confidence_eligible.to_numpy(bool)] = 0.
    return p
