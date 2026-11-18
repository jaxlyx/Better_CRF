"""Split-safe sign references and strictly within-record activity consistency.

No activity time series is matched to a time series from another animal. The
only cross-record fit is the sign of the two activity/locomotion correlations.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib

import numpy as np
from scipy.stats import beta

from .activity_evidence import (
    ActivityFeatures, SignSettings, activity_unary, bilateral_identity_mask,
    fit_activity_reference,
)

FEATURES = ("forward", "reverse")
VERSION = "head-activity-prior/2026-11-12.1"


def _standardize(x):
    """Finite-only centering/scaling; all-missing and constant rows stay missing."""
    valid = np.isfinite(x)
    n = valid.sum(1, keepdims=True)
    a = np.where(valid, x, 0.)
    mean = np.divide(a.sum(1, keepdims=True), n, out=np.zeros_like(n, float), where=n > 0)
    centered = np.where(valid, x - mean, 0.)
    variance = np.divide((centered**2).sum(1, keepdims=True), n,
                         out=np.zeros_like(n, float), where=n > 0)
    sd = np.sqrt(variance)
    return np.divide(centered, sd, out=np.full_like(x, np.nan, dtype=float),
                     where=valid & (sd > 1e-12))


def pair_correlations(x, min_frames=30):
    """Pairwise finite intersections; missing samples never become observations."""
    mask = np.isfinite(x).astype(float)
    values = np.where(np.isfinite(x), x, 0.)
    count = mask @ mask.T
    sums = values @ mask.T
    squares = (values * values) @ mask.T
    safe = np.maximum(count, 1.)
    covariance = values @ values.T - sums * sums.T / safe
    variance = np.maximum(squares - sums * sums / safe, 0.)
    denominator = np.sqrt(variance * variance.T)
    r = np.divide(covariance, denominator, out=np.full_like(covariance, np.nan),
                  where=(count >= min_frames) & (denominator > 1e-12))
    return np.clip(r, -1, 1), count.astype(np.int32)


def temporal_blocks(n, timestamps, cfg):
    if timestamps is None:
        width, unit, boundaries = 30, "source_volumes", [0, n]
    else:
        t = np.asarray(timestamps, float)
        if t.shape != (n,) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("A provided shared time axis must be finite and increasing.")
        step = float(np.median(np.diff(t)))
        width, unit = max(30, int(round(cfg.block_seconds / step))), "seconds"
        boundaries = [0, *(np.flatnonzero(np.diff(t) > 5 * step) + 1).tolist(), n]
    blocks = [np.arange(start, min(start + width, hi))
              for lo, hi in zip(boundaries[:-1], boundaries[1:])
              for start in range(lo, hi, width)]
    return blocks, dict(block_axis=unit, block_frames=width, n_blocks=len(blocks),
                        block_seconds_requested=cfg.block_seconds if timestamps is not None else None)


def _state_correlations(x, state):
    valid = np.isfinite(x) & np.isfinite(state)[None]
    a = np.where(valid, x, 0.)
    y = np.where(np.isfinite(state), state, 0.)
    n = valid.sum(1)
    sx, sy = a.sum(1), valid.astype(float) @ y
    sxx, syy, sxy = (a*a).sum(1), valid.astype(float) @ (y*y), a @ y
    safe = np.maximum(n, 1)
    covariance = sxy - sx * sy / safe
    vx, vy = np.maximum(sxx - sx*sx/safe, 0), np.maximum(syy - sy*sy/safe, 0)
    denominator = np.sqrt(vx * vy)
    r = np.divide(covariance, denominator, out=np.full(len(x), np.nan),
                  where=denominator > 1e-12)
    return np.clip(r, -1, 1), n, sy


def state_signs(x, states, blocks, cfg):
    n_cells = len(x)
    r = np.full((n_cells, 2), np.nan)
    counts, state_counts = np.zeros((n_cells, 2), int), np.zeros((n_cells, 2), int)
    signs, reliability = np.zeros((n_cells, 2), np.int8), np.zeros((n_cells, 2))
    p_positive = np.full((n_cells, 2), .5)
    if states is None or not blocks:
        return dict(signs=signs, reliability=reliability, state_r=r, state_n=counts,
                    state_frames=state_counts, bootstrap_p_positive=p_positive)
    states = np.asarray(states, float)
    if states.shape != (2, x.shape[1]):
        raise ValueError("Forward/reverse indicators must share the activity volume axis.")
    if not np.isin(states[np.isfinite(states)], [0., 1.]).all():
        raise ValueError("Behavior features are categorical states, never speed amplitude.")
    rng = np.random.default_rng(cfg.seed)
    draws = rng.integers(0, len(blocks), (cfg.bootstrap_samples, len(blocks)))
    weights = np.stack([np.bincount(draw, minlength=len(blocks)) for draw in draws], axis=1)
    for d in range(2):
        y = states[d]
        r[:, d], counts[:, d], sy = _state_correlations(x, y)
        state_counts[:, d] = sy.astype(int)
        valid = np.isfinite(x) & np.isfinite(y)[None]
        values = np.where(valid, x, 0.)
        y0 = np.where(np.isfinite(y), y, 0.)
        bn = np.stack([valid[:, ids].sum(1) for ids in blocks], axis=1)
        bx = np.stack([values[:, ids].sum(1) for ids in blocks], axis=1)
        bxx = np.stack([(values[:, ids]**2).sum(1) for ids in blocks], axis=1)
        by = np.stack([(valid[:, ids] * y0[ids]).sum(1) for ids in blocks], axis=1)
        bxy = np.stack([(values[:, ids] * y0[ids]).sum(1) for ids in blocks], axis=1)
        nb, xb, xxb, yb, xyb = (a @ weights for a in (bn, bx, bxx, by, bxy))
        safe = np.maximum(nb, 1.)
        covariance = xyb - xb*yb/safe
        vx, vy = xxb - xb*xb/safe, yb - yb*yb/safe
        good = (vx > 1e-12) & (vy > 1e-12) & np.isfinite(covariance)
        n_good = good.sum(1)
        p = np.divide((good & (covariance > 0)).sum(1), n_good,
                      out=np.full(n_cells, .5), where=n_good > 0)
        p_positive[:, d] = p
        eligible = ((counts[:, d] >= cfg.min_valid_frames) & (sy >= cfg.min_state_frames)
                    & (counts[:, d] - sy >= cfg.min_state_frames)
                    & (n_good >= cfg.bootstrap_samples * .8)
                    & (np.abs(r[:, d]) >= cfg.min_abs_behavior_r)
                    & ((p >= cfg.sign_confidence) | (p <= 1-cfg.sign_confidence)))
        signs[:, d] = np.where(eligible, np.sign(r[:, d]), 0).astype(np.int8)
        reliability[:, d] = np.where(eligible, 2 * np.abs(p - .5), 0.)
    return dict(signs=signs, reliability=reliability, state_r=r, state_n=counts,
                state_frames=state_counts, bootstrap_p_positive=p_positive)


def extract_record(traces, *, timestamps=None, states=None, settings=None):
    """Use all ROI rows; compute pair statistics inside this call's ONE recording."""
    cfg = settings or SignSettings()
    cfg.validate()
    x = np.asarray(traces, float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Activity must be an N-by-V simultaneous-recording matrix.")
    x = _standardize(x)
    blocks, block_meta = temporal_blocks(x.shape[1], timestamps, cfg)
    result = state_signs(x, states, blocks, cfg)
    r, count = pair_correlations(x, cfg.min_valid_frames)
    valid_blocks, high_blocks = np.zeros(r.shape, np.int32), np.zeros(r.shape, np.int32)
    for ids in blocks:
        if len(ids) < 30:
            continue
        block_r, _ = pair_correlations(x[:, ids], min_frames=30)
        valid_blocks += np.isfinite(block_r)
        high_blocks += np.isfinite(block_r) & (block_r >= cfg.synchrony_block_r)
    fraction = np.divide(high_blocks, valid_blocks, out=np.zeros_like(r), where=valid_blocks > 0)
    supported = ((r >= cfg.synchrony_r) & (valid_blocks >= cfg.min_sync_blocks)
                 & (fraction >= cfg.synchrony_block_fraction))
    sync = np.where(supported, fraction, 0.)
    np.fill_diagonal(sync, 0.)
    result.update(pair_r=r, pair_n=count, synchrony=sync, sync_block_count=valid_blocks,
                  sync_block_fraction=fraction, n_frames=np.asarray(x.shape[1]))
    return result, block_meta


def state_indicators(velocity=None, reversal=None, n_frames=None):
    """A not-reversing annotation is never relabeled as forward locomotion."""
    if velocity is not None:
        v = np.asarray(velocity, float)
        valid = np.isfinite(v)
        return np.stack([np.where(valid, v > 0, np.nan),
                         np.where(valid, v < 0, np.nan)])
    if reversal is not None:
        rev = np.asarray(reversal, float)
        if not np.isin(rev[np.isfinite(rev)], [0., 1.]).all():
            raise ValueError("Reversal indicators must have documented binary semantics.")
        return np.stack([np.full_like(rev, np.nan), rev])
    return None


def as_legacy_features(arrays, rows=None):
    rows = slice(None) if rows is None else rows
    return ActivityFeatures(signs=arrays["signs"][rows], reliability=arrays["reliability"][rows],
                            synchrony=None, correlations_diagnostic=arrays["state_r"][rows],
                            n_frames=int(arrays["n_frames"]))


def fit_reference(records, labels, *, include_groups, exclude_groups=(), pseudocount=2.):
    """Only signs are read, with one observation per unique identity/recording.

    Each record has group_id, reference_names and arrays. Inclusion is explicit;
    callers must resolve representation/animal aliases before calling.
    """
    include, exclude = set(include_groups), set(exclude_groups)
    chosen, observations, seen = [], [], set()
    for record in records:
        group = record["group_id"]
        if group not in include or group in exclude:
            continue
        if group in seen:
            raise ValueError("Repeated recording group in reference inputs.")
        seen.add(group)
        names = np.asarray(record["reference_names"]).astype(str)
        mask = np.flatnonzero(names != "")
        if len(set(names[mask])) != len(mask):
            raise ValueError("Reference identities must be unique within one recording.")
        if not len(mask):
            continue
        f = as_legacy_features(record["arrays"], mask)
        chosen.append((group, names[mask].tolist(), f))
        for row, name in zip(mask, names[mask]):
            for d, feature in enumerate(FEATURES):
                observations.append(dict(group_id=group, identity=name, feature=feature,
                                         sign=int(record["arrays"]["signs"][row, d]),
                                         reliability=float(record["arrays"]["reliability"][row, d])))
    reference = fit_activity_reference(chosen, labels, pseudocount=pseudocount)
    assert not set(reference.training_animals) & exclude
    return reference, observations


def reference_arrays(reference, observations, pseudocount=2.):
    labels = list(reference.labels)
    lookup = {name: i for i, name in enumerate(labels)}
    positive, negative, uncertain = (np.zeros((len(labels), 2), np.int32) for _ in range(3))
    for o in observations:
        i, d = lookup[o["identity"]], FEATURES.index(o["feature"])
        (positive if o["sign"] > 0 else negative if o["sign"] < 0 else uncertain)[i, d] += 1
    weighted_positive = reference.p_positive * (reference.support + pseudocount) - pseudocount*reference.background_positive
    alpha = np.maximum(weighted_positive + pseudocount * reference.background_positive, 1e-9)
    beta_parameter = np.maximum(reference.support - weighted_positive
                                + pseudocount*(1-reference.background_positive), 1e-9)
    interval = beta.ppf(np.asarray([.025, .975])[:, None, None], alpha[None], beta_parameter[None])
    return dict(labels=np.asarray(labels), features=np.asarray(FEATURES),
                p_positive=reference.p_positive, support=reference.support,
                background_positive=reference.background_positive,
                positive_recordings=positive, negative_recordings=negative,
                uncertain_recordings=uncertain, beta_alpha=alpha, beta_beta=beta_parameter,
                p_positive_interval_low=interval[0], p_positive_interval_high=interval[1],
                bilateral_mask=reference.bilateral_mask,
                training_groups=np.asarray(reference.training_animals))


def unary_from_saved(arrays, saved_reference):
    """Identity scores only; no observed correlation amplitudes enter the unary."""
    from activity_evidence import ActivityReference
    reference = ActivityReference(
        saved_reference["labels"].astype(str).tolist(), saved_reference["p_positive"],
        saved_reference["support"], saved_reference["background_positive"],
        saved_reference["bilateral_mask"], tuple(saved_reference["training_groups"].astype(str)))
    return activity_unary(as_legacy_features(arrays), reference)


def bilateral_scores(arrays, labels, pairs=None):
    """Return observed NxN consistency and a fixed KxK anatomical compatibility.

    This is a factorization of psi_ij(k,l); it never allocates an NxNxKxK tensor
    and never looks up a cross-animal activity template for a named L/R pair.
    """
    sync = np.asarray(arrays["synchrony"], float).copy()
    if sync.ndim != 2 or sync.shape[0] != sync.shape[1] or not np.isfinite(sync).all():
        raise ValueError("Expected a finite within-record N-by-N consistency matrix.")
    if not np.allclose(sync, sync.T) or np.any(sync < 0) or np.diag(sync).any():
        raise ValueError("Consistency must be symmetric, nonnegative and diagonal-free.")
    degree = (sync > 0).sum(1)
    sync /= np.sqrt(np.maximum(degree[:, None]*degree[None, :], 1))
    compatibility = bilateral_identity_mask(list(labels))
    return sync, compatibility
