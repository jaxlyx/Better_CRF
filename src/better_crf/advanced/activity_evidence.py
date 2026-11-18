"""Restricted activity evidence: locomotion correlation signs and bilateral synchrony.

No speed amplitude, pumping, bending, stimulus response, ACF or arbitrary neuron
pair templates enter this model. Block resampling is solely a reliability check.
Identity reference statistics are fitted from explicitly supplied training animals.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

FEATURES = ("forward_state_correlation_sign", "reverse_state_correlation_sign")


@dataclass(frozen=True)
class SignSettings:
    velocity_deadband_mm_s: float = 0.
    min_state_frames: int = 30
    min_valid_frames: int = 100
    min_abs_behavior_r: float = .05
    block_seconds: float = 15.
    bootstrap_samples: int = 256
    sign_confidence: float = .95
    synchrony_r: float = .75
    synchrony_block_r: float = .6
    synchrony_block_fraction: float = .8
    min_sync_blocks: int = 5
    seed: int = 104729

    def validate(self):
        if (self.velocity_deadband_mm_s < 0 or self.block_seconds <= 0 or self.min_state_frames < 2
                or self.min_valid_frames < 4 or self.bootstrap_samples < 20
                or not .5 < self.sign_confidence < 1 or not 0 <= self.min_abs_behavior_r < 1
                or not 0 < self.synchrony_r < 1 or not 0 < self.synchrony_block_r < 1
                or not 0 < self.synchrony_block_fraction <= 1 or self.min_sync_blocks < 2):
            raise ValueError("Invalid sign/synchrony settings.")


@dataclass
class ActivityFeatures:
    signs: np.ndarray
    reliability: np.ndarray
    synchrony: np.ndarray
    correlations_diagnostic: np.ndarray
    n_frames: int


def _correlations_to_states(traces, states):
    valid = np.isfinite(traces)
    x = np.where(valid, traces, 0.)
    n = valid.sum(axis=1, keepdims=True)
    sy = valid.astype(float) @ states.T
    sx = x.sum(axis=1, keepdims=True)
    cross = x @ states.T
    vx = (x*x).sum(axis=1, keepdims=True)-sx*sx/np.maximum(n, 1)
    vy = sy-sy*sy/np.maximum(n, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = (cross-sx*sy/n)/np.sqrt(np.maximum(vx, 0)*np.maximum(vy, 0))
    return np.clip(result, -1, 1), n, sy


def pairwise_correlation(traces, min_frames=30):
    valid = np.isfinite(traces).astype(float)
    x = np.nan_to_num(traces, nan=0., posinf=0., neginf=0.)
    count = valid @ valid.T
    sums = x @ valid.T
    squares = (x*x) @ valid.T
    with np.errstate(invalid="ignore", divide="ignore"):
        covariance = x @ x.T-sums*sums.T/count
        variance = np.maximum(squares-sums*sums/count, 0)
        denominator = np.sqrt(variance*variance.T)
        result = covariance/denominator
    result[(count < min_frames) | (denominator <= 1e-12)] = np.nan
    return np.clip(result, -1, 1)


def extract_activity_features(traces, velocity_mm_s, timestamps_s, settings=None):
    """Return signs only, with neutral missing evidence; input rows are observed cells."""
    cfg = settings or SignSettings()
    cfg.validate()
    x = np.asarray(traces, dtype=float)
    v, t = np.asarray(velocity_mm_s, dtype=float), np.asarray(timestamps_s, dtype=float)
    if (x.ndim != 2 or v.ndim != 1 or t.ndim != 1 or x.shape[1] != len(t)
            or len(v) != len(t) or len(t) < cfg.min_valid_frames
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("Activity, velocity and strictly increasing timestamps must share a verified frame mapping.")
    x = np.where(np.isfinite(v)[None], x, np.nan)
    with np.errstate(invalid="ignore",divide="ignore"):
        x=(x-np.nanmean(x,axis=1,keepdims=True))/np.nanstd(x,axis=1,keepdims=True)
    states = np.stack([v > cfg.velocity_deadband_mm_s, v < -cfg.velocity_deadband_mm_s]).astype(float)
    observed_r, n, sy = _correlations_to_states(x, states)
    eligible = (n >= cfg.min_valid_frames) & (sy >= cfg.min_state_frames) & (n-sy >= cfg.min_state_frames)
    dt = float(np.median(np.diff(t)))
    block = max(30, int(round(cfg.block_seconds/dt)))
    blocks = [np.arange(start, min(start+block, len(t))) for start in range(0, len(t), block)]
    rng = np.random.default_rng(cfg.seed)
    # Resampling block sufficient statistics is exactly the same bootstrap as
    # concatenating the selected frames, without copying every trace 256 times.
    mask=np.isfinite(x)
    values=np.where(mask,x,0.)
    bn=np.stack([mask[:,ids].sum(axis=1) for ids in blocks],axis=1)
    bx=np.stack([values[:,ids].sum(axis=1) for ids in blocks],axis=1)
    bxx=np.stack([(values[:,ids]**2).sum(axis=1) for ids in blocks],axis=1)
    draws=rng.integers(0,len(blocks),size=(cfg.bootstrap_samples,len(blocks)))
    weights=np.stack([np.bincount(row,minlength=len(blocks)) for row in draws],axis=1)
    n_boot,sx_boot,sxx_boot=bn@weights,bx@weights,bxx@weights
    with np.errstate(invalid="ignore",divide="ignore"):
        vx_boot=sxx_boot-sx_boot*sx_boot/n_boot
    positive,finite_count=np.zeros_like(observed_r),np.zeros_like(observed_r)
    for d in range(2):
        by=np.stack([(mask[:,ids]*states[d,ids]).sum(axis=1) for ids in blocks],axis=1)
        bxy=np.stack([(values[:,ids]*states[d,ids]).sum(axis=1) for ids in blocks],axis=1)
        sy_boot,sxy_boot=by@weights,bxy@weights
        with np.errstate(invalid="ignore",divide="ignore"):
            covariance=sxy_boot-sx_boot*sy_boot/n_boot
            vy_boot=sy_boot-sy_boot*sy_boot/n_boot
        good=(vx_boot>1e-12)&(vy_boot>1e-12)&np.isfinite(covariance)
        positive[:,d]=(good&(covariance>0)).sum(axis=1)
        finite_count[:,d]=good.sum(axis=1)
    p_positive = np.divide(positive, finite_count, out=np.full_like(positive, .5), where=finite_count > 0)
    supported = (eligible & (finite_count >= cfg.bootstrap_samples*.8)
        & (np.abs(observed_r) >= cfg.min_abs_behavior_r)
        & ((p_positive >= cfg.sign_confidence) | (p_positive <= 1-cfg.sign_confidence)))
    signs = np.where(supported, np.sign(observed_r), 0).astype(np.int8)
    reliability = np.where(supported, 2*np.abs(p_positive-.5), 0.)
    # Correlation amplitude is used only to decide "tightly coordinated".
    raw_r = pairwise_correlation(x, cfg.min_valid_frames)
    sync_positive, sync_count = np.zeros_like(raw_r), np.zeros_like(raw_r)
    for ids in blocks:
        if len(ids) < 30: continue
        r = pairwise_correlation(x[:, ids])
        sync_positive += np.isfinite(r) & (r >= cfg.synchrony_block_r)
        sync_count += np.isfinite(r)
    fraction = np.divide(sync_positive, sync_count, out=np.zeros_like(raw_r), where=sync_count > 0)
    synchrony = np.where((raw_r >= cfg.synchrony_r) & (sync_count >= cfg.min_sync_blocks)
        & (fraction >= cfg.synchrony_block_fraction), fraction, 0.)
    np.fill_diagonal(synchrony, 0.)
    return ActivityFeatures(signs, reliability, synchrony, observed_r, len(t))


@dataclass
class ActivityReference:
    labels: list[str]
    p_positive: np.ndarray
    support: np.ndarray
    background_positive: np.ndarray
    bilateral_mask: np.ndarray
    training_animals: tuple[str, ...]


def bilateral_identity_mask(labels):
    """Anatomical identity compatibility, never fitted from activity in any worm."""
    lookup = {name: i for i, name in enumerate(labels)}
    mask = np.zeros((len(labels), len(labels)))
    for name, i in lookup.items():
        if name in {"AMSOL", "AMSOR"} or not name.endswith("L"):
            continue
        right = name[:-1] + "R"
        if right in lookup:
            j = lookup[right]
            mask[i, j] = mask[j, i] = 1.
    return mask


def fit_activity_reference(samples, labels, *, pseudocount=2., min_support=3.):
    """Fit ONLY forward/reverse sign statistics across supplied training animals.

    Synchrony matrices are deliberately never read here. Bilateral compatibility
    comes only from canonical L/R names; all activity evidence for that factor
    comes from the two traces within the prediction animal itself.
    """
    labels = list(labels)
    if len(set(labels)) != len(labels) or pseudocount <= 0 or min_support <= 0:
        raise ValueError("Reference labels must be unique and regularization positive.")
    lookup = {name: i for i,name in enumerate(labels)}
    positive, support = np.zeros((len(labels), 2)), np.zeros((len(labels), 2))
    seen = set()
    for animal, names, f in samples:
        if animal in seen: raise ValueError("Duplicate animal in reference fitting.")
        seen.add(animal)
        if len(set(names)) != len(names) or f.signs.shape != (len(names), 2):
            raise ValueError("Training cell labels/features must align and be unique.")
        present = {name:i for i,name in enumerate(names) if name in lookup}
        for name,row in present.items():
            col = lookup[name]
            weight = f.reliability[row]*(f.signs[row] != 0)
            support[col] += weight
            positive[col] += weight*(f.signs[row] > 0)
    bg = (positive.sum(axis=0)+1)/(support.sum(axis=0)+2)
    p = (positive+pseudocount*bg)/(support+pseudocount)
    return ActivityReference(labels, p, support, bg, bilateral_identity_mask(labels), tuple(sorted(seen)))


def activity_unary(features, reference, *, min_support=3.):
    """Mean sign log-likelihood ratios; unknown signs/references are exactly neutral."""
    n, k = len(features.signs), len(reference.labels)
    result = np.zeros((n,k))
    reliability = np.clip(reference.support/min_support, 0, 1)
    for d in range(2):
        p = np.clip(reference.p_positive[:,d], 1e-6, 1-1e-6)
        bg = np.clip(reference.background_positive[d], 1e-6, 1-1e-6)
        log_ratio = np.where(features.signs[:,d,None] > 0, np.log(p/bg), np.log((1-p)/(1-bg)))
        result += log_ratio*features.reliability[:,d,None]*reliability[None,:,d]*(features.signs[:,d,None] != 0)
    # With no pauses the two state indicators are complements: averaging avoids
    # counting the identical direction contrast twice.
    return result/np.maximum((features.signs != 0).sum(axis=1, keepdims=True), 1)
