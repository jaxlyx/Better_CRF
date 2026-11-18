"""Continuous direction contrast with measurement-error identity templates.

This module uses only forward/reverse state and each cell's own activity.
No bilateral or other across-cell activity statistic is used.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, roots_genlaguerre


@dataclass(frozen=True)
class ContinuousSettings:
    clip_mad: float = 3.
    scale_floor_fraction: float = .1
    min_valid: int = 100
    min_state: int = 30
    min_bouts: int = 2
    min_state_blocks: int = 3
    block_seconds: float = 15.
    bootstrap: int = 256
    min_bootstrap_fraction: float = .8
    se_floor: float = .03
    student_df: float = 5.
    scale_floor: float = .05
    shrinkage: float = 3.
    map_strength: float = 2.
    quadrature: int = 192
    max_log_ratio: float = 4.
    seed: int = 20261112

    def validate(self):
        if (self.clip_mad <= 0 or self.scale_floor_fraction <= 0 or
                self.min_valid < 4 or self.min_state < 3 or self.min_bouts < 1 or
                self.min_state_blocks < 2 or self.block_seconds <= 0 or
                self.bootstrap < 20 or not 0 < self.min_bootstrap_fraction <= 1 or
                self.se_floor <= 0 or self.student_df <= 2 or self.scale_floor <= 0 or
                self.shrinkage <= 0 or self.map_strength < 0 or
                self.quadrature < 12 or self.max_log_ratio <= 0):
            raise ValueError("Invalid continuous activity settings.")


def _blocks(n, timestamps, cfg):
    if timestamps is None:
        width, boundaries, unit = 30, [0, n], "source_volumes"
    else:
        t = np.asarray(timestamps, float)
        if t.shape != (n,) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("Invalid activity time axis.")
        dt = float(np.median(np.diff(t)))
        width = max(30, round(cfg.block_seconds / dt))
        boundaries = [0, *(np.flatnonzero(np.diff(t) > 5*dt)+1), n]
        unit = "seconds"
    blocks = [np.arange(a, min(a+width, hi))
              for lo, hi in zip(boundaries[:-1], boundaries[1:])
              for a in range(int(lo), int(hi), width)]
    breaks = np.zeros(n, bool)
    breaks[np.asarray(boundaries[:-1], int)] = True
    return blocks, breaks, dict(block_frames=width, n_blocks=len(blocks),
                               time_unit=unit, requested_seconds=cfg.block_seconds)


def _effect(counts, sums, squares, floor):
    """State moments are the moments of the state-wise winsorized observations."""
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    variances = np.divide(
        np.maximum(squares-sums*means, 0), np.maximum(counts-1, 1))
    denominator = np.sqrt((variances[:, 0]+variances[:, 1])/2 + floor**2)
    d = (means[:, 0]-means[:, 1])/denominator
    return np.arcsinh(d/2), d, means, variances


def extract_continuous(traces, velocity, timestamps=None, settings=None):
    """Robust F/R contrast for all simultaneous ROI, without identity inputs.

    State-specific median/MAD cutoffs are fixed before bootstrap. Resampling
    then recomputes both state means and variances from winsorized moments.
    Thus bootstrap uncertainty is conditional on estimated clipping cutoffs.
    Unknown behavior and exact-zero velocity do not become forward samples.
    """
    cfg = settings or ContinuousSettings()
    cfg.validate()
    x = np.asarray(traces, float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Activity must be N by T.")
    n, t = x.shape
    output = dict(z=np.zeros(n), variance=np.full(n, np.inf), quality=np.zeros(n),
                  contrast=np.zeros(n), bounded_coupling=np.zeros(n),
                  state_count=np.zeros((n, 2), int), bouts=np.zeros((n, 2), int),
                  state_blocks=np.zeros((n, 2), int), clip_fraction=np.zeros((n, 2)),
                  bootstrap_valid=np.zeros(n, int))
    if velocity is None:
        return output, dict(available=False, reason="no_verified_signed_velocity")
    v = np.asarray(velocity, float)
    if v.shape != (t,):
        raise ValueError("Activity and velocity lengths disagree.")
    blocks, breaks, meta = _blocks(t, timestamps, cfg)
    rng = np.random.default_rng(cfg.seed)
    draws = rng.integers(0, len(blocks), (cfg.bootstrap, len(blocks)))
    weights = np.stack([np.bincount(a, minlength=len(blocks)) for a in draws], axis=1)
    for i, row in enumerate(x):
        finite = np.isfinite(row) & np.isfinite(v)
        use = finite & (v != 0)
        if use.sum() < cfg.min_valid or np.ptp(row[use]) <= 0:
            continue
        center = np.median(row[use])
        global_scale = 1.4826*np.median(np.abs(row[use]-center))
        if global_scale <= np.finfo(float).eps * max(np.max(np.abs(row[use])), 1.):
            global_scale = .1*np.std(row[use])
        if not global_scale > 0:
            continue
        floor = cfg.scale_floor_fraction*global_scale
        indicators = [finite & (v > 0), finite & (v < 0)]
        winsor = np.zeros((2, t))
        for s, mask in enumerate(indicators):
            count = int(mask.sum())
            output["state_count"][i, s] = count
            previous = np.r_[False, mask[:-1]]
            output["bouts"][i, s] = np.count_nonzero(mask & (~previous | breaks))
            output["state_blocks"][i, s] = sum(mask[a].sum() >= 3 for a in blocks)
            if count:
                median = np.median(row[mask])
                scale = max(1.4826*np.median(np.abs(row[mask]-median)), floor)
                values = np.clip(row[mask], median-cfg.clip_mad*scale,
                                 median+cfg.clip_mad*scale)
                winsor[s, mask] = values
                output["clip_fraction"][i, s] = np.mean(values != row[mask])
        if (min(output["state_count"][i]) < cfg.min_state or
                min(output["bouts"][i]) < cfg.min_bouts or
                min(output["state_blocks"][i]) < cfg.min_state_blocks):
            continue
        # Per-state affine centering avoids catastrophic cancellation when a
        # signal has a large fluorescence offset and a small dynamic range.
        for s, mask in enumerate(indicators):
            winsor[s, mask] -= center
        bn = np.array([[mask[a].sum() for s, mask in enumerate(indicators)]
                       for a in blocks], float)
        bx = np.array([[winsor[s, a].sum() for s in range(2)] for a in blocks])
        bxx = np.array([[(winsor[s, a]**2).sum() for s in range(2)] for a in blocks])
        totals = [a.sum(0, keepdims=True) for a in (bn, bx, bxx)]
        z, d, _, _ = _effect(*totals, floor)
        b_counts, b_sums, b_squares = [weights.T @ a for a in (bn, bx, bxx)]
        boot_z, _, _, _ = _effect(b_counts, b_sums, b_squares, floor)
        valid = (b_counts.min(1) >= cfg.min_state) & np.isfinite(boot_z)
        output["bootstrap_valid"][i] = valid.sum()
        if valid.sum() < cfg.bootstrap*cfg.min_bootstrap_fraction:
            continue
        output["z"][i] = z[0]
        output["contrast"][i] = d[0]
        output["bounded_coupling"][i] = d[0]/np.sqrt(d[0]**2+4)
        output["variance"][i] = max(np.var(boot_z[valid], ddof=1), cfg.se_floor**2)
        output["quality"][i] = (
            min(1., min(output["state_count"][i])/60) *
            min(1., min(output["bouts"][i])/3) *
            min(1., min(output["state_blocks"][i])/8) *
            (use.sum()/max(np.isfinite(v).sum(), 1)))
    meta.update(available=True, valid_rows=int(np.sum(output["quality"] > 0)),
                clipping_cutoffs_refit_in_bootstrap=False,
                only_behavior_feature="forward/reverse states; speed amplitude unused",
                settings=asdict(cfg))
    return output, meta


@lru_cache(maxsize=16)
def _gamma_quadrature(df, count):
    # Pull sqrt(u) from the normal density into the gamma integration measure.
    # This also makes the zero-measurement-variance Student-t limit exact.
    nodes, weights = roots_genlaguerre(count, df/2-.5)
    with np.errstate(divide="ignore"):
        return nodes, np.log(weights)-gammaln(df/2)


def convolved_t_logpdf(z, variance, mu, scale, *, df=5., quadrature=192):
    """Exact model N(measured; latent,V) * t(latent;mu,s), by quadrature.

    A Student t is a Gaussian variance mixture. Generalized Gauss-Laguerre
    integration preserves the large-measurement-variance neutral limit.
    All arguments use normal NumPy broadcasting.
    """
    z, variance, mu, scale = np.broadcast_arrays(z, variance, mu, scale)
    if np.any(variance < 0) or np.any(scale <= 0):
        raise ValueError("Negative variance or nonpositive t scale.")
    nodes, lw = _gamma_quadrature(float(df), int(quadrature))
    delta = z-mu
    c = df*scale**2/2
    # Scale the integration axis toward the posterior gamma mass in the tails.
    # Unscaled low-order Laguerre rules can miss that mass for small t scales.
    rate = 1 + delta**2/(df*scale**2+(df-2)*variance)
    u = nodes/rate[..., None]
    denominator = c[..., None]+variance[..., None]*u
    logp = (-.5*np.log(2*np.pi*denominator) +
            nodes*(1-1/rate[..., None]) -
            delta[..., None]**2*u/(2*denominator))
    return logsumexp(logp+lw, axis=-1)-(df/2+.5)*np.log(rate)


def _fit_t(z, variance, quality, parent, cfg):
    z, variance, quality = map(lambda a: np.asarray(a, float), (z, variance, quality))
    if not len(z):
        return parent[0], parent[1], 0., True
    support = float(quality.sum())
    p_mu, p_scale = parent
    mean = np.average(z, weights=quality)
    initial_scale = max(cfg.scale_floor, min(
        np.sqrt(max(np.average((z-mean)**2-variance, weights=quality), 0)),
        3.))

    def objective(parameter):
        mu, logscale = parameter
        scale = np.exp(logscale)
        ll = convolved_t_logpdf(z, variance, mu, scale, df=cfg.student_df,
                               quadrature=cfg.quadrature)
        penalty = cfg.map_strength*.5*(
            ((mu-p_mu)/max(p_scale, .2))**2 + (np.log(scale/p_scale))**2)
        return float(-quality @ ll+penalty)

    result = minimize(objective, [mean, np.log(initial_scale)], method="L-BFGS-B",
                      bounds=[(-6., 6.), (np.log(cfg.scale_floor), np.log(4.))])
    mu, logscale = result.x
    # Approximate uncertainty inflation of the fitted location. This is an
    # empirical-Bayes predictive scale, not a full posterior integration.
    scale = np.exp(logscale)*np.sqrt(1+1/(support+cfg.map_strength))
    return float(mu), float(scale), support, bool(result.success)


def fit_templates(records, labels, *, exclude_groups=(), settings=None):
    """Each exact named neuron contributes once per original recording group."""
    cfg = settings or ContinuousSettings()
    cfg.validate()
    excluded = set(exclude_groups)
    chosen, seen, observations = [], set(), []
    for record in records:
        sid = record["group_id"]
        if sid in excluded:
            continue
        if sid in seen:
            raise ValueError("Repeated source recording/animal alias in activity fit.")
        seen.add(sid)
        names = np.asarray(record["reference_names"]).astype(str)
        present = names[names != ""]
        if len(set(present)) != len(present):
            raise ValueError("Duplicate named neuron inside an activity record.")
        f = record["arrays"]
        valid = np.flatnonzero((names != "") & (f["quality"] > 0) &
                               np.isfinite(f["variance"]))
        if not len(valid):
            continue
        chosen.append(sid)
        for row in valid:
            if names[row] in labels:
                observations.append(dict(group_id=sid, condition=record["condition"],
                                         identity=names[row], row=int(row),
                                         z=float(f["z"][row]),
                                         variance=float(f["variance"][row]),
                                         quality=float(f["quality"][row])))
    if not observations:
        raise ValueError("No named activity observations in training partition.")
    z = np.array([o["z"] for o in observations])
    v = np.array([o["variance"] for o in observations])
    q = np.array([o["quality"] for o in observations])
    group = np.array([o["group_id"] for o in observations])
    # Equal aggregate weight per animal in the broad background.
    bg_q = q.copy()
    for sid in set(group):
        mask = group == sid
        bg_q[mask] /= bg_q[mask].sum()
    median = float(np.median(z))
    rough_scale = max(.2, float(1.4826*np.median(np.abs(z-median))))
    bg_mu, bg_scale, _, bg_ok = _fit_t(z, v, bg_q, (median, rough_scale), cfg)
    conditions = sorted(set(o["condition"] for o in observations))
    n = len(labels)
    result = dict(labels=np.asarray(labels), conditions=np.asarray(conditions),
                  background_mu=np.array(bg_mu), background_scale=np.array(bg_scale),
                  pooled_mu=np.zeros(n), pooled_scale=np.zeros(n),
                  pooled_support=np.zeros(n),
                  condition_mu=np.zeros((len(conditions), n)),
                  condition_scale=np.zeros((len(conditions), n)),
                  condition_support=np.zeros((len(conditions), n)),
                  training_groups=np.asarray(sorted(chosen)))
    optimizer_failures = [] if bg_ok else ["background"]
    identity = np.array([o["identity"] for o in observations])
    condition = np.array([o["condition"] for o in observations])
    for j, name in enumerate(labels):
        mask = identity == name
        mu, scale, support, ok = _fit_t(z[mask], v[mask], q[mask], (bg_mu, bg_scale), cfg)
        result["pooled_mu"][j], result["pooled_scale"][j] = mu, scale
        result["pooled_support"][j] = support
        if not ok:
            optimizer_failures.append("pooled:"+name)
        for c, value in enumerate(conditions):
            mask_c = mask & (condition == value)
            cm, cs, cn, ok = _fit_t(z[mask_c], v[mask_c], q[mask_c], (mu, scale), cfg)
            result["condition_mu"][c, j], result["condition_scale"][c, j] = cm, cs
            result["condition_support"][c, j] = cn
            if not ok:
                optimizer_failures.append(value+":"+name)
    meta = dict(settings=asdict(cfg), observations=len(observations),
                training_groups=sorted(chosen), excluded_groups=sorted(excluded),
                optimizer_failures=optimizer_failures,
                uncertainty="Gaussian measurement noise convolved with latent Student t",
                predictive_scale="empirical Bayes with approximate location-uncertainty inflation",
                bilateral_information_used=False)
    return result, observations, meta


def _logmix(logp, logbackground, support, shrinkage):
    w = np.asarray(support)/(np.asarray(support)+shrinkage)
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log(w)+logp, np.log1p(-w)+logbackground)


def continuous_unary(features, template, condition, settings=None):
    """Query names are never read; missing evidence yields exactly zero."""
    cfg = settings or ContinuousSettings()
    n, k = len(features["z"]), len(template["labels"])
    result = np.zeros((n, k))
    valid = np.flatnonzero((features["quality"] > 0) &
                           np.isfinite(features["z"]) & np.isfinite(features["variance"]))
    if not len(valid):
        return result
    z, v = features["z"][valid, None], features["variance"][valid, None]
    bg = convolved_t_logpdf(z, v, template["background_mu"], template["background_scale"],
                           df=cfg.student_df, quadrature=cfg.quadrature)
    pooled = convolved_t_logpdf(z, v, template["pooled_mu"][None],
                               template["pooled_scale"][None],
                               df=cfg.student_df, quadrature=cfg.quadrature)
    logp = _logmix(pooled, bg, template["pooled_support"][None], cfg.shrinkage)
    conditions = list(template["conditions"].astype(str))
    if condition in conditions:
        c = conditions.index(condition)
        conditional = convolved_t_logpdf(z, v, template["condition_mu"][c, None],
                                         template["condition_scale"][c, None],
                                         df=cfg.student_df, quadrature=cfg.quadrature)
        logp = _logmix(conditional, logp, template["condition_support"][c, None],
                       cfg.shrinkage)
    result[valid] = features["quality"][valid, None]*np.clip(
        logp-bg, -cfg.max_log_ratio, cfg.max_log_ratio)
    result[:, template["pooled_support"] == 0] = 0.
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite activity unary.")
    return result


def set_activity_strength(engine, geometry_scores, activity_scores, strength):
    """Change named unary only; unassigned keeps its geometry-only baseline."""
    import torch
    g, a = np.asarray(geometry_scores, float), np.asarray(activity_scores, float)
    if (g.shape != a.shape or g.shape != (engine.N, engine.named_K) or
            not np.isfinite(g).all() or not np.isfinite(a).all() or
            not np.isfinite(strength) or strength < 0):
        raise ValueError("Invalid activity score or lambda.")
    engine.unary_np = np.c_[g+strength*a, g.max(1)-engine.weights.reject_cost]
    engine.unary = torch.as_tensor(engine.unary_np, dtype=torch.float32, device=engine.device)
