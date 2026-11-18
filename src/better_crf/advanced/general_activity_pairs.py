"""General within-worm activity relations and animal-separated identity-pair priors.

Every observed pair uses simultaneous rows of ONE source recording. Training
aggregates scalar pair statistics, one observation per animal, never time-series
alignment across animals. Covariance is expressed relative to the recording's
median variance; native covariance remains available for an explicit unit audit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.stats import rankdata

from .activity_evidence import bilateral_identity_mask
from .activity_prior_library import pair_correlations

METRICS = ("pearson", "spearman", "covariance", "state_residual", "forward", "reverse", "positive_fraction")
FAMILIES = (
    "bilateral_signed", "bilateral_covariance", "pair_pearson",
    "pair_spearman", "pair_covariance", "pair_state_residual",
    "pair_state_conditioned", "pair_sign")
FAMILY_METRICS = {
    "bilateral_signed": (0,), "bilateral_covariance": (2,),
    "pair_pearson": (0,), "pair_spearman": (1,),
    "pair_covariance": (2,), "pair_state_residual": (3,),
    "pair_state_conditioned": (4, 5), "pair_sign": (6,)}


@dataclass(frozen=True)
class PairSettings:
    min_frames: int = 100
    min_block_frames: int = 30
    min_state_frames: int = 60
    min_blocks: int = 5
    block_seconds: float = 15.
    clip_mad: float = 4.
    min_animals: int = 3
    shrinkage: float = 5.
    condition_shrinkage: float = 5.
    variance_floor: float = .01
    student_df: float = 5.
    max_log_ratio: float = 3.
    activity_neighbors: int = 8

    def validate(self):
        if (min(self.min_frames, self.min_block_frames, self.min_state_frames) < 4
                or self.min_blocks < 2 or self.block_seconds <= 0 or self.clip_mad <= 0
                or self.min_animals < 2 or self.shrinkage <= 0 or self.condition_shrinkage <= 0
                or self.variance_floor <= 0 or self.student_df <= 2
                or self.max_log_ratio <= 0 or self.activity_neighbors < 1):
            raise ValueError("Invalid within-animal pair settings.")


def _blocks(n, timestamps, cfg):
    if timestamps is None:
        width, boundaries = 30, [0, n]
    else:
        t = np.asarray(timestamps, float)
        if t.shape != (n,) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("All simultaneous activity rows need one increasing time axis.")
        dt = float(np.median(np.diff(t)))
        width = max(cfg.min_block_frames, int(round(cfg.block_seconds/dt)))
        boundaries = [0, *(np.flatnonzero(np.diff(t) > 5*dt)+1).tolist(), n]
    return [np.arange(a, min(a+width, hi))
            for lo, hi in zip(boundaries[:-1], boundaries[1:])
            for a in range(lo, hi, width)
            if min(a+width, hi)-a >= cfg.min_block_frames]


def _winsorize(x, mad_limit):
    result = np.full_like(x, np.nan, dtype=float)
    row_sd = np.zeros(len(x))
    clipped = np.zeros(len(x))
    for i, row in enumerate(x):
        valid = np.isfinite(row)
        if valid.sum() < 4:
            continue
        a = row[valid]
        center = float(np.median(a))
        scale = 1.4826*float(np.median(np.abs(a-center)))
        if scale <= 1e-12:
            scale = .1*float(np.std(a))
        if scale <= 1e-12:
            continue
        values = np.clip(a-center, -mad_limit*scale, mad_limit*scale)
        result[i, valid] = values
        row_sd[i] = np.std(values, ddof=1)
        clipped[i] = np.mean(values != a-center)
    return result, row_sd, clipped


def _covariance(x, minimum):
    finite = np.isfinite(x)
    m = finite.astype(float)
    a = np.where(finite, x, 0.)
    n = m @ m.T
    sums = a @ m.T
    cross = a @ a.T - sums*sums.T/np.maximum(n, 1)
    return np.divide(cross, np.maximum(n-1, 1), out=np.full_like(cross, np.nan),
                     where=n >= minimum)


def _rank_rows(x):
    out = np.full_like(x, np.nan)
    for i, row in enumerate(x):
        good = np.isfinite(row)
        if good.sum() > 1:
            out[i, good] = rankdata(row[good])
    return out


def _fisher(r):
    return np.arctanh(np.clip(r, -.995, .995))


def _metric_values(x, velocity, covariance_scale, cfg, minimum):
    r, count = pair_correlations(x, minimum)
    rank_r, _ = pair_correlations(_rank_rows(x), minimum)
    cov = _covariance(x, minimum)
    shape = (len(x), len(x))
    residual_r = np.full(shape, np.nan)
    forward = residual_r.copy()
    reverse = residual_r.copy()
    if velocity is not None:
        v = np.asarray(velocity)
        residual = x.copy()
        residual[:, ~np.isfinite(v)] = np.nan
        for state in [v > 0, v < 0, v == 0]:
            if state.any():
                a = residual[:, state]
                finite = np.isfinite(a)
                means = np.divide(np.nansum(a, axis=1), finite.sum(1),
                                  out=np.zeros(len(a)), where=finite.sum(1) > 0)
                residual[:, state] = a-means[:, None]
        residual_r, _ = pair_correlations(residual, minimum)
        state_minimum = min(cfg.min_state_frames, minimum)
        if np.count_nonzero(v > 0) >= state_minimum:
            forward, _ = pair_correlations(x[:, v > 0], state_minimum)
        if np.count_nonzero(v < 0) >= state_minimum:
            reverse, _ = pair_correlations(x[:, v < 0], state_minimum)
    values = np.array([
        _fisher(r), _fisher(rank_r),
        np.arcsinh(np.clip(cov/covariance_scale, -20, 20)),
        _fisher(residual_r), _fisher(forward), _fisher(reverse),
        np.where(np.isfinite(r), (r > 0).astype(float), np.nan)])
    return values, count, r, cov


def extract_pairs(traces, *, timestamps=None, velocity=None, settings=None):
    """Identity-free metrics for all rows, including unlabeled and missing ROIs."""
    cfg = settings or PairSettings()
    cfg.validate()
    raw = np.asarray(traces, float)
    if raw.ndim != 2 or raw.shape[1] < 4:
        raise ValueError("Expected simultaneous N-by-T neuronal activity.")
    if velocity is not None:
        velocity = np.asarray(velocity, float)
        if velocity.shape != (raw.shape[1],):
            raise ValueError("Behavior and activity must share the same volume axis.")
    x, sd, clipped = _winsorize(raw, cfg.clip_mad)
    cov_scale = float(np.median(sd[sd > 0]**2)) if np.any(sd > 0) else 1.
    cov_scale = max(cov_scale, 1e-12)
    value, full_count, raw_r, native_cov = _metric_values(
        x, velocity, cov_scale, cfg, cfg.min_frames)
    blocks = _blocks(raw.shape[1], timestamps, cfg)
    block_values = []
    for ids in blocks:
        a, _, _, _ = _metric_values(
            x[:, ids], None if velocity is None else velocity[ids],
            cov_scale, cfg, cfg.min_block_frames)
        block_values.append(a)
    if block_values:
        block_values = np.stack(block_values)
        valid = np.isfinite(block_values)
        count = valid.sum(0)
        sums = np.where(valid, block_values, 0.).sum(0)
        means = sums/np.maximum(count, 1)
        variance = (np.where(valid, (block_values-means)**2, 0.).sum(0)
                    /np.maximum(count-1, 1)/np.maximum(count, 1))
        positive_fraction = means[-1]
        # The soft sign probability is the fraction of simultaneous blocks
        # with positive pair correlation, not a cross-worm occurrence rate.
        value[-1] = positive_fraction
    else:
        count = np.zeros(value.shape, int)
        variance = np.full(value.shape, np.inf)
    quality = np.minimum(count/10., 1.)*np.minimum(full_count[None]/300., 1.)
    eligible = np.isfinite(value) & (count >= cfg.min_blocks)
    quality = np.where(eligible, quality, 0.)
    value = np.where(eligible, value, 0.)
    variance = np.where(eligible, np.maximum(variance, cfg.variance_floor), np.inf)
    # A very weak net Pearson correlation does not become strong evidence
    # merely because many weak block signs happened to agree.
    quality[-1] *= np.minimum(np.abs(np.nan_to_num(raw_r))/.2, 1.)
    for a in [value, quality]:
        for field in a:
            np.fill_diagonal(field, 0.)
    for field in variance:
        np.fill_diagonal(field, np.inf)
    result = dict(
        values=value, variance=variance, quality=quality,
        block_count=count.astype(np.int32), pair_n=full_count,
        pearson_r=raw_r, native_winsorized_covariance=native_cov,
        row_sd=sd, clip_fraction=clipped, covariance_scale=np.array(cov_scale),
        n_frames=np.array(raw.shape[1]), metric_names=np.asarray(METRICS))
    return result, dict(
        settings=asdict(cfg), activity_rows=len(raw), source_frames=raw.shape[1],
        blocks=len(blocks), covariance_scale=cov_scale,
        covariance_units="source default activity units squared; modeled as asinh(cov/median row variance)",
        covariance_is_absolute_fluorescence=False, names_read=False,
        within_worm_only=True, simultaneous_volume_axis=True,
        metrics=list(METRICS),
        usable_pairs_per_metric=[int(np.count_nonzero(q > 0)//2) for q in quality])


def map_pairs(features, activity_rows):
    rows = np.asarray(activity_rows)
    n = len(features["row_sd"])
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < -1) or np.any(rows >= n):
        raise ValueError("Use explicit activity row indices or -1.")
    good = np.flatnonzero(rows >= 0)
    if len(np.unique(rows[good])) != len(good):
        raise ValueError("Duplicate trace correspondence is ambiguous.")
    result = {}
    for key in ["values", "variance", "quality", "block_count"]:
        source = features[key]
        fill = np.inf if key == "variance" else 0
        target = np.full((source.shape[0], len(rows), len(rows)), fill, dtype=source.dtype)
        target[:, good[:, None], good[None, :]] = source[:, rows[good, None], rows[None, good]]
        result[key] = target
    for key in ["pearson_r", "pair_n"]:
        source = features[key]
        target = np.zeros((len(rows), len(rows)), dtype=source.dtype)
        target[np.ix_(good, good)] = source[np.ix_(rows[good], rows[good])]
        result[key] = target
    return result


def activity_graph(mapped, neighbors=8):
    """A label-free graph shared by EVERY metric and beta, including the null."""
    r = np.abs(np.nan_to_num(mapped["pearson_r"]))
    q = mapped["quality"][0]
    n = len(r)
    mask = np.zeros((n, n), bool)
    for i in range(n):
        ids = np.flatnonzero((q[i] > 0) & (np.arange(n) != i))
        # Stable row order breaks exact ties; no identity annotations are read.
        order = ids[np.argsort(-r[i, ids], kind="stable")]
        mask[i, order[:neighbors]] = True
    mask |= mask.T
    np.fill_diagonal(mask, False)
    return mask


def fit_pair_templates(records, labels, *, exclude_groups=(), settings=None):
    """One scalar vector per named identity pair and independent training worm."""
    cfg = settings or PairSettings()
    cfg.validate()
    labels = list(labels)
    lookup = {n: i for i, n in enumerate(labels)}
    excluded = set(exclude_groups)
    eligible_records = [r for r in records if r["group_id"] not in excluded]
    groups = [r["group_id"] for r in eligible_records]
    if len(set(groups)) != len(groups):
        raise ValueError("Repeated recording alias in pair template fit.")
    conditions = sorted(set(r["condition"] for r in eligible_records))
    f, k, c = len(METRICS), len(labels), len(conditions)
    sums = np.zeros((c+1, f, k, k))
    squares = sums.copy()
    weights = sums.copy()
    counts = np.zeros(sums.shape, np.int32)
    measurement = sums.copy()
    bg_rows = []
    contributions = []
    for record in eligible_records:
        names = np.asarray(record["reference_names"]).astype(str)
        named = np.flatnonzero(np.isin(names, labels))
        if len(np.unique(names[named])) != len(named):
            raise ValueError("Training names must be exact and unique in a worm.")
        ids = np.array([lookup[names[i]] for i in named], int)
        if len(ids) < 2:
            continue
        a = record["arrays"]
        x = a["values"][:, named[:, None], named[None, :]]
        q = a["quality"][:, named[:, None], named[None, :]]
        v = a["variance"][:, named[:, None], named[None, :]]
        cidx = conditions.index(record["condition"])+1
        for field in range(f):
            good = (q[field] > 0) & np.isfinite(v[field])
            w = np.where(good, q[field], 0.)
            tri = np.triu(good, 1)
            if tri.any():
                z = x[field][tri]
                ww = w[tri]
                bg_rows.append((field, float(np.average(z, weights=ww)),
                                float(np.average(z*z, weights=ww))))
            ix = np.ix_(ids, ids)
            for index in [0, cidx]:
                sums[index, field][ix] += w*x[field]
                squares[index, field][ix] += w*x[field]**2
                weights[index, field][ix] += w
                measurement[index, field][ix] += np.where(good, w*np.where(good, v[field], 0), 0)
                counts[index, field][ix] += good
        contributions.append(dict(group_id=record["group_id"], condition=record["condition"],
                                  named_neurons=len(ids)))
    if not contributions:
        raise ValueError("No training identity pairs.")
    bg_mu, bg_var = np.zeros(f), np.ones(f)
    for field in range(f):
        vals = [r for r in bg_rows if r[0] == field]
        if vals:
            bg_mu[field] = np.mean([v[1] for v in vals])
            bg_var[field] = max(np.mean([v[2] for v in vals])-bg_mu[field]**2, .04)
    bg_mu[-1] = np.clip(bg_mu[-1], .02, .98)
    mean = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
    observed_var = np.maximum(
        np.divide(squares, weights, out=np.zeros_like(squares), where=weights > 0)-mean**2, 0)
    measured_var = np.divide(measurement, weights, out=np.zeros_like(measurement), where=weights > 0)
    latent_var = np.maximum(observed_var-measured_var, cfg.variance_floor)
    pooled_mu = ((weights[0]*mean[0]+cfg.shrinkage*bg_mu[:, None, None])
                 /(weights[0]+cfg.shrinkage))
    pooled_var = ((weights[0]*latent_var[0]+cfg.shrinkage*bg_var[:, None, None])
                  /(weights[0]+cfg.shrinkage)+cfg.variance_floor)
    pooled_var *= 1+1/(weights[0]+cfg.shrinkage)
    conditional_mu, conditional_var = [], []
    for index in range(1, c+1):
        w = weights[index]/(weights[index]+cfg.condition_shrinkage)
        mu = w*mean[index]+(1-w)*pooled_mu
        var = (w*(latent_var[index]+(mean[index]-mu)**2)
               +(1-w)*(pooled_var+(pooled_mu-mu)**2)+cfg.variance_floor)
        conditional_mu.append(mu)
        conditional_var.append(var)
    mask = counts[0] >= cfg.min_animals
    for field in mask:
        np.fill_diagonal(field, False)
    result = dict(
        labels=np.asarray(labels), metrics=np.asarray(METRICS), conditions=np.asarray(conditions),
        mean=pooled_mu, variance=pooled_var, support=weights[0],
        animal_count=counts[0], mask=mask,
        condition_mean=np.asarray(conditional_mu), condition_variance=np.asarray(conditional_var),
        condition_support=weights[1:], condition_animal_count=counts[1:],
        background_mean=bg_mu, background_variance=bg_var,
        training_groups=np.asarray(sorted(r["group_id"] for r in contributions)))
    meta = dict(
        settings=asdict(cfg), training_groups=result["training_groups"].tolist(),
        excluded_groups=sorted(excluded), contributions=contributions,
        pooling="one within-worm scalar vector per identity pair and independent animal",
        cross_animal_time_series_compared=False,
        condition_partial_pooling=True, canonical_bilateral_statistics_only=False,
        supported_identity_pairs_per_metric=[int(np.count_nonzero(m)//2) for m in mask])
    return result, meta


class PairTemplateScorer:
    """Torch likelihood ratios of observed same-worm relations for candidate IDs."""
    def __init__(self, saved, condition, *, settings=None, device="cpu"):
        import torch
        self.cfg = settings or PairSettings()
        self.labels = saved["labels"].astype(str).tolist()
        self.device = torch.device(device)
        conditions = saved["conditions"].astype(str).tolist()
        if condition in conditions:
            c = conditions.index(condition)
            mean, var = saved["condition_mean"][c], saved["condition_variance"][c]
        else:
            mean, var = saved["mean"], saved["variance"]
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.var = torch.as_tensor(var, dtype=torch.float32, device=self.device)
        self.bg_mean = torch.as_tensor(saved["background_mean"], dtype=torch.float32, device=self.device)
        self.bg_var = torch.as_tensor(saved["background_variance"], dtype=torch.float32, device=self.device)
        confidence = saved["support"]/(saved["support"]+self.cfg.shrinkage)*saved["mask"]
        self.support_weight = torch.as_tensor(confidence, dtype=torch.float32, device=self.device)
        self.lr = torch.as_tensor(bilateral_identity_mask(self.labels), dtype=torch.float32, device=self.device)

    def _t_logpdf(self, x, mean, var):
        import torch
        nu = self.cfg.student_df
        # var parameter denotes a scale squared, not the t distribution variance.
        return (-.5*torch.log(var)-.5*(nu+1)*torch.log1p((x-mean)**2/(nu*var)))

    def scores(self, family, values, variance, quality):
        """Return E x K x K named-state scores; all missing evidence is exactly zero."""
        import torch
        if family not in FAMILIES:
            raise ValueError("Unknown activity pair family.")
        x = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        v = torch.as_tensor(variance, dtype=torch.float32, device=self.device)
        q = torch.as_tensor(quality, dtype=torch.float32, device=self.device)
        result = torch.zeros((x.shape[1], len(self.labels), len(self.labels)), device=self.device)
        for field in FAMILY_METRICS[family]:
            good = (q[field] > 0) & torch.isfinite(v[field]) & torch.isfinite(x[field])
            vv = torch.where(good, v[field], 0.)[:, None, None]
            z = torch.where(good, x[field], 0.)[:, None, None]
            if family == "bilateral_signed":
                score = torch.tanh(z)*self.lr[None]
            elif family == "bilateral_covariance":
                score = torch.tanh(z)*self.lr[None]
            elif family == "pair_sign":
                p = self.mean[field].clamp(.02, .98)[None]
                bg = self.bg_mean[field].clamp(.02, .98)
                score = (z*torch.log(p/bg)+(1-z)*torch.log((1-p)/(1-bg)))
                score *= self.support_weight[field][None]
            else:
                target = self._t_logpdf(z, self.mean[field][None], self.var[field][None]+vv)
                background = self._t_logpdf(z, self.bg_mean[field], self.bg_var[field]+vv)
                score = (target-background).clamp(-self.cfg.max_log_ratio, self.cfg.max_log_ratio)
                score *= self.support_weight[field][None]
            result += score*torch.where(good, q[field], 0.)[:, None, None]
        result /= len(FAMILY_METRICS[family])
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite activity pair compatibility.")
        return result
