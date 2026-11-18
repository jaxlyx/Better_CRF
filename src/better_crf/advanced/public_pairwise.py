"""Animal-level geometric priors and edge log compatibilities.

Vectors always mean target minus source; coordinates are [AP, DV, LR].
The stored K x K matrices are distribution parameters, not one universal
potential table: a query edge supplies its own distance/order/direction.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PriorSettings:
    min_animals: int = 5
    shrinkage_df: float = 5.
    distance_floor: float = 2.
    beta_pseudocount: float = .5

    def validate(self):
        if (self.min_animals < 2 or self.shrinkage_df <= 0 or self.distance_floor <= 0
                or self.beta_pseudocount <= 0):
            raise ValueError("Invalid support, shrinkage, spatial floor or beta prior.")


def _divide(a, n):
    n = np.asarray(n)
    return np.divide(a, n, out=np.zeros_like(a, dtype=float), where=n > 0)


def fit_pairwise(samples, labels, settings=PriorSettings(), *, excluded_groups=()):
    """One observation per animal/identity pair; unavailable axes stay masked.

    Each sample has group_id, ids, xyz (corrected), raw_xyz and axis_valid.
    All coordinates must have the atlas unit. No missing positions are filled.
    """
    settings.validate()
    samples = list(samples)
    labels = np.asarray(labels, dtype=str)
    if len(set(labels)) != len(labels):
        raise ValueError("Repeated catalog identity.")
    k = len(labels)
    n = np.zeros((k, k), np.int64)
    ds = np.zeros((k, k)); ds2 = ds.copy()
    raw_sum = ds.copy(); raw_sum2 = ds.copy()
    order_n = np.zeros((k, k, 3), np.int64)
    order_sum = np.zeros((k, k, 3))
    vn = n.copy(); vs = np.zeros((k, k, 3)); vs2 = np.zeros((k, k, 3, 3))
    us = np.zeros((k, k, 3))
    node_n = np.zeros(k, np.int64); node_s = np.zeros((k, 3))
    groups = set()
    for sample in samples:
        group = sample["group_id"]
        if group in groups or group in set(excluded_groups):
            raise ValueError("Duplicate or excluded animal group in atlas training: " + group)
        groups.add(group)
        ids = np.asarray(sample["ids"], int)
        xyz, raw = np.asarray(sample["xyz"], float), np.asarray(sample["raw_xyz"], float)
        valid_axis = np.asarray(sample["axis_valid"], bool)
        if (xyz.shape != (len(ids), 3) or raw.shape != xyz.shape or valid_axis.shape != (3,)
                or not np.isfinite(xyz).all() or not np.isfinite(raw).all()
                or len(set(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= k)):
            raise ValueError("Misaligned/invalid/duplicate training identities or coordinates.")
        v = xyz[None, :, :] - xyz[:, None, :]
        d = np.linalg.norm(v, axis=-1)
        rd = np.linalg.norm(raw[None, :, :] - raw[:, None, :], axis=-1)
        pair_ok = (d > 1e-8) & (rd > 1e-8)
        ix = np.ix_(ids, ids)
        n[ix] += pair_ok
        ds[ix] += d * pair_ok; ds2[ix] += d ** 2 * pair_ok
        raw_sum[ix] += rd * pair_ok; raw_sum2[ix] += rd ** 2 * pair_ok
        for axis in np.flatnonzero(valid_axis):
            order_n[..., axis][ix] += pair_ok
            sign = np.where(v[..., axis] > 1e-8, 1., np.where(v[..., axis] < -1e-8, 0., .5))
            order_sum[..., axis][ix] += sign * pair_ok
        if valid_axis.all():
            vn[ix] += pair_ok
            vs[ix] += v * pair_ok[..., None]
            vs2[ix] += v[..., :, None] * v[..., None, :] * pair_ok[..., None, None]
            us[ix] += np.divide(v, d[..., None], out=np.zeros_like(v), where=d[..., None] > 1e-8)
            # For display only; translation/FOV differ and unary use is disabled.
            node_n[ids] += 1; node_s[ids] += xyz
    if not groups:
        raise ValueError("No eligible training groups.")
    mean = _divide(ds, n)
    raw_mean = _divide(raw_sum, n)
    var = _divide(np.maximum(ds2 - _divide(ds * ds, n), 0), np.maximum(n - 1, 0))
    raw_var = _divide(np.maximum(raw_sum2 - _divide(raw_sum * raw_sum, n), 0), np.maximum(n - 1, 0))
    tri = np.triu_indices(k, 1)
    sufficient = n[tri] >= settings.min_animals
    pooled_var = float(np.median(var[tri][sufficient])) if sufficient.any() else settings.distance_floor ** 2
    df = settings.shrinkage_df
    effective_df = np.maximum(n - 1, 0)
    regularized = (effective_df * var + df * pooled_var) / (effective_df + df) + settings.distance_floor ** 2
    predictive = regularized * (1 + _divide(np.ones_like(mean), n))
    order = (order_sum + settings.beta_pseudocount) / (order_n + 2 * settings.beta_pseudocount)
    mu = _divide(vs, vn[..., None])
    scatter = vs2 - _divide(vs[..., :, None] * vs[..., None, :], vn[..., None, None])
    cov = _divide(scatter, np.maximum(vn - 1, 0)[..., None, None])
    cov = .5 * (cov + np.swapaxes(cov, -1, -2))
    vector_supported = vn[tri] >= settings.min_animals
    diagonal = np.diagonal(cov, axis1=-2, axis2=-1)
    global_diag = (np.median(diagonal[tri][vector_supported], axis=0) if vector_supported.any()
                   else np.full(3, settings.distance_floor ** 2))
    global_diag = np.maximum(global_diag, 0)
    cov_reg = ((np.maximum(vn - 1, 0)[..., None, None] * cov + df * np.diag(global_diag))
               / (np.maximum(vn - 1, 0)[..., None, None] + df)
               + settings.distance_floor ** 2 * np.eye(3))
    cov_pred = cov_reg * (1 + _divide(np.ones_like(mean), vn))[..., None, None]
    arrays = {
        "labels": labels, "pair_count": n, "distance_mean": mean,
        "distance_sd_observed": np.sqrt(var), "distance_var_predictive": predictive,
        "raw_distance_mean": raw_mean, "raw_distance_sd_observed": np.sqrt(raw_var),
        "distance_mask": n >= settings.min_animals, "distance_weight": _divide(n, n + df),
        "order_count": order_n, "order_probability": order,
        "order_mask": order_n >= settings.min_animals, "order_weight": _divide(order_n, order_n + df),
        "direction_count": vn, "direction_mean": _divide(us, vn[..., None]),
        "direction_mask": vn >= settings.min_animals, "direction_weight": _divide(vn, vn + df),
        "displacement_mean": mu, "displacement_cov_observed": cov,
        "displacement_cov_predictive": cov_pred, "displacement_precision": np.linalg.inv(cov_pred),
        "centroid_display_only": _divide(node_s, node_n[:, None]), "centroid_count": node_n,
        "sample_count": np.asarray([sum(i in s["ids"] for s in samples) for i in range(k)]),
        "distance_pooled_variance": np.asarray(pooled_var), "displacement_pooled_diagonal": global_diag,
    }
    for key in ["distance_mask", "direction_mask"]:
        np.fill_diagonal(arrays[key], False)
    for axis in range(3):
        np.fill_diagonal(arrays["order_mask"][..., axis], False)
        np.fill_diagonal(arrays["order_probability"][..., axis], .5)
    return arrays


class PairwisePrior:
    def __init__(self, arrays, metadata=None):
        self.arrays = {key: np.asarray(value) for key, value in arrays.items()}
        self.metadata = metadata or {}
        self.labels = self.arrays["labels"].tolist()
        self.K = len(self.labels)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        with np.load(folder / "pairwise_priors.npz", allow_pickle=False) as z:
            arrays = {key: z[key] for key in z.files}
        return cls(arrays, json.loads((folder / "metadata.json").read_text(encoding="utf-8")))

    def subset(self, labels):
        ids = [self.labels.index(name) for name in labels]
        k = self.K
        result = {}
        for key, value in self.arrays.items():
            if key in {"distance_pooled_variance", "displacement_pooled_diagonal"}:
                result[key] = value.copy()
            elif value.ndim >= 2 and value.shape[:2] == (k, k):
                result[key] = value[np.ix_(ids, ids)]
            elif value.ndim and value.shape[0] == k:
                result[key] = value[ids]
            else:
                result[key] = value.copy()
        return PairwisePrior(result, self.metadata)

    def score(self, delta, *, lambda_distance=1., lambda_ap=1., lambda_angle=1.,
              mode="distance_order_angle"):
        """Unnormalized log compatibility; absent/under-supported pairs give zero.

        delta shape (...,3). All weights are exploratory and uncalibrated.
        In displacement mode only lambda_distance scales Mahalanobis energy.
        """
        if mode not in {"distance_order_angle", "displacement"}:
            raise ValueError("Unknown geometric factor mode.")
        if not np.isfinite([lambda_distance, lambda_ap, lambda_angle]).all() or min(
                lambda_distance, lambda_ap, lambda_angle) < 0:
            raise ValueError("Weights must be finite and nonnegative.")
        delta = np.asarray(delta, float)
        if delta.shape[-1:] != (3,) or not np.isfinite(delta).all():
            raise ValueError("Expected finite [...,3] target-minus-source displacements.")
        a = self.arrays
        if mode == "displacement":
            r = delta[..., None, None, :] - a["displacement_mean"]
            q = np.einsum("...kli,klij,...klj->...kl", r, a["displacement_precision"], r)
            return -.5 * lambda_distance * q * a["direction_weight"] * a["direction_mask"]
        d = np.linalg.norm(delta, axis=-1)
        q = (d[..., None, None] - a["distance_mean"]) ** 2 / a["distance_var_predictive"]
        score = -.5 * lambda_distance * q * a["distance_weight"] * a["distance_mask"]
        order = np.sign(delta[..., 0])[..., None, None]
        p = a["order_probability"][..., 0]
        # An AP tie is uninformative in either direction, including at inference.
        ap = np.where(order > 0, np.log(2 * p), np.where(order < 0, np.log(2 * (1 - p)), 0.))
        score += lambda_ap * ap * a["order_weight"][..., 0] * a["order_mask"][..., 0]
        unit = np.divide(delta, d[..., None], out=np.zeros_like(delta), where=d[..., None] > 1e-8)
        angular = np.einsum("...j,klj->...kl", unit, a["direction_mean"])
        score += lambda_angle * angular * a["direction_weight"] * a["direction_mask"]
        return score

    def torch_score(self, delta, **kwargs):
        """Same factors on the model's torch device, without a dense N x N x K x K tensor."""
        import torch
        distance_weight = kwargs.pop("lambda_distance", 1.)
        ap_weight = kwargs.pop("lambda_ap", 1.)
        angle_weight = kwargs.pop("lambda_angle", 1.)
        mode = kwargs.pop("mode", "distance_order_angle")
        if kwargs or mode not in {"distance_order_angle", "displacement"}:
            raise ValueError("Invalid torch factor options.")
        if not np.isfinite([distance_weight, ap_weight, angle_weight]).all() or min(
                distance_weight, ap_weight, angle_weight) < 0:
            raise ValueError("Weights must be finite and nonnegative.")
        if delta.shape[-1:] != (3,) or not torch.isfinite(delta).all():
            raise ValueError("Expected finite [...,3] target-minus-source displacements.")
        key = (str(delta.device), delta.dtype)
        if getattr(self, "_torch_key", None) != key:
            self._torch_arrays = {
                name: torch.as_tensor(value, device=delta.device,
                                      dtype=torch.bool if value.dtype.kind == "b" else delta.dtype)
                for name, value in self.arrays.items() if value.dtype.kind not in "US"}
            self._torch_key = key
        a = self._torch_arrays
        if mode == "displacement":
            r = delta[..., None, None, :] - a["displacement_mean"]
            q = torch.einsum("...kli,klij,...klj->...kl", r, a["displacement_precision"], r)
            return -.5 * distance_weight * q * a["direction_weight"] * a["direction_mask"]
        d = torch.linalg.vector_norm(delta, dim=-1)
        q = (d[..., None, None] - a["distance_mean"]).square() / a["distance_var_predictive"]
        score = -.5 * distance_weight * q * a["distance_weight"] * a["distance_mask"]
        order = delta[..., 0, None, None]
        p = a["order_probability"][..., 0]
        ap = torch.where(order > 0, torch.log(2 * p),
                         torch.where(order < 0, torch.log(2 * (1 - p)), 0.))
        score += ap_weight * ap * a["order_weight"][..., 0] * a["order_mask"][..., 0]
        unit = torch.where(d[..., None] > 1e-8, delta / d[..., None].clamp_min(1e-8), 0.)
        score += angle_weight * torch.einsum("...j,klj->...kl", unit, a["direction_mean"]) * (
            a["direction_weight"] * a["direction_mask"])
        return score
