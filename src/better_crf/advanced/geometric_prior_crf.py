"""Masked geometric-prior CRF with an explicit repeatable unassigned state.

The candidate identities and their distribution parameters come from training
animals only. Query inputs contain XYZ and declared anchors, never truth labels.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from .public_pairwise import PairwisePrior

UNASSIGNED = "__unassigned__"


@dataclass(frozen=True)
class GeometricWeights:
    pair_strength: float = 8.
    distance: float = 1.
    ap: float = .5
    angle: float = 4.
    mode: str = "distance_order_angle"
    reject_cost: float = 8.

    def validate(self):
        values = [self.pair_strength, self.distance, self.ap, self.angle, self.reject_cost]
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Finite nonnegative CRF weights required.")
        if self.mode not in {"distance_order_angle", "displacement"}:
            raise ValueError("Invalid geometric factor mode.")


def rigid_anchor_alignment(xyz, anchors, labels, centroid):
    """Rigid least squares with reflection allowed; only declared anchors used."""
    xyz = np.asarray(xyz, float)
    lookup = {name: i for i, name in enumerate(labels)}
    rows = sorted(anchors)
    if len(rows) < 4 or len(set(anchors.values())) != len(rows):
        raise ValueError("At least four distinct, predefined anchors are required.")
    x = xyz[rows]
    y = np.asarray([centroid[lookup[anchors[i]]] for i in rows])
    xc, yc = x.mean(0), y.mean(0)
    if np.linalg.matrix_rank(x - xc) < 3 or np.linalg.matrix_rank(y - yc) < 3:
        raise ValueError("Anchor positions are not noncoplanar.")
    u, _, vt = np.linalg.svd((x - xc).T @ (y - yc))
    matrix = u @ vt
    offset = yc - xc @ matrix
    aligned = xyz @ matrix + offset
    return aligned, dict(matrix=matrix.tolist(), offset=offset.tolist(),
                         anchors={str(i): anchors[i] for i in rows},
                         anchor_residual_um=np.linalg.norm(aligned[rows] - y, axis=1).tolist(),
                         method="orthogonal_Procrustes_declared_anchors_only",
                         full_truth_used=False, scale_fitted=False)


def position_scores(xyz, arrays):
    p = np.asarray(xyz, float)
    residual = p[:, None, :] - arrays["position_mean"][None]
    q = np.einsum("nki,kij,nkj->nk", residual, arrays["position_precision"], residual)
    result = -.5 * q - .5 * arrays["position_logdet"][None]
    supported = arrays["position_count"] >= 2
    result[:, ~supported] = -1e6
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite positional scores.")
    return result


def domains(n, labels, anchors):
    """Unique neuronal labels; the shared unassigned state is never reserved."""
    k = len(labels)
    allowed = np.ones((n, k + 1), bool)
    lookup = {name: i for i, name in enumerate(labels)}
    if len(set(anchors.values())) != len(anchors):
        raise ValueError("Repeated unique identity in anchor inputs.")
    for row, name in anchors.items():
        if not 0 <= row < n or name not in lookup:
            raise ValueError("Invalid anchor row or identity.")
        col = lookup[name]
        allowed[:, col] = False
        allowed[row] = False
        allowed[row, col] = True
    if not allowed.any(1).all():
        raise ValueError("Empty candidate domain.")
    return allowed


def decode(beliefs, labels):
    """Unique named identities plus N exchangeable unassigned slots."""
    values = np.asarray(beliefs)
    n, k = values.shape[0], len(labels)
    if values.shape != (n, k + 1):
        raise ValueError("Expected K named states plus one shared unassigned state.")
    rectangular = np.c_[values[:, :k], np.repeat(values[:, k:k+1], n, axis=1)]
    rows, columns = linear_sum_assignment(-rectangular)
    result = [UNASSIGNED] * n
    for row, col in zip(rows, columns):
        result[int(row)] = labels[int(col)] if col < k else UNASSIGNED
    top5 = [[labels[int(c)] for c in np.argsort(values[i, :k])[::-1][:5]
             if np.isfinite(values[i, int(c)])] for i in range(n)]
    return result, top5


class GeometricPriorBP:
    def __init__(self, prior, xyz, node_scores, anchors, *, weights=None,
                 neighbors=24, device=None, cache_limit_mb=4096):
        self.prior = prior if isinstance(prior, PairwisePrior) else PairwisePrior(prior)
        self.labels = self.prior.labels
        self.weights = weights or GeometricWeights()
        self.weights.validate()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.xyz_np = np.asarray(xyz, float)
        self.N, self.named_K = len(xyz), len(self.labels)
        self.K = self.named_K + 1
        self.anchors = dict(anchors)
        self.neighbors = neighbors
        if self.xyz_np.shape != (self.N, 3) or not np.isfinite(self.xyz_np).all():
            raise ValueError("Invalid query coordinates.")
        scores = np.asarray(node_scores, float)
        if scores.shape != (self.N, self.named_K) or not np.isfinite(scores).all():
            raise ValueError("Invalid query unary matrix.")
        unassigned = scores.max(1) - self.weights.reject_cost
        self.unary_np = np.c_[scores, unassigned]
        self.allowed_np = domains(self.N, self.labels, anchors)
        self.unary = torch.as_tensor(self.unary_np, dtype=torch.float32, device=self.device)
        self.allowed = torch.as_tensor(self.allowed_np, device=self.device)
        self.xyz = torch.as_tensor(self.xyz_np, dtype=torch.float32, device=self.device)
        distance = torch.cdist(self.xyz, self.xyz)
        distance.fill_diagonal_(torch.inf)
        if neighbors is None or neighbors >= self.N - 1:
            mask = ~torch.eye(self.N, dtype=torch.bool, device=self.device)
        else:
            if type(neighbors) is not int or neighbors < 1:
                raise ValueError("Invalid graph degree.")
            nearest = distance.topk(neighbors, largest=False, dim=1).indices
            mask = torch.zeros((self.N, self.N), dtype=torch.bool, device=self.device)
            mask.scatter_(1, nearest, True)
            mask |= mask.T.clone()
            mask.fill_diagonal_(False)
        self.src, self.dst = torch.where(mask)
        self.E = len(self.src)
        reverse = torch.full((self.N, self.N), -1, dtype=torch.long, device=self.device)
        reverse[self.src, self.dst] = torch.arange(self.E, device=self.device)
        self.reverse = reverse[self.dst, self.src]
        degree = mask.sum(1).clamp_min(1).float()
        self.edge_scale = self.weights.pair_strength / torch.sqrt(degree[self.src] * degree[self.dst])
        self.factors = None
        estimate = self.E * self.K * self.K * 4
        available = (torch.cuda.mem_get_info(self.device)[0] * .45
                     if self.device.type == "cuda" else cache_limit_mb * 1024**2)
        if self.weights.pair_strength and estimate <= min(cache_limit_mb * 1024**2, available):
            self.factors = torch.empty((self.E, self.K, self.K), dtype=torch.float32, device=self.device)
            for start in range(0, self.E, 128):
                self.factors[start:start+128] = self.compute_factors(start, min(start+128, self.E))

    def compute_factors(self, start, end):
        w = self.weights
        delta = self.xyz[self.dst[start:end]] - self.xyz[self.src[start:end]]
        values = torch.zeros((end-start, self.K, self.K), device=self.device)
        if w.pair_strength:
            named = self.prior.torch_score(delta, lambda_distance=w.distance,
                                           lambda_ap=w.ap, lambda_angle=w.angle, mode=w.mode)
            values[:, :self.named_K, :self.named_K] = named * self.edge_scale[start:end, None, None]
            diag = torch.arange(self.named_K, device=self.device)
            # Distinct named identities are unique at decoding; discourage local
            # duplicate optima in BP as well. Unknown/unknown remains neutral.
            values[:, diag, diag] = -math.log(1000.)
        return values

    def _beliefs(self, messages, scratch):
        scratch.zero_()
        scratch[self.src, self.dst] = messages
        return (self.unary + scratch.sum(0)).masked_fill(~self.allowed, -torch.inf)

    @torch.no_grad()
    def infer(self, *, max_iter=180, damping=.8, average_after=120,
              check_every=15, stable_checks=3, tolerance=1e-3, edge_chunk=128,
              inference="max_product", return_beliefs=True, progress_callback=None):
        if not 0 <= damping < 1 or not 0 <= average_after < max_iter:
            raise ValueError("Invalid BP damping or averaging budget.")
        if inference not in {"max_product", "sum_product"}:
            raise ValueError("Invalid BP inference.")
        started = time.perf_counter()
        if not self.weights.pair_strength:
            beliefs = self.unary_np.copy()
            beliefs[~self.allowed_np] = -np.inf
            prediction, top5 = decode(beliefs, self.labels)
            return prediction, top5, dict(iterations=0, converged=True,
                                          assignment_stable=True, edges=0,
                                          seconds=time.perf_counter()-started,
                                          method="unary_Hungarian_with_unassigned",
                                          settings=asdict(self.weights)), beliefs
        sender, receiver = self.allowed[self.src], self.allowed[self.dst]
        count = receiver.sum(1, keepdim=True).clamp_min(1)
        denom = receiver.sum().clamp_min(1)
        messages = torch.zeros((self.E, self.K), device=self.device)
        scratch = torch.zeros((self.N, self.N, self.K), device=self.device)
        belief_sum = torch.zeros_like(self.unary)
        samples = 0
        trace, old = [], None
        unchanged, converged = 0, False
        blind = [i for i in range(self.N) if i not in self.anchors]
        for iteration in range(1, max_iter+1):
            scratch.zero_()
            scratch[self.src, self.dst] = messages
            belief = self.unary + scratch.sum(0)
            cavity = (belief[self.src] - messages[self.reverse]).masked_fill(~sender, -torch.inf)
            new = torch.empty_like(messages)
            for start in range(0, self.E, edge_chunk):
                end = min(start + edge_chunk, self.E)
                factor = self.factors[start:end] if self.factors is not None \
                    else self.compute_factors(start, end)
                energy = factor + cavity[start:end, :, None]
                proposed = energy.max(1).values if inference == "max_product" \
                    else torch.logsumexp(energy, dim=1)
                mask = receiver[start:end]
                center = proposed.masked_fill(~mask, 0).sum(1, keepdim=True) / count[start:end]
                proposed = (proposed - center).masked_fill(~mask, 0)
                new[start:end] = damping * messages[start:end] + (1-damping) * proposed
            if iteration > average_after:
                belief_sum += self._beliefs(new, scratch).masked_fill(~self.allowed, 0)
                samples += 1
            if iteration % check_every == 0 or iteration == max_iter:
                difference = (new - messages).masked_fill(~receiver, 0)
                rms = float(torch.sqrt(difference.square().sum() / denom).item())
                beliefs = (belief_sum / samples).masked_fill(~self.allowed, -torch.inf) \
                    if samples else self._beliefs(new, scratch)
                assigned, _ = decode(beliefs.cpu().numpy(), self.labels)
                changes = sum(assigned[i] != old[i] for i in blind) if old is not None else None
                unchanged = unchanged + 1 if changes == 0 else 0
                trace.append(dict(iteration=iteration, message_rms_delta=rms,
                                  assignment_changes=changes, stable_checks=unchanged))
                old = assigned
                converged = rms < tolerance and unchanged >= stable_checks
                if progress_callback is not None:
                    progress_callback(iteration, max_iter)
            messages = new
            if converged:
                break
        final = ((belief_sum/samples).masked_fill(~self.allowed, -torch.inf)
                 if samples else self._beliefs(messages, scratch)).cpu().numpy()
        prediction, top5 = decode(final, self.labels)
        if any(prediction[i] != name for i, name in self.anchors.items()):
            raise AssertionError("A declared anchor changed identity.")
        named = [name for name in prediction if name != UNASSIGNED]
        if len(named) != len(set(named)) or len(prediction) != self.N:
            raise AssertionError("Incomplete or duplicate named assignment.")
        diagnostics = dict(iterations=iteration, converged=converged,
                           assignment_stable=unchanged >= stable_checks,
                           message_delta=trace[-1]["message_rms_delta"],
                           final_assignment_changes=trace[-1]["assignment_changes"],
                           edges=self.E, named_candidates=self.named_K,
                           repeatable_unassigned_state=True, trace=trace,
                           seconds=time.perf_counter()-started,
                           belief_average_samples=samples, weights=asdict(self.weights),
                           inference=inference, damping=damping, max_iter=max_iter,
                           average_after=average_after,
                           decoding="Hungarian on beliefs with repeatable unassigned; approximate CRF inference")
        return prediction, top5, diagnostics, final
