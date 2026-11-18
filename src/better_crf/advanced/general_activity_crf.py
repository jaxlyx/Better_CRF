"""A shared, label-free activity graph for comparing general pairwise factors.

The null model and all nonzero factors use exactly the same graph. Original
geometric factors and degree normalization are copied without alteration.
"""
from __future__ import annotations

import numpy as np
import torch

from .general_activity_pairs import PairSettings, PairTemplateScorer, activity_graph
from .geometric_prior_crf import GeometricPriorBP


class GeneralActivityBP(GeometricPriorBP):
    def __init__(self, prior, xyz, node_scores, anchors, mapped_pairs, pair_template,
                 condition, *, settings=None, weights=None, neighbors=24,
                 device=None, cache_limit_mb=8192):
        super().__init__(prior, xyz, node_scores, anchors, weights=weights,
                         neighbors=neighbors, device=device, cache_limit_mb=0)
        if self.weights.pair_strength <= 0:
            raise ValueError("A positive geometric pair strength is required.")
        self.pair_settings = settings or PairSettings()
        if mapped_pairs["values"].shape[1:] != (self.N, self.N):
            raise ValueError("Activity pair rows must match the structural query.")
        self.mapped_pairs = mapped_pairs
        self.geometry_mask = torch.zeros((self.N, self.N), dtype=torch.bool, device=self.device)
        self.geometry_mask[self.src, self.dst] = True
        geom_scale = torch.zeros((self.N, self.N), device=self.device)
        geom_scale[self.src, self.dst] = self.edge_scale
        self.original_geometry_edges = self.E
        observed_graph = activity_graph(mapped_pairs, self.pair_settings.activity_neighbors)
        self.activity_mask = torch.as_tensor(observed_graph, device=self.device)
        degree = self.activity_mask.sum(1).clamp_min(1).float()
        self.src, self.dst = torch.where(self.geometry_mask | self.activity_mask)
        self.E = len(self.src)
        indices = torch.full((self.N, self.N), -1, dtype=torch.long, device=self.device)
        indices[self.src, self.dst] = torch.arange(self.E, device=self.device)
        self.reverse = indices[self.dst, self.src]
        self.edge_scale = geom_scale[self.src, self.dst]
        self.edge_is_geometric = self.geometry_mask[self.src, self.dst]
        self.activity_scale = (self.activity_mask[self.src, self.dst]
                               /torch.sqrt(degree[self.src]*degree[self.dst]))
        self.activity_undirected_edges = int(observed_graph.sum()//2)
        source, target = self.src.cpu().numpy(), self.dst.cpu().numpy()
        self.observed_values = mapped_pairs["values"][:, source, target]
        self.observed_variance = mapped_pairs["variance"][:, source, target]
        self.observed_quality = mapped_pairs["quality"][:, source, target]
        self.scorer = PairTemplateScorer(
            pair_template, condition, settings=self.pair_settings, device=self.device)
        if self.scorer.labels != self.labels:
            raise ValueError("Activity template identity columns differ from geometry.")
        estimate = 3*self.E*self.K*self.K*4
        available = (torch.cuda.mem_get_info(self.device)[0]*.6
                     if self.device.type == "cuda" else cache_limit_mb*1024**2)
        if estimate > min(cache_limit_mb*1024**2, available):
            raise MemoryError("Factor cache exceeds budget; reduce graph degree or raise cache limit.")
        self.geometry_factors = torch.empty(
            (self.E, self.K, self.K), dtype=torch.float32, device=self.device)
        for start in range(0, self.E, 128):
            end = min(start+128, self.E)
            geom = super().compute_factors(start, end)
            self.geometry_factors[start:end] = geom*self.edge_is_geometric[start:end, None, None]
        self.activity_factors = torch.zeros_like(self.geometry_factors)
        self.factors = self.geometry_factors.clone()
        self.family, self.beta = "null", 0.

    @torch.no_grad()
    def set_family(self, family):
        if family == self.family:
            return
        self.activity_factors.zero_()
        if family != "null":
            for start in range(0, self.E, 128):
                end = min(start+128, self.E)
                scores = self.scorer.scores(
                    family, self.observed_values[:, start:end],
                    self.observed_variance[:, start:end], self.observed_quality[:, start:end])
                self.activity_factors[start:end, :self.named_K, :self.named_K] = (
                    scores*self.activity_scale[start:end, None, None])
        self.family = family
        self.set_strength(self.beta)

    @torch.no_grad()
    def set_strength(self, beta):
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("Activity pair weight must be finite and nonnegative.")
        self.beta = float(beta)
        self.factors.copy_(self.geometry_factors)
        if beta:
            self.factors.add_(self.activity_factors, alpha=float(beta))

    def infer(self, **kwargs):
        prediction, top5, diag, beliefs = super().infer(**kwargs)
        diag.update(
            activity_pair_family=self.family, activity_pair_beta=self.beta,
            activity_undirected_edges=self.activity_undirected_edges,
            original_geometry_directed_edges=self.original_geometry_edges,
            all_models_share_activity_graph=True,
            geometry_factors_and_normalization_retained=True,
            cross_animal_traces_compared=False)
        return prediction, top5, diag, beliefs
