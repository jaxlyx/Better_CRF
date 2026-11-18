"""Small integration API over the unchanged CRF 2.1 inference pipeline."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .advanced.engine import Config21, feature_inputs, load, solve
from .data import Query, default_resource_folder, read_json


@dataclass(frozen=True)
class Config(Config21):
    """Defaults selected on validation animals on 2026-11-18."""
    beta: float = 30.
    activity_unary: float = .125
    pair_strength: float = 10.
    ap: float = 0.
    angle: float = 8.
    reject_cost: float = 11.
    neighbors: int = 16
    learned_weights: tuple = (1., 4., 2.7446454730412317, 4., 1.)


def default_config(resource=None):
    folder = Path(resource) if resource is not None else default_resource_folder()
    return Config(**read_json(folder / "config.json")).validate()


class Model:
    """Load priors once, then predict any number of label-free Query objects."""

    def __init__(self, resource=None, config=None):
        self.resource_folder = Path(resource) if resource is not None else default_resource_folder()
        self.config = (Config(**config) if isinstance(config, dict) else
                       config if config is not None else default_config(self.resource_folder)).validate()
        self.priors = load(self.resource_folder)

    def with_config(self, **overrides):
        """Reuse loaded priors with a modified immutable configuration."""
        other = object.__new__(type(self))
        other.resource_folder, other.priors = self.resource_folder, self.priors
        other.config = replace(self.config, **overrides).validate()
        return other

    def predict(self, query: Query, *, registration="auto"):
        if not isinstance(query, Query):
            raise TypeError("predict expects a Query; use load_query for a file.")
        if registration not in {"auto", "anchors", "blind"}:
            raise ValueError("registration must be auto, anchors or blind.")
        q = query.validate()
        # Sparse higher-order observation banks are deliberately not deployment
        # data. External resource directories may supply them.
        required = []
        if self.config.triangle_weight or self.config.tetrahedron_weight:
            required.append("training_clouds.npz")
        if self.config.activity_clique_weight:
            required.append("activity_group_training.npz")
        for name in required:
            if not (self.resource_folder / name).is_file():
                raise ValueError(f"This optional branch requires {name} in an external resource directory.")
        blind = q.coordinate_frame == "native" and (
            registration == "blind" or (registration == "auto" and len(q.anchors) < 4))
        if blind:
            if q.anchors:
                raise ValueError("A partially anchored native query needs four noncoplanar anchors.")
            from .geometry import registration_poses
            poses = registration_poses(q.xyz, self.priors["positions"]["position_mean"])
            features = feature_inputs(q, self.priors)
            results = [solve(self.priors, replace(q, xyz=p["xyz"], coordinate_frame="AP_DV_LR"),
                             self.config, features=features) for p in poses]
            scores = [r["diagnostics"].get("final_augmented_score",
                      r["diagnostics"]["final_score_parts"]["total"]) for r in results]
            chosen = int(np.argmax(scores))
            result = results[chosen]
            result["pose_hypotheses"] = dict(selected=chosen, joint_scores=scores,
                orientation_verified=False, method="blind rigid hypotheses; no scale fit")
        else:
            result = solve(self.priors, q, self.config)
        result["score"] = result["confidence_features"]["normalised_full_score_margin"]
        result["confidence"] = np.full(len(q.xyz), np.nan)
        return result

    def predict_file(self, input_file, output_folder, **kwargs):
        """CSV/NPZ exports and inference provenance, with the same query schema."""
        from .advanced.interface import predict_file
        return predict_file(input_file, self.resource_folder, output_folder,
                            config=self.config, **kwargs)

    def edit(self, input_file, output_folder, *, port=8765, display_activity=None, **kwargs):
        """Start the local fixed-pose manual editor; returns a running HTTP server."""
        from .advanced.interactive import InteractiveSession
        from .editor.server import start_background
        session = InteractiveSession(input_file, self.resource_folder, output_folder,
                                     config=self.config, **kwargs)
        return start_background(session, port=port, display_activity=display_activity)


def annotate(query, *, resource=None, config=None, registration="auto"):
    return Model(resource, config).predict(query, registration=registration)


def start_editor(input_file, output_folder, *, resource=None, config=None, **kwargs):
    return Model(resource, config).edit(input_file, output_folder, **kwargs)
