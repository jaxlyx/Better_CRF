"""Exact five-component decomposition and learned-weight application."""
import numpy as np
import torch
from .continuous_activity import set_activity_strength

def component_vectors(engine, geometry, activity, assignments):
    y = np.asarray(assignments, int)
    if y.ndim != 2 or y.shape[1] != engine.N:
        raise ValueError("Expected feasible assignment batch.")
    n, named_k = engine.N, engine.named_K
    named = y < named_k
    col = np.minimum(y, named_k-1)
    g = geometry[np.arange(n)[None], col]
    g = np.where(named, g, geometry.max(axis=1)[None]).sum(axis=1)
    a = np.where(named, activity[np.arange(n)[None], col], 0.).sum(axis=1)
    yy = torch.as_tensor(y, device=engine.device)
    edges = torch.arange(engine.E, device=engine.device)[None]
    src, dst = yy[:, engine.src], yy[:, engine.dst]
    geom = (engine.geometry_factors[edges, src, dst].double().sum(axis=1)*.5).cpu().numpy()
    act = (engine.activity_factors[edges, src, dst].double().sum(axis=1)
           *.5*engine.beta).cpu().numpy()
    reject = -engine.weights.reject_cost*np.sum(~named, axis=1)
    return np.c_[g, a, geom, act, reject]

def apply_weights(engine, geometry, activity, theta):
    theta = np.asarray(theta, float)
    if theta.shape != (5,) or theta[0] != 1 or not np.isfinite(theta).all() or np.any(theta <= 0):
        raise ValueError("Positive five-component weights with position fixed at one required.")
    beta = engine.beta
    engine.factors.copy_(engine.geometry_factors*float(theta[2]))
    engine.factors.add_(engine.activity_factors, alpha=float(beta*theta[3]))
    set_activity_strength(engine, geometry, activity, float(theta[1]))
    engine.unary_np[:, -1] = np.asarray(geometry).max(axis=1)-engine.weights.reject_cost*theta[4]
    engine.unary = torch.as_tensor(engine.unary_np, dtype=torch.float32, device=engine.device)
