"""Sparse 3/4-way factors with explicit reduced candidate domains.

Feature statistics are fitted on within-animal observed identity combinations.
Joint covariance is retained, making these actual clique factors rather than
renamed sums of pair costs. Geometry sources/labels must be training-only.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import time

import numpy as np
from scipy.special import gammaln


def shape_descriptor(points):
    """Two scale-free triangle ratios; five tetra ratios plus signed volume."""
    points = np.asarray(points, float)
    order = points.shape[-2]
    if order not in (3, 4) or points.shape[-1] != 3:
        raise ValueError("Three or four 3D points required.")
    pairs = list(itertools.combinations(range(order), 2))
    distances = np.stack([np.linalg.norm(points[..., j, :]-points[..., i, :], axis=-1)
                          for i, j in pairs], axis=-1)
    valid = np.isfinite(distances).all(axis=-1) & (distances.min(axis=-1) > 1e-6)
    ratios = np.log(np.maximum(distances[..., 1:], 1e-6)
                    /np.maximum(distances[..., :1], 1e-6))
    if order == 4:
        matrix = np.stack([points[..., i, :]-points[..., 0, :] for i in [1, 2, 3]], axis=-1)
        volume = np.linalg.det(matrix)/np.maximum(np.mean(distances**2, axis=-1)**1.5, 1e-12)
        ratios = np.concatenate([ratios, volume[..., None]], axis=-1)
    ratios[~valid] = np.nan
    return ratios


def predictive_gaussian(values, pooled_covariance, *, df=5., floor=.03):
    values = np.asarray(values, float)
    n, d = values.shape
    if n < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite observations required.")
    covariance = np.cov(values, rowvar=False).reshape(d, d)
    covariance = ((n-1)*covariance+df*pooled_covariance)/(n-1+df)
    covariance = (covariance+floor**2*np.eye(d))*(1+1/n)
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise AssertionError("Predictive covariance not positive definite.")
    return np.mean(values, axis=0), np.linalg.inv(covariance), float(logdet)


def student_loglikelihood(x, mean, precision, logdet, *, df=5.):
    x = np.asarray(x, float)
    d = x.shape[-1]
    delta = x-mean
    q = np.einsum("...i,ij,...j->...", delta, precision, delta)
    return (gammaln((df+d)/2)-gammaln(df/2)-.5*d*np.log(df*np.pi)
            -.5*logdet-.5*(df+d)*np.log1p(np.maximum(q, 0.)/df))


class ShapeTemplate:
    def __init__(self, clouds, *, orientation_valid=None, min_animals=5, seed=20261113,
                 null_samples=2000, clip_score=3., volume_floor=.03):
        self.clouds = np.asarray(clouds, float)
        if self.clouds.ndim != 3 or self.clouds.shape[-1] != 3:
            raise ValueError("Training animal x identity x XYZ required.")
        self.valid_orientation = np.ones(len(clouds), bool) if orientation_valid is None \
            else np.asarray(orientation_valid, bool)
        self.min_animals = min_animals
        self.clip_score = clip_score
        self.volume_floor = volume_floor
        self.cache = {}
        self.null = {}
        rng = np.random.default_rng(seed)
        for order in [3, 4]:
            values = []
            eligible = [i for i, cloud in enumerate(self.clouds)
                        if np.isfinite(cloud).all(axis=1).sum() >= order
                        and (order == 3 or self.valid_orientation[i])]
            if not eligible:
                raise ValueError("No training animals for clique null distribution.")
            for _ in range(null_samples):
                row = int(rng.choice(eligible))
                ids = rng.choice(np.flatnonzero(np.isfinite(self.clouds[row]).all(axis=1)),
                                 order, replace=False)
                descriptor = shape_descriptor(self.clouds[row, ids])
                if (np.isfinite(descriptor).all()
                        and (order == 3 or abs(descriptor[-1]) >= volume_floor)):
                    values.append(descriptor)
            values = np.asarray(values)
            covariance = np.cov(values, rowvar=False)
            self.null[order] = dict(
                covariance=covariance, gaussian=predictive_gaussian(values, covariance),
                observations=len(values))

    def fitted(self, identities):
        key = tuple(map(int, identities))
        if key in self.cache:
            return self.cache[key]
        order = len(key)
        if len(set(key)) != order or max(key) >= self.clouds.shape[1]:
            return None
        points = self.clouds[:, key, :]
        values = shape_descriptor(points)
        valid = np.isfinite(values).all(axis=1)
        if order == 4:
            valid &= self.valid_orientation & (np.abs(values[:, -1]) >= self.volume_floor)
        n = int(valid.sum())
        if n < self.min_animals:
            fitted = None
        else:
            fitted = (n, predictive_gaussian(values[valid], self.null[order]["covariance"]))
        self.cache[key] = fitted
        return fitted

    def score(self, query, identities):
        order = len(identities)
        if (not np.isfinite(query).all()
                or (order == 4 and abs(query[-1]) < self.volume_floor)):
            return 0., 0
        fit = self.fitted(identities)
        if fit is None:
            return 0., 0
        count, parameters = fit
        score = (student_loglikelihood(query, *parameters)
                 -student_loglikelihood(query, *self.null[order]["gaussian"]))
        reliability = count/(count+5.)
        return float(np.clip(score, -self.clip_score, self.clip_score)*reliability), count


@dataclass
class SparseClique:
    nodes: np.ndarray
    domains: tuple[np.ndarray, ...]
    table: np.ndarray
    kind: str
    support: np.ndarray | None = None

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, int)
        self.domains = tuple(np.asarray(v, int) for v in self.domains)
        self.table = np.asarray(self.table, float)
        if len(set(self.nodes)) != len(self.nodes) or len(self.nodes) != len(self.domains):
            raise ValueError("Clique nodes/domains mismatch.")
        if self.table.shape != tuple(map(len, self.domains)) or not np.isfinite(self.table).all():
            raise ValueError("Invalid clique factor table.")
        self.lookup = [{int(state): j for j, state in enumerate(domain)} for domain in self.domains]

    def value(self, y):
        return float(self.table[tuple(self.lookup[j][int(y[i])]
                                      for j, i in enumerate(self.nodes))])

    def proposal_deltas(self, y, rows, states):
        deltas = np.zeros(len(rows))
        affected = np.isin(rows, self.nodes).any(axis=1)
        if not affected.any():
            return deltas
        indices = np.flatnonzero(affected)
        current = np.broadcast_to(y[self.nodes], (len(indices), len(self.nodes))).copy()
        for column, node in enumerate(self.nodes):
            hit = rows[indices] == node
            for move_column in range(rows.shape[1]):
                selected = hit[:, move_column]
                current[selected, column] = states[indices[selected], move_column]
        local = tuple(np.asarray([self.lookup[j][int(state)] for state in current[:, j]])
                      for j in range(len(self.nodes)))
        deltas[indices] = self.table[local]-self.value(y)
        return deltas


def restricted_domains(problem, initial, *, top=7):
    fields = problem.fields(initial)
    domains = []
    for i in range(problem.n):
        permitted = np.flatnonzero(problem.allowed[i])
        selected = permitted[np.argsort(fields[i, permitted])[::-1]][:top].tolist()
        selected.extend([int(initial[i]), problem.unknown])
        domains.append(np.array(sorted(set(selected) & set(permitted)), int))
    return domains


def query_geometry_cliques(xyz, *, max_triangles=50, max_tetrahedra=20, volume_floor=.03):
    xyz = np.asarray(xyz)
    distances = np.linalg.norm(xyz[:, None]-xyz[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    triples, quads = set(), set()
    for i in range(len(xyz)):
        neighbours = np.argsort(distances[i])[:5]
        for rest in itertools.combinations(neighbours, 2):
            triples.add(tuple(sorted((i, *rest))))
        for rest in itertools.combinations(neighbours, 3):
            key = tuple(sorted((i, *rest)))
            value = shape_descriptor(xyz[list(key)])
            if np.isfinite(value).all() and abs(value[-1]) >= volume_floor:
                quads.add(key)
    def span(key):
        points = xyz[list(key)]
        return float(np.max(np.linalg.norm(points[:, None]-points[None], axis=-1))), key
    # Query ROI positions alone define the topology; no true labels are used.
    triples = sorted(triples, key=span)[:max_triangles]
    quads = sorted(quads, key=span)[:max_tetrahedra]
    return triples, quads


def geometry_tables(template, xyz, domains, *, triangles=50, tetrahedra=20):
    triples, quads = query_geometry_cliques(
        xyz, max_triangles=triangles, max_tetrahedra=tetrahedra,
        volume_floor=template.volume_floor)
    cliques = []
    for key in triples+quads:
        query = shape_descriptor(xyz[list(key)])
        local_domains = tuple(domains[i] for i in key)
        table = np.zeros(tuple(map(len, local_domains)))
        support = np.zeros_like(table, int)
        for index in np.ndindex(table.shape):
            identities = [local_domains[j][state] for j, state in enumerate(index)]
            table[index], support[index] = template.score(query, identities)
        if np.any(support >= template.min_animals):
            cliques.append(SparseClique(np.array(key), local_domains, table,
                                        "triangle" if len(key) == 3 else "tetrahedron", support))
    return cliques


def clique_score(problem, cliques, assignment, weights):
    score = problem.score(assignment)
    return score+sum(weights.get(c.kind, 0.)*c.value(assignment) for c in cliques)


def refine_cliques(problem, cliques, domains, initial, weights, *, max_moves=100,
                   tolerance=1e-6):
    """Capacity-preserving local inference for explicit 3/4-way factor tables."""
    started = time.perf_counter()
    y = problem.validate(initial).copy()
    allowed = np.zeros_like(problem.allowed)
    for i, values in enumerate(domains):
        allowed[i, values] = True
    if not allowed[np.arange(problem.n), y].all():
        raise ValueError("Initial solution is outside reduced candidate domains.")
    free = problem.free
    pairs = np.array(list(itertools.combinations(free, 2)), int).reshape(-1, 2)
    triples = np.array(list(itertools.combinations(free, 3)), int).reshape(-1, 3)
    initial_score = value = clique_score(problem, cliques, y, weights)
    trace, stationary = [], False
    for iteration in range(max_moves+1):
        fields = problem.fields(y)
        occupied = set(y)-{problem.unknown}
        rows_list, states_list = [], []
        for i in free:
            for state in domains[i]:
                if state != y[i] and (state not in occupied or state == problem.unknown):
                    rows_list.append([i])
                    states_list.append([state])
        batches = []
        if rows_list:
            batches.append((np.asarray(rows_list), np.asarray(states_list)))
        for rows, permutations in [(pairs, [(1, 0)]), (triples, [(1, 2, 0), (2, 0, 1)])]:
            for permutation in permutations:
                states = y[rows[:, permutation]]
                mask = allowed[rows, states].all(axis=1) & (states != y[rows]).any(axis=1)
                if mask.any():
                    batches.append((rows[mask], states[mask]))
        best, best_rows, best_states = -np.inf, None, None
        for rows, states in batches:
            gain = problem.move_gains(y, rows, states, fields=fields)
            for clique in cliques:
                weight = weights.get(clique.kind, 0.)
                if weight:
                    gain += weight*clique.proposal_deltas(y, rows, states)
            index = int(np.argmax(gain))
            if gain[index] > best:
                best, best_rows, best_states = float(gain[index]), rows[index], states[index]
        if best <= tolerance:
            stationary = True
            break
        if iteration == max_moves:
            break
        proposal = y.copy()
        proposal[best_rows] = best_states
        exact = clique_score(problem, cliques, proposal, weights)
        if abs(exact-value-best) > 1e-5*(1+abs(best)) or exact <= value:
            raise AssertionError("High-order move differs from original clique objective.")
        y = problem.validate(proposal)
        trace.append(dict(rows=best_rows.tolist(), states=best_states.tolist(),
                          gain=exact-value, score=exact))
        value = exact
    return y, dict(
        initial_score=initial_score, final_score=value, gain=value-initial_score,
        higher_order_score=sum(weights.get(c.kind, 0.)*c.value(y) for c in cliques),
        pairwise_base_score=problem.score(y), moves=len(trace),
        stationary_in_reduced_neighbourhood=stationary,
        candidate_domain_scope="recorded reduced domains including initial states",
        original_named_capacity_preserved=True,
        global_full_domain_optimality_claimed=False,
        seconds=time.perf_counter()-started, trace=trace)
