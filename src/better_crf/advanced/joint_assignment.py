"""Full-score, capacity-constrained inference for the frozen neuronal CRF.

Each undirected factor occurs ONCE. Named states have capacity one, the last
state is repeatable unknown, and hard domains include all declared anchors.
No identity truth or evaluation metadata is accepted by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class AssignmentProblem:
    unary: np.ndarray
    edges: np.ndarray
    factors: np.ndarray
    allowed: np.ndarray
    labels: tuple[str, ...]

    def __post_init__(self):
        self.unary = np.asarray(self.unary, dtype=np.float64)
        self.edges = np.asarray(self.edges, dtype=np.int64).reshape(-1, 2)
        self.factors = np.asarray(self.factors)
        self.allowed = np.asarray(self.allowed, dtype=bool)
        self.n, self.k = self.unary.shape
        self.unknown = self.k - 1
        if (self.allowed.shape != self.unary.shape
                or self.factors.shape != (len(self.edges), self.k, self.k)
                or len(self.labels) != self.k
                or len(set(self.labels)) != self.k
                or not np.isfinite(self.unary).all()
                or not np.isfinite(self.factors).all()
                or not self.allowed.any(axis=1).all()):
            raise ValueError("Invalid assignment problem.")
        if (np.any(self.edges < 0) or np.any(self.edges >= self.n)
                or np.any(self.edges[:, 0] >= self.edges[:, 1])
                or len(np.unique(self.edges, axis=0)) != len(self.edges)):
            raise ValueError("Edges must be distinct canonical undirected pairs.")
        self.edge_index = np.full((self.n, self.n), -1, dtype=np.int64)
        self.edge_index[self.edges[:, 0], self.edges[:, 1]] = np.arange(len(self.edges))
        self.edge_index[self.edges[:, 1], self.edges[:, 0]] = np.arange(len(self.edges))
        self.free = np.flatnonzero(self.allowed.sum(axis=1) > 1)
        self.move_backend = "cpu"
        self._candidate_rows = {}

    @classmethod
    def from_engine(cls, engine, *, symmetry_atol=3e-5, chunk=64):
        """Audit both directed representations, then average their roundoff."""
        src = engine.src.cpu().numpy()
        dst = engine.dst.cpu().numpy()
        indices = np.flatnonzero(src < dst)
        factors = np.empty((len(indices), engine.K, engine.K), dtype=np.float32)
        import torch
        asymmetry = 0.
        for start in range(0, len(indices), chunk):
            ids = torch.as_tensor(indices[start:start+chunk], device=engine.device)
            reverse = engine.reverse[ids]
            if engine.factors is None:
                # Existing geometric inference may compute factors on demand.
                forward = torch.stack([
                    engine.compute_factors(int(i), int(i)+1)[0] for i in ids.tolist()])
                backward = torch.stack([
                    engine.compute_factors(int(i), int(i)+1)[0] for i in reverse.tolist()])
            else:
                forward, backward = engine.factors[ids], engine.factors[reverse]
            backward = backward.transpose(1, 2)
            asymmetry = max(asymmetry, float((forward-backward).abs().max().item()))
            factors[start:start+len(ids)] = ((forward+backward)*.5).cpu().numpy()
        if asymmetry > symmetry_atol:
            raise ValueError(f"Directed pair factors disagree: {asymmetry:g}.")
        problem = cls(engine.unary_np.copy(), np.c_[src[indices], dst[indices]],
                      factors, engine.allowed_np.copy(),
                      tuple(engine.labels) + ("__unassigned__",))
        problem.import_audit = dict(
            directed_edges=len(src), undirected_edges=len(indices),
            max_reverse_discrepancy=asymmetry,
            symmetry_atol=symmetry_atol, undirected_factor_count=1,
            canonical_factor="mean of reciprocal transposes; float32 roundoff only")
        problem.move_backend = str(engine.device)
        return problem

    def indices(self, names):
        lookup = {name: i for i, name in enumerate(self.labels)}
        return np.asarray([lookup[str(name)] for name in names], dtype=np.int64)

    def names(self, y):
        return np.asarray(self.labels)[np.asarray(y, dtype=int)].tolist()

    def validate(self, y):
        y = np.asarray(y, dtype=np.int64)
        if y.shape != (self.n,) or np.any(y < 0) or np.any(y >= self.k):
            raise ValueError("Invalid assignment dimensions or state.")
        if not self.allowed[np.arange(self.n), y].all():
            raise ValueError("Assignment violates a hard domain or anchor.")
        named = y[y != self.unknown]
        if len(named) != len(np.unique(named)):
            raise ValueError("Assignment repeats a named identity.")
        return y

    def score_parts(self, y):
        y = self.validate(y)
        node = float(self.unary[np.arange(self.n), y].sum(dtype=np.float64))
        edge = float(self.factors[np.arange(len(self.edges)),
                                  y[self.edges[:, 0]], y[self.edges[:, 1]]].sum(
                                      dtype=np.float64))
        return dict(unary=node, pairwise=edge, total=node+edge)

    def score(self, y):
        return self.score_parts(y)["total"]

    def linear_assignment(self, node_scores=None):
        u = self.unary if node_scores is None else np.asarray(node_scores, float)
        u = np.where(self.allowed, u, -np.inf)
        rectangular = np.c_[u[:, :-1], np.repeat(u[:, -1:], self.n, axis=1)]
        rows, cols = linear_sum_assignment(-rectangular)
        y = np.full(self.n, self.unknown, dtype=np.int64)
        y[rows] = np.minimum(cols, self.unknown)
        self.validate(y)
        return y, float(u[np.arange(self.n), y].sum())

    def fields(self, y):
        """U_i(k) + all incident factors evaluated against current neighbours."""
        y = self.validate(y)
        values = self.unary.copy()
        for e, (i, j) in enumerate(self.edges):
            values[i] += self.factors[e, :, y[j]]
            values[j] += self.factors[e, y[i], :]
        return values

    def pair_values(self, i, j, a, b):
        i, j, a, b = np.broadcast_arrays(i, j, a, b)
        index = self.edge_index[i, j]
        result = np.zeros(index.shape, dtype=np.float64)
        good = index >= 0
        result[good] = self.factors[index[good],
                                   np.where(i < j, a, b)[good],
                                   np.where(i < j, b, a)[good]]
        return result

    def move_gains(self, y, rows, states, *, fields=None):
        """Exact batched score changes, correcting every internal edge once."""
        rows, states = np.asarray(rows, int), np.asarray(states, int)
        if rows.shape != states.shape or rows.ndim != 2:
            raise ValueError("Expected one row/state vector per proposed move.")
        values = self.fields(y) if fields is None else fields
        from .move_acceleration import accelerated_gains
        accelerated = accelerated_gains(self, y, rows, states, values)
        if accelerated is not None:
            return accelerated
        old = y[rows]
        gain = (values[rows, states]-values[rows, old]).sum(axis=1)
        for a in range(rows.shape[1]):
            for b in range(a+1, rows.shape[1]):
                i, j = rows[:, a], rows[:, b]
                gain += (
                    self.pair_values(i, j, states[:, a], states[:, b])
                    - self.pair_values(i, j, states[:, a], old[:, b])
                    - self.pair_values(i, j, old[:, a], states[:, b])
                    + self.pair_values(i, j, old[:, a], old[:, b]))
        gain[~self.allowed[rows, states].all(axis=1)] = -np.inf
        return gain

    def candidate_rows(self, size):
        """Reuse the same complete lexicographic pair/triple neighborhoods."""
        if size not in self._candidate_rows:
            rows = np.asarray(list(itertools.combinations(self.free, size)), int).reshape(-1, size)
            rows.flags.writeable = False
            self._candidate_rows[size] = rows
        return self._candidate_rows[size]


def local_improvement(problem, initial, *, max_moves=200, tolerance=1e-6,
                      triple_cycles=True, callback=None):
    """Best-improving singles, all swaps, and all three-identity cycles.

    Singles can use every currently unused named state or repeatable unknown.
    No truth-dependent neighbourhood, label pruning, or confidence filtering.
    Termination certifies only this explicitly enumerated move neighbourhood.
    """
    started = time.perf_counter()
    y = problem.validate(initial).copy()
    before = problem.score(y)
    fields = problem.fields(y)
    free = problem.free
    pairs = problem.candidate_rows(2)
    triples = problem.candidate_rows(3) \
        if triple_cycles else np.empty((0, 3), int)
    trace, stationary = [], False
    value = before
    for iteration in range(max_moves+1):
        occupied = np.bincount(y[y != problem.unknown], minlength=problem.k).astype(bool)
        available = ~occupied
        available[problem.unknown] = True
        singleton = fields-fields[np.arange(problem.n), y, None]
        singleton[~problem.allowed | ~available[None, :]] = -np.inf
        singleton[np.setdiff1d(np.arange(problem.n), free)] = -np.inf
        row, state = np.unravel_index(np.argmax(singleton), singleton.shape)
        best = float(singleton[row, state])
        best_rows, best_states, kind = np.array([row]), np.array([state]), "single"
        if len(pairs):
            states = y[pairs[:, ::-1]]
            gain = problem.move_gains(y, pairs, states, fields=fields)
            index = int(np.argmax(gain))
            if gain[index] > best:
                best = float(gain[index])
                best_rows, best_states, kind = pairs[index], states[index], "swap"
        if len(triples):
            for permutation in [(1, 2, 0), (2, 0, 1)]:
                states = y[triples[:, permutation]]
                gain = problem.move_gains(y, triples, states, fields=fields)
                index = int(np.argmax(gain))
                if gain[index] > best:
                    best = float(gain[index])
                    best_rows, best_states, kind = triples[index], states[index], "cycle3"
        if best <= tolerance:
            stationary = True
            break
        if iteration == max_moves:
            break
        old_states = y[best_rows].copy()
        proposal = y.copy()
        proposal[best_rows] = best_states
        exact = problem.score(proposal)
        discrepancy = exact-value-best
        if abs(discrepancy) > 1e-5*(1+abs(best)):
            raise AssertionError(f"Incremental score drift: {discrepancy:g}.")
        if exact <= value+tolerance:
            raise AssertionError("A local move did not improve the original score.")
        for i, old, new in zip(best_rows, old_states, best_states):
            for e in np.flatnonzero((problem.edges == i).any(axis=1)):
                a, b = problem.edges[e]
                j = b if a == i else a
                first, second = (
                    (problem.factors[e, new, :], problem.factors[e, old, :])
                    if a == i else
                    (problem.factors[e, :, new], problem.factors[e, :, old]))
                fields[j] += np.subtract(first, second, dtype=np.float64)
        y = proposal
        trace.append(dict(
            move=iteration+1, kind=kind, rows=best_rows.tolist(),
            old_states=old_states.tolist(), new_states=best_states.tolist(),
            gain=exact-value, score=exact))
        value = exact
        if callback is not None:
            callback(trace[-1])
    problem.validate(y)
    np.testing.assert_allclose(fields, problem.fields(y), atol=2e-5, rtol=1e-7)
    return y, dict(
        initial_score=before, final_score=problem.score(y), gain=problem.score(y)-before,
        moves=len(trace), stationary_in_enumerated_neighbourhood=stationary,
        stopping_reason="no improving allowed move" if stationary else "move budget",
        changed_rows=int(np.sum(y != initial)), seconds=time.perf_counter()-started,
        searched_unused_named_states=True, searched_repeatable_unknown=True,
        searched_all_pairs=True, searched_all_three_cycles=triple_cycles,
        trace=trace)


def dual_decomposition(problem, initial, *, iterations=160, alpha=.8,
                       refine_every=40, device="cpu", chunk=96):
    """Full-domain Lagrangian upper bounds plus unique feasible primal solves.

    Matching subproblem: U - sum(lambda). Edge subproblem: V + lambda_i +
    lambda_j. Their independent maxima upper-bound the same original score.
    Float64 arithmetic is used; reported bounds include a numerical pad.
    """
    import torch
    started = time.perf_counter()
    best = problem.validate(initial).copy()
    lower = problem.score(best)
    u = torch.as_tensor(problem.unary, dtype=torch.float64, device=device)
    factors = torch.as_tensor(problem.factors, dtype=torch.float64, device=device)
    allowed = torch.as_tensor(problem.allowed, device=device)
    edges = torch.as_tensor(problem.edges, device=device)
    e_count = len(edges)
    left = torch.zeros((e_count, problem.k), dtype=torch.float64, device=device)
    right = torch.zeros_like(left)
    erange = torch.arange(e_count, device=device)
    named = torch.arange(problem.unknown, device=device)
    upper, trace, converged = float("inf"), [], False
    for step_index in range(iterations):
        adjusted = u.clone()
        adjusted.index_add_(0, edges[:, 0], -left)
        adjusted.index_add_(0, edges[:, 1], -right)
        matching, linear_value = problem.linear_assignment(adjusted.cpu().numpy())
        candidate_value = problem.score(matching)
        if candidate_value > lower+1e-9:
            best, lower = matching.copy(), candidate_value
        if refine_every and (step_index+1) % refine_every == 0:
            candidate, _ = local_improvement(problem, matching, max_moves=80)
            value = problem.score(candidate)
            if value > lower:
                best, lower = candidate, value
        astate = torch.empty(e_count, dtype=torch.long, device=device)
        bstate = torch.empty_like(astate)
        edge_value = 0.
        for start in range(0, e_count, chunk):
            end = min(start+chunk, e_count)
            value = factors[start:end]+left[start:end, :, None]+right[start:end, None, :]
            valid = (allowed[edges[start:end, 0], :, None]
                     & allowed[edges[start:end, 1], None, :])
            value.masked_fill_(~valid, -torch.inf)
            # Globally infeasible duplicate named endpoints can be removed
            # from each edge relaxation without excluding any feasible primal.
            value[:, named, named] = -torch.inf
            maxima, indices = value.flatten(1).max(dim=1)
            astate[start:end] = indices // problem.k
            bstate[start:end] = indices % problem.k
            edge_value += float(maxima.sum().item())
        raw_upper = linear_value+edge_value
        padding = 1e-8*(1+abs(raw_upper)+abs(linear_value)+abs(edge_value)+e_count)
        current_upper = raw_upper+padding
        upper = min(upper, current_upper)
        if upper < lower-1e-7:
            raise AssertionError("Dual bound below a feasible original score.")
        assigned = torch.as_tensor(matching, device=device)
        mismatch = int((astate != assigned[edges[:, 0]]).sum().item()
                       + (bstate != assigned[edges[:, 1]]).sum().item())
        trace.append(dict(
            iteration=step_index+1, feasible_score=lower, matching_score=candidate_value,
            current_upper_bound=current_upper, best_upper_bound=upper,
            absolute_gap=max(0., upper-lower), endpoint_disagreements=mismatch,
            seconds=time.perf_counter()-started))
        if mismatch == 0 or upper-lower <= 1e-6:
            converged = True
            break
        norm2 = 2*mismatch
        rate = alpha / np.sqrt(1+step_index/80)
        step = rate*max(raw_upper-lower, 0.)/norm2
        left[erange, astate] -= step
        left[erange, assigned[edges[:, 0]]] += step
        right[erange, bstate] -= step
        right[erange, assigned[edges[:, 1]]] += step
    final, local = local_improvement(problem, best)
    final_value = problem.score(final)
    if final_value > lower:
        best, lower = final, final_value
    if upper < lower-1e-7:
        raise AssertionError("Final primal exceeds the reported numerical upper bound.")
    return best, dict(
        method="full-domain matching-edge Lagrangian dual decomposition",
        initial_score=problem.score(initial), final_score=lower,
        upper_bound=upper, absolute_gap=max(0., upper-lower),
        relative_gap=max(0., upper-lower)/max(1., abs(lower)),
        numerical_bound=True, arithmetic="float64 with explicit roundoff pad",
        full_candidate_domains=True, hard_named_capacity=1,
        repeatable_unknown=True, global_optimality_gap_closed=converged,
        iterations=len(trace), seconds=time.perf_counter()-started,
        final_local=local, trace=trace)
