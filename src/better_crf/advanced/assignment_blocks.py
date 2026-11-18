"""Exact conditional integer matching on small, truth-free ambiguous blocks.

Named uniqueness is enforced jointly with pair factors. Outside states are
fixed, inside state domains are explicit and recorded. MILP bounds certify only
this CONDITIONAL REDUCED problem, never the entire neuronal CRF.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array


def conditional_milp(problem, initial, rows, domains, *, seconds=3.):
    started = time.perf_counter()
    initial = problem.validate(initial)
    rows = np.asarray(rows, int)
    if len(np.unique(rows)) != len(rows) or not len(rows):
        raise ValueError("Distinct nonempty block required.")
    outside = np.setdiff1d(np.arange(problem.n), rows)
    used = set(initial[outside])-{problem.unknown}
    domains = [np.unique(np.asarray(states, int)) for states in domains]
    if len(domains) != len(rows):
        raise ValueError("One explicit domain per block row required.")
    for row, domain in zip(rows, domains):
        if (not len(domain) or initial[row] not in domain
                or not problem.allowed[row, domain].all()
                or used & set(domain)):
            raise ValueError("Conditional domain infeasible or missing initial state.")
    # Fold only external edges into the block's unary matrix.
    fields = problem.fields(initial)
    for i in rows:
        for j in rows:
            if i == j:
                continue
            fields[i] -= problem.pair_values(
                np.full(problem.k, i), np.full(problem.k, j),
                np.arange(problem.k), np.full(problem.k, initial[j]))
    coefficients = []
    xindex = []
    for i, domain in zip(rows, domains):
        xindex.append(np.arange(len(coefficients), len(coefficients)+len(domain)))
        coefficients.extend(fields[i, domain].tolist())
    binary_count = len(coefficients)
    eq_row, eq_col, eq_value, lower, upper = [], [], [], [], []

    def constraint(indices, values, lo, hi):
        r = len(lower)
        eq_row.extend([r]*len(indices))
        eq_col.extend(np.asarray(indices, int).tolist())
        eq_value.extend(np.asarray(values, float).tolist())
        lower.append(lo)
        upper.append(hi)

    for indices in xindex:
        constraint(indices, np.ones(len(indices)), 1., 1.)
    for state in sorted(set(np.concatenate(domains))-{problem.unknown}):
        indices = [int(xindex[a][b]) for a, domain in enumerate(domains)
                   for b in np.flatnonzero(domain == state)]
        constraint(indices, np.ones(len(indices)), -np.inf, 1.)
    for a, b in itertools.combinations(range(len(rows)), 2):
        edge = problem.edge_index[rows[a], rows[b]]
        if edge < 0:
            continue
        na, nb = len(domains[a]), len(domains[b])
        table = np.asarray(problem.pair_values(
            np.full((na, nb), rows[a]), np.full((na, nb), rows[b]),
            np.broadcast_to(domains[a][:, None], (na, nb)),
            np.broadcast_to(domains[b][None, :], (na, nb))))
        z = np.arange(len(coefficients), len(coefficients)+na*nb).reshape(na, nb)
        coefficients.extend(table.ravel().tolist())
        for k in range(na):
            constraint(np.r_[z[k], xindex[a][k]], np.r_[np.ones(nb), -1.], 0., 0.)
        for k in range(nb):
            constraint(np.r_[z[:, k], xindex[b][k]], np.r_[np.ones(na), -1.], 0., 0.)
    coefficients = np.asarray(coefficients)
    matrix = coo_array((np.asarray(eq_value),
                        (np.asarray(eq_row, np.int32), np.asarray(eq_col, np.int32))),
                       shape=(len(lower), len(coefficients))).tocsc()
    integrality = np.r_[np.ones(binary_count, int),
                        np.zeros(len(coefficients)-binary_count, int)]
    baseline = problem.score(initial)
    # Determine the additive constant using the same restricted energy.
    conditional_initial = sum(fields[i, initial[i]] for i in rows)
    for a, b in itertools.combinations(range(len(rows)), 2):
        conditional_initial += float(problem.pair_values(
            np.array(rows[a]), np.array(rows[b]),
            np.array(initial[rows[a]]), np.array(initial[rows[b]])))
    constant = baseline-conditional_initial
    result = milp(
        -coefficients, integrality=integrality, bounds=Bounds(0., 1.),
        constraints=LinearConstraint(matrix, np.asarray(lower), np.asarray(upper)),
        options=dict(time_limit=float(seconds), mip_rel_gap=1e-8))
    candidate = initial.copy()
    incumbent_valid = result.x is not None
    if incumbent_valid:
        for i, domain, indices in zip(rows, domains, xindex):
            if np.max(result.x[indices]) < 1-1e-5:
                incumbent_valid = False
                break
            candidate[i] = domain[np.argmax(result.x[indices])]
    if incumbent_valid:
        problem.validate(candidate)
        score = problem.score(candidate)
        if abs(score-(-float(result.fun)+constant)) > 1e-5*(1+abs(score)):
            raise AssertionError("Conditional MILP objective differs from original CRF.")
        if score < baseline:
            candidate, score = initial.copy(), baseline
    else:
        candidate, score = initial.copy(), baseline
    bound = getattr(result, "mip_dual_bound", None)
    conditional_upper = None if bound is None else -float(bound)+constant
    if conditional_upper is not None and conditional_upper < score-1e-5:
        raise AssertionError("Conditional integer bound below a feasible score.")
    return candidate, dict(
        solver="scipy.optimize.milp / HiGHS", status=int(result.status),
        message=str(result.message), initial_score=baseline, final_score=score,
        gain=score-baseline, rows=rows.tolist(),
        candidate_domains=[domain.tolist() for domain in domains],
        binary_variables=binary_count, total_variables=len(coefficients),
        constraints=len(lower), incumbent_returned=incumbent_valid,
        conditional_upper_bound=conditional_upper,
        conditional_absolute_gap=None if conditional_upper is None
        else max(0., conditional_upper-score),
        bound_scope="fixed outside assignment and recorded inside candidate domains",
        global_full_CRF_upper_bound=False, seconds=time.perf_counter()-started)


def ambiguous_blocks(problem, y, *, block_size=8, domain_size=8, blocks=8):
    """Build candidate conflicts from conditional fields; never reads truth."""
    y = problem.validate(y)
    fields = problem.fields(y)
    values = np.where(problem.allowed, fields, -np.inf)
    order = np.argsort(values, axis=1)[:, ::-1]
    alternatives = values.copy()
    alternatives[np.arange(problem.n), y] = -np.inf
    uncertainty = values[np.arange(problem.n), y]-alternatives.max(axis=1)
    free = set(map(int, problem.free))
    seeds = sorted(free, key=lambda i: (uncertainty[i], i))
    all_blocks = []
    seen = set()
    for seed in seeds:
        candidates = {seed}
        relevant_labels = set(order[seed, :domain_size]) | {int(y[seed])}
        partners = [i for i in seeds if i != seed]
        partners.sort(key=lambda i: (
            -int(y[i] in relevant_labels),
            -len(set(order[i, :domain_size]) & relevant_labels),
            uncertainty[i], i))
        candidates.update(partners[:block_size-1])
        rows = np.array(sorted(candidates), int)
        key = tuple(rows)
        if key in seen:
            continue
        seen.add(key)
        outside = np.setdiff1d(np.arange(problem.n), rows)
        used = set(y[outside])-{problem.unknown}
        domains = []
        for i in rows:
            selected = [int(state) for state in order[i]
                        if problem.allowed[i, state] and state not in used][:domain_size]
            selected.extend([int(y[i]), problem.unknown])
            domains.append(np.array(sorted({s for s in selected if problem.allowed[i, s]})))
        all_blocks.append((rows, domains))
        if len(all_blocks) >= blocks:
            break
    return all_blocks


def improve_blocks(problem, initial, *, block_size=8, domain_size=8, blocks=8,
                   seconds_per_block=3.):
    """One deterministic ambiguity-block sweep, retaining only full-score gains."""
    started = time.perf_counter()
    y = problem.validate(initial).copy()
    trace = []
    proposals = ambiguous_blocks(problem, y, block_size=block_size,
                                 domain_size=domain_size, blocks=blocks)
    for rows, _ in proposals:
        # Domains are reselected after any accepted move, holding outside fixed.
        fields = problem.fields(y)
        outside = np.setdiff1d(np.arange(problem.n), rows)
        used = set(y[outside])-{problem.unknown}
        domains = []
        for i in rows:
            states = [s for s in np.argsort(fields[i])[::-1]
                      if problem.allowed[i, s] and s not in used][:domain_size]
            domains.append(np.array(sorted(set(states+[y[i], problem.unknown])
                                           & set(np.flatnonzero(problem.allowed[i])))))
        y, diag = conditional_milp(problem, y, rows, domains, seconds=seconds_per_block)
        trace.append(diag)
    return y, dict(
        initial_score=problem.score(initial), final_score=problem.score(y),
        gain=problem.score(y)-problem.score(initial),
        changed_rows=int(np.sum(y != initial)), block_size=block_size,
        domain_size=domain_size, blocks_attempted=len(trace),
        all_block_candidate_domains_explicit=True, truth_used=False,
        global_full_CRF_optimality_proved=False,
        seconds=time.perf_counter()-started, trace=trace)
