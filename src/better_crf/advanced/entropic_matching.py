"""Capacitated entropic linear OT inside nonconvex quadratic graph matching.

Row mass is one. Named columns have capacity one, unknown is an unlimited
reservoir, and anchors are hard domains. Linear transport dual bounds are NOT
upper bounds on the original quadratic CRF. No CRF-marginal claim is made.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize, OptimizeResult
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from .joint_assignment import local_improvement


def entropy(t):
    positive = t > 0
    return -float(np.sum(t[positive]*(np.log(t[positive])-1)))


@threadpool_limits.wrap(limits=1, user_api="blas")
def _solve_log_dual(kernel, *, max_iter, tolerance):
    """Convex bound-constrained dual with exact gradient/Hessian.

    A short scaling warm start handles large score ranges. Projected damped
    Newton steps handle nearly singular low-temperature matching components;
    a bounded quasi-Newton fallback retains the original iteration budget.
    """
    n, k = kernel.shape
    v = np.zeros(k-1)
    evaluations = 0

    def stats(named_v):
        nonlocal evaluations
        evaluations += 1
        columns = np.r_[named_v, 0.]
        rows = logsumexp(kernel-columns[None], axis=1)
        plan = np.exp(kernel-rows[:, None]-columns[None])
        return float(rows.sum()+named_v.sum()), 1.-plan[:, :-1].sum(axis=0), plan

    warm = min(50, max_iter//4)
    for _ in range(warm):
        columns = np.r_[v, 0.]
        rows = logsumexp(kernel-columns[None], axis=1)
        v = np.maximum(0., logsumexp(kernel-rows[:, None], axis=0)[:-1])
    updates = 0
    for _ in range(min(200, max_iter-warm)):
        value, gradient, plan = stats(v)
        projected = np.where(v > tolerance, gradient, np.minimum(gradient, 0.))
        if np.max(np.abs(projected), initial=0.) < tolerance:
            break
        active = np.flatnonzero((v > 1e-10) | (gradient < -tolerance))
        if not len(active):
            break
        p = plan[:, active]
        hessian = np.diag(p.sum(axis=0))-p.T@p
        ridge = 1e-9*max(1., float(np.diag(hessian).max(initial=0.)))
        direction = np.zeros_like(v)
        direction[active] = np.linalg.solve(
            hessian+ridge*np.eye(len(active)), -gradient[active])
        direction /= max(1., float(np.max(np.abs(direction), initial=0.))/50.)
        accepted = False
        # The projection can change a Newton direction at the boundary;
        # use a projected gradient direction if its projected step is not descent.
        for proposed in [direction, -gradient/max(1, n)]:
            step = 1.
            for _ in range(40):
                candidate = np.maximum(0., v+step*proposed)
                delta = candidate-v
                descent = float(gradient@delta)
                if descent < 0:
                    trial = stats(candidate)[0]
                    if trial <= value+1e-4*descent+1e-13:
                        v, accepted = candidate, True
                        break
                step *= .5
            if accepted:
                break
        if not accepted:
            break
        updates += 1
    _, gradient, _ = stats(v)
    residual = float(np.max(np.abs(np.where(
        v > tolerance, gradient, np.minimum(gradient, 0.))), initial=0.))
    remaining = max_iter-warm-updates
    fallback = None
    if residual >= tolerance and remaining > 0:
        def objective(value):
            f, g, _ = stats(value)
            return f, g
        fallback = minimize(
            objective, v, jac=True, method="L-BFGS-B", bounds=[(0., None)]*len(v),
            options=dict(maxiter=remaining, gtol=tolerance, ftol=1e-15,
                         maxls=50, maxcor=20))
        v = fallback.x
    return OptimizeResult(
        x=v, nit=warm+updates+(int(fallback.nit) if fallback is not None else 0),
        nfev=evaluations, success=bool(fallback.success) if fallback is not None else True,
        message=str(fallback.message) if fallback is not None else "Projected Newton KKT tolerance reached.",
        scaling_warm_iterations=warm, projected_newton_updates=updates,
        bounded_quasi_newton_fallback=fallback is not None)


def capacitated_entropic_transport(scores, allowed, epsilon, *, max_iter=3000,
                                   tolerance=1e-8):
    scores, allowed = np.asarray(scores, float), np.array(allowed, bool, copy=True)
    n, k = scores.shape
    if (n < 1 or k < 1 or epsilon <= 0 or not np.isfinite(epsilon) or allowed.shape != scores.shape
            or not allowed.any(axis=1).all() or not np.isfinite(scores).all()):
        raise ValueError("Finite scores, positive epsilon, nonempty hard domains required.")
    unknown = k-1
    # The repeatable unknown permits exact feasible repair of numerical residuals.
    fixed = allowed.sum(axis=1) == 1
    if np.any(~allowed[:, unknown] & ~fixed):
        raise ValueError("Every unfixed row must allow the unknown reservoir.")
    # A fixed named row consumes the entire column capacity. These other
    # entries are exactly zero in EVERY feasible plan; remove them before
    # solving so dual multipliers need not diverge to enforce structural zeros.
    # This is an equivalent-domain simplification, not additional pruning.
    reserved = {}
    for i in np.flatnonzero(fixed):
        state = int(np.flatnonzero(allowed[i])[0])
        if state != unknown:
            if state in reserved:
                raise ValueError("Repeated fixed named identity.")
            reserved[state] = int(i)
    before = int(allowed.sum())
    for state, row in reserved.items():
        allowed[np.arange(n) != row, state] = False
    propagated_zeros = before-int(allowed.sum())
    if not allowed.any(axis=1).all():
        raise ValueError("Fixed named capacities leave a row with no feasible state.")
    started = time.perf_counter()
    row_shift = scores.max(axis=1)
    kernel = np.where(allowed, (scores-row_shift[:, None])/epsilon, -np.inf)
    if k == 1:
        fit = OptimizeResult(x=np.empty(0), nit=0, nfev=0, success=True,
                             message="Only the unknown reservoir is present.",
                             scaling_warm_iterations=0, projected_newton_updates=0,
                             bounded_quasi_newton_fallback=False)
    else:
        fit = _solve_log_dual(kernel, max_iter=max_iter, tolerance=tolerance)
    v = np.r_[fit.x, 0.]
    u = logsumexp(kernel-v[None], axis=1)
    raw = np.exp(kernel-u[:, None]-v[None])
    columns = raw.sum(axis=0)
    residual = max(
        float(np.max(np.abs(raw.sum(axis=1)-1))),
        float(np.max(np.maximum(columns[:-1]-1, 0), initial=0.)),
        float(np.max(np.where(v[:-1] > tolerance, np.abs(columns[:-1]-1), 0), initial=0.)))
    t = raw.copy()
    # Restore fixed states exactly, then cap all remaining named columns.
    fixed_names = []
    for i in np.flatnonzero(fixed):
        state = int(np.flatnonzero(allowed[i])[0])
        if state != unknown:
            if state in fixed_names:
                raise ValueError("Repeated fixed named identity.")
            fixed_names.append(state)
            t[:, state] = 0.
        t[i] = 0.
        t[i, state] = 1.
    free = np.flatnonzero(~fixed)
    if len(free):
        if fixed_names:
            t[np.ix_(free, fixed_names)] = 0.
        mass = t[:, :-1].sum(axis=0)
        t[:, :-1] /= np.maximum(mass, 1.)[None]
        mass = t[free, :-1].sum(axis=1)
        t[free, :-1] /= np.maximum(mass, 1.)[:, None]
        t[free, -1] = np.maximum(0., 1-t[free, :-1].sum(axis=1))
    if (not np.allclose(t.sum(axis=1), 1., atol=1e-9)
            or np.any(t[:, :-1].sum(axis=0) > 1+1e-9)
            or np.any(t[~allowed] > 1e-12)):
        raise AssertionError("Transport plan violates capacities or hard domains.")
    objective = float(np.sum(scores*t))+epsilon*entropy(t)
    # Row shifts are constants because every row has unit mass.
    dual = (epsilon*(float(u.sum())+float(v[:-1].sum())+float(raw.sum()))
            +float(row_shift.sum()))
    pad = 1e-8*(1+abs(dual)+abs(objective))
    if dual+pad < objective:
        raise AssertionError("Entropic LINEAR transport dual bound below feasible objective.")
    return t, dict(
        method="nonnegative log-domain linear OT dual via damped projected Newton",
        iterations=int(fit.nit), function_evaluations=int(fit.nfev),
        optimizer_success=bool(fit.success), optimizer_message=str(fit.message),
        scaling_warm_iterations=int(fit.scaling_warm_iterations),
        projected_newton_updates=int(fit.projected_newton_updates),
        bounded_quasi_newton_fallback=bool(fit.bounded_quasi_newton_fallback),
        inner_dense_BLAS_threads=1,
        dual_KKT_residual=residual,
        converged=residual < tolerance,
        exact_capacity_repair_l1=float(np.sum(np.abs(t-raw))),
        primal_entropic_linear_objective=objective,
        linear_transport_upper_bound=dual+pad,
        linear_transport_duality_gap=max(0., dual+pad-objective),
        quadratic_CRF_bound=False, epsilon=float(epsilon),
        fixed_capacity_structural_zeros_propagated=propagated_zeros,
        equivalent_feasible_polytope=True,
        seconds=time.perf_counter()-started)


def entropic_graph_matching(problem, initial, *, epsilon_ratio=.1, iterations=40,
                            device="cpu", refine_candidates=True):
    """Generalised conditional-gradient heuristic with entropic transport steps."""
    import torch
    started = time.perf_counter()
    initial = problem.validate(initial)
    u = torch.as_tensor(problem.unary, dtype=torch.float64, device=device)
    factors = torch.as_tensor(problem.factors, dtype=torch.float64, device=device)
    edges = torch.as_tensor(problem.edges, device=device)
    values = problem.unary[problem.allowed]
    scale = max(float(np.subtract(*np.quantile(values, [.75, .25]))), 1e-6)
    epsilon = float(epsilon_ratio*scale)
    t = np.zeros((problem.n, problem.k))
    t[np.arange(problem.n), initial] = 1.

    def score_gradient(plan):
        tensor = torch.as_tensor(plan, dtype=torch.float64, device=device)
        outgoing = torch.einsum("eab,eb->ea", factors, tensor[edges[:, 1]])
        incoming = torch.einsum("eab,ea->eb", factors, tensor[edges[:, 0]])
        score = float(((tensor*u).sum()+
                       (tensor[edges[:, 0]]*outgoing).sum()).item())
        gradient = u.clone()
        gradient.index_add_(0, edges[:, 0], outgoing)
        gradient.index_add_(0, edges[:, 1], incoming)
        return score, gradient.cpu().numpy()

    def soft_score(plan):
        tensor = torch.as_tensor(plan, dtype=torch.float64, device=device)
        outgoing = torch.einsum("eab,eb->ea", factors, tensor[edges[:, 1]])
        return float(((tensor*u).sum()+
                      (tensor[edges[:, 0]]*outgoing).sum()).item())+epsilon*entropy(plan)

    value = soft_score(t)
    trace, transport = [], []
    best, best_score = initial.copy(), problem.score(initial)
    for iteration in range(iterations):
        quadratic, gradient = score_gradient(t)
        proposal, diagnostic = capacitated_entropic_transport(
            gradient, problem.allowed, epsilon)
        transport.append(diagnostic)
        direction = proposal-t
        choices = [0., .05, .1, .25, .5, .75, 1.]
        candidates = [soft_score(t+a*direction) for a in choices]
        index = int(np.argmax(candidates))
        alpha = choices[index]
        new_value = candidates[index]
        if new_value < value-1e-6:
            raise AssertionError("Entropic relaxed objective decreased.")
        t = t+alpha*direction
        rounded, _ = problem.linear_assignment(np.log(np.maximum(t, 1e-300)))
        rounded_score = problem.score(rounded)
        if rounded_score > best_score:
            best, best_score = rounded, rounded_score
        trace.append(dict(
            iteration=iteration+1, soft_entropic_score=new_value, step=alpha,
            original_score_best_discrete=best_score,
            transport_residual=diagnostic["dual_KKT_residual"],
            mean_row_entropy=float(-np.sum(t*np.log(np.maximum(t, 1e-300)))/problem.n)))
        improvement = new_value-value
        value = new_value
        if alpha == 0 or improvement <= 1e-7*(1+abs(value)):
            break
    gradient_y, _ = problem.linear_assignment(score_gradient(t)[1])
    if problem.score(gradient_y) > best_score:
        best, best_score = gradient_y, problem.score(gradient_y)
    local = None
    if refine_candidates:
        best, local = local_improvement(problem, best)
        best_score = problem.score(best)
    return best, t, dict(
        method="nonconvex entropic graph matching with capacitated linear OT substeps",
        initial_score=problem.score(initial), final_score=best_score,
        gain=best_score-problem.score(initial), epsilon=epsilon,
        epsilon_ratio=epsilon_ratio, entropy_scale=scale, iterations=len(trace),
        soft_plan_is_CRF_posterior=False,
        linear_OT_bounds_are_quadratic_bounds=False,
        global_optimality_proved=False, hard_named_capacity=1,
        row_mass_max_error=float(np.max(np.abs(t.sum(axis=1)-1))),
        named_capacity_max_excess=float(np.max(np.maximum(t[:, :-1].sum(axis=0)-1, 0))),
        seconds=time.perf_counter()-started,
        final_local=local, trace=trace, transport_steps=transport)
