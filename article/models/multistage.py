"""article/models/multistage.py

Four-stage (weekly) model. Up to ONE maintenance window per week (WEEKS
windows over the horizon); equipment age carries across weeks, so early
maintenance lowers the hazard in later stages -- the interlock spans stages.
Exogenous (g, p) scenarios enter via expectation (independent of failures);
failures stay endogenous via the linear hazard. Crew cost is deterministic
and doubled off-hours/weekends.

rho = 0   -> HERE-AND-NOW MILP over all four weeks. With multiple possible
             resets, the single-reset linearization of article.models.linear
             no longer applies, so age uses an exact INCREMENTAL recursion
             with big-M:
                 maintenance hour -> age[t] = 0,
                 otherwise        -> age[t] = age[t-1] + 1.
             (Big-M must exceed the maximum reachable age; see BIG_M.)
rho > 0   -> ROLLING DD-DRO (receding horizon): each week, every candidate
             start (and skip) is evaluated against a KL ball around that
             candidate's own hazard over the REMAINING horizon, assuming no
             further maintenance afterwards (conservative). The best
             candidate is committed, age is updated, the next stage repeats.

Why COMPOSE linear + dddro instead of inheriting from either: a jointly
robust multistage program with endogenous ambiguity couples the inner max
to the nonanticipativity constraints across stages -- no single MILP exists
for rho > 0. The tractable decomposition is this composition: the linear
here-and-now core for expectations (rho = 0), the one-stage DD-DRO adversary
applied sequentially for robustness (rho > 0).

Data contract: the MILP reads LAM0/K dynamically from article.data at build
time (data.LAM0 / data.K); the rolling path reads them through data.hazard().
Both are deliberate, so article.endogeneity can plan under mis-specified
hazard beliefs. Uses the FULL horizon (v, Lbar), unlike models.linear (v_w,
Lbar_w).

Interface (identical across article.models.*; see article/models/__init__.py):
    NAME         : "multistage"
    build()      -> pyomo.ConcreteModel        (the rho = 0 MILP)
    solve(m)     -> solver results (INFORMATIONAL ONLY; delegates to
                    article.models.linear.solve)
    solution(m)  -> article.data.Solution
    run(rho=0.0) -> Solution  (rho = 0: MILP; rho > 0: rolling DD-DRO)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyomo.environ as pyo

from article import data
from article.data import (
    A0,
    CREW_COST,
    CREW_MULT,
    T_TOT,
    WEEKS,
    WINDOW,
    Solution,
    T,
    age_profile_multi,
    crew_cost,
    downtime_e,
    remaining_losses,
    v,
)
from article.models.dddro import kl_ball_worst_case

NAME = "multistage"
BIG_M = A0 + T_TOT + 1.0  # must exceed the maximum reachable age


# =================================================================== rho = 0: MILP
def build() -> pyo.ConcreteModel:
    """Build the four-week here-and-now MILP (rho = 0).

    Sets: per-week binary do_maint[w] and start slot z[w, s] (s local within
    the week); continuous y[t] in [0,1] (hour t inside a window); age[t] >= 0
    (hours since last maintenance, big-M incremental recursion with resets).
    Objective `loss` (EUR, minimized) = expected downtime + crew cost
    (CREW_MULT applied at each start hour) + expected failure loss over the
    FULL horizon with scenario-mean series (v, Lbar). Hazard coefficients are
    read from article.data at this moment (dynamic read).
    """
    mdl = pyo.ConcreteModel()
    mdl.Th = pyo.RangeSet(0, T_TOT - 1)
    mdl.Wk = pyo.RangeSet(0, WEEKS - 1)
    mdl.Sw = pyo.RangeSet(0, T - WINDOW)  # start slot within a week

    mdl.do_maint = pyo.Var(mdl.Wk, domain=pyo.Binary)
    mdl.z = pyo.Var(mdl.Wk, mdl.Sw, domain=pyo.Binary)
    mdl.y = pyo.Var(mdl.Th, bounds=(0, 1))
    mdl.age = pyo.Var(mdl.Th, domain=pyo.NonNegativeReals)

    # Exactly one start per week iff that week maintains (at most one window/week)
    def _one_per_week(mm, w):
        return sum(mm.z[w, s] for s in mm.Sw) == mm.do_maint[w]

    mdl.one_per_week = pyo.Constraint(mdl.Wk, rule=_one_per_week)

    # Occupancy: hour t covered iff a window in its own week covers it
    def _occupied(mm, t):
        w, loc = t // T, t % T
        return mm.y[t] == sum(mm.z[w, s] for s in mm.Sw if loc - WINDOW + 1 <= s <= loc)

    mdl.occupied = pyo.Constraint(mdl.Th, rule=_occupied)

    # Incremental age recursion, exact with big-M:
    #   maintenance hour -> age[t] = 0;  otherwise age[t] = age[t-1] + 1
    mdl.age0 = pyo.Constraint(expr=mdl.age[0] == A0 * (1 - mdl.y[0]))  # ty: ignore[not-subscriptable]

    def _age_up(mm, t):
        return mm.age[t] <= mm.age[t - 1] + 1

    mdl.age_up = pyo.Constraint(pyo.RangeSet(1, T_TOT - 1), rule=_age_up)

    def _age_reset_lo(mm, t):
        return mm.age[t] >= mm.age[t - 1] + 1 - BIG_M * mm.y[t]

    mdl.age_reset_lo = pyo.Constraint(pyo.RangeSet(1, T_TOT - 1), rule=_age_reset_lo)

    def _age_reset_hi(mm, t):
        return mm.age[t] <= BIG_M * (1 - mm.y[t])

    mdl.age_reset_hi = pyo.Constraint(pyo.RangeSet(1, T_TOT - 1), rule=_age_reset_hi)

    def _loss(mm):
        downtime_cost = sum(v[t] * mm.y[t] for t in mm.Th)  # = E[downtime]
        crew = sum(
            CREW_COST * float(CREW_MULT[w * T + s]) * mm.z[w, s]
            for w in mm.Wk
            for s in mm.Sw
        )
        fail_risk = sum((data.LAM0 + data.K * mm.age[t]) * data.Lbar[t] for t in mm.Th)
        return downtime_cost + crew + fail_risk

    mdl.loss = pyo.Objective(rule=_loss, sense=pyo.minimize)
    return mdl


def solution(model: pyo.ConcreteModel) -> Solution:
    """Extract the optimal weekly schedule from a solved model as the uniform
    article.data.Solution:
        action            -- FIRST window start hour of the schedule, None = skip
        objective         -- model objective at the optimum (EUR)
        extras["windows"] -- sorted list of ALL window start hours (absolute)
        extras["age_end"] -- horizon-end age (h, float)
        extras["downtime" / "crew" / "failure_loss"]  -- EUR components
        extras["rho"]     -- 0.0 (MILP path)
    """
    windows = sorted(
        w * T + s
        for w in model.Wk  # ty: ignore[not-iterable]
        for s in model.Sw  # ty: ignore[not-iterable]
        if pyo.value(model.z[w, s]) > 0.5  # ty: ignore[not-subscriptable]
    )
    dt = sum(downtime_e(s) for s in windows)
    cw = sum(crew_cost(s) for s in windows)
    return Solution(
        action=windows[0] if windows else None,
        objective=pyo.value(model.loss),
        extras={
            "model": NAME,
            "windows": windows,
            "rho": 0.0,
            "age_end": float(pyo.value(model.age[T_TOT - 1])),  # ty: ignore[not-subscriptable]
            "downtime": dt,
            "crew": cw,
            "failure_loss": pyo.value(model.loss) - dt - cw,
        },
    )


# =================================================================== rho > 0: rolling DD-DRO
def _candidates(
    windows: list[int], h0: int, rho: float
) -> list[tuple[float, int | None]]:
    """Robust cost (EUR) of every week-w candidate: maintain at local start s
    (absolute hour s_abs = h0 + s) or skip. Cost = expected downtime (EUR) +
    crew premium (EUR) + KL worst-case failure loss (EUR) over the REMAINING
    horizon; the adversary's nominal distribution uses the age profile that
    INCLUDES the candidate window and assumes NO further maintenance afterwards
    (conservative). Returns [(cost, start_hour_or_None), ...]."""
    rem_losses = remaining_losses(h0)
    candidates: list[tuple[float, int | None]] = []
    for s_loc in range(T - WINDOW + 1):
        s_abs = h0 + s_loc
        prof = age_profile_multi(windows + [s_abs])[h0:]
        lam = data.hazard(prof)
        probs = np.append(lam, max(1.0 - lam.sum(), 0.0))
        wc, _ = kl_ball_worst_case(probs, rem_losses, rho)
        candidates.append((downtime_e(s_abs) + crew_cost(s_abs) + wc, s_abs))

    # skip candidate
    prof = age_profile_multi(windows)[h0:]
    lam = data.hazard(prof)
    probs = np.append(lam, max(1.0 - lam.sum(), 0.0))
    wc, _ = kl_ball_worst_case(probs, rem_losses, rho)
    candidates.append((wc, None))
    return candidates


def _rolling(rho: float) -> Solution:
    """Receding-horizon rollout of the DD-DRO policy: each week pick the
    cheapest candidate from _candidates, commit it, advance. `total_cost`
    (EUR) sums the PER-STAGE robust costs -- NOTE this is a policy cost, not
    the objective of a single optimization problem, so it is not comparable to
    the rho = 0 MILP objective."""
    windows: list[int] = []
    total_cost = 0.0
    for w in range(WEEKS):
        h0 = w * T
        cost, best = min(_candidates(windows, h0, rho), key=lambda c: c[0])
        if best is not None:
            windows.append(best)
        total_cost += cost

    age_arr = age_profile_multi(windows)
    dt = sum(downtime_e(s) for s in windows)
    cw = sum(crew_cost(s) for s in windows)
    return Solution(
        action=windows[0] if windows else None,
        objective=total_cost,
        extras={
            "model": NAME,
            "windows": windows,
            "rho": rho,
            "age_end": float(age_arr[-1]),
            "downtime": dt,
            "crew": cw,
            "failure_loss": total_cost - dt - cw,
        },
    )


# =================================================================== interface
def solve(model: pyo.ConcreteModel) -> Any:
    """Solve the MILP built by build(). Delegates to
    article.models.linear.solve (same solver-discovery loop -- reuse, not
    duplication). Returns the solver results object, INFORMATIONAL ONLY."""
    from article.models.linear import solve as solve_milp

    return solve_milp(model)


def run(rho: float = 0.0) -> Solution:
    """Run the multistage model: rho = 0 -> here-and-now MILP (build + solve +
    solution); rho > 0 -> rolling DD-DRO policy rollout. Returns the Solution
    (extras["rho"] records which path produced it)."""
    if rho == 0.0:
        mdl = build()
        solve(mdl)
        return solution(mdl)
    return _rolling(rho)


if __name__ == "__main__":
    for rho in (0.0, 0.05):
        sol = run(rho)
        print(
            f"[{NAME}] rho={rho}: windows={sol.extras['windows']}  "
            f"objective: {sol.objective:,.0f} EUR"
        )
