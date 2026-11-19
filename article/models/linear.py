"""article/models/linear.py

Nominal (risk-neutral) single-week MILP for the maintenance <-> failure
interlock. Exogenous (g, p) scenarios enter through their expectation
(scenario means, v_w / Lbar_w), which keeps the objective linear; failures
are endogenous through the linear-in-age hazard. The crew cost adds one more
LINEAR term: CREW_COST * CREW_MULT[s] * z[s] (off-hours windows cost double).

Objective: downtime + crew premium + expected failure loss.

Interface: build() / solve() / solution() / run(rho ignored)
"""

import pyomo.environ as pyo

from article.data import (
    A0,
    CREW_COST,
    CREW_MULT,
    LAM0,
    WINDOW,
    K,
    Lbar_w,
    Solution,
    T,
    crew_cost,
    downtime_e,
    v_w,
)

NAME = "linear"


def build() -> pyo.ConcreteModel:
    mdl = pyo.ConcreteModel()
    mdl.T = pyo.RangeSet(0, T - 1)
    mdl.S = pyo.RangeSet(0, T - WINDOW)  # admissible start hours

    mdl.do_maint = pyo.Var(domain=pyo.Binary)  # maintenance performed?
    mdl.z = pyo.Var(mdl.S, domain=pyo.Binary)  # z[s]=1: window starts at s
    mdl.y = pyo.Var(mdl.T, bounds=(0, 1))  # hour t inside the window
    mdl.age = pyo.Var(mdl.T, domain=pyo.NonNegativeReals)

    mdl.one_start = pyo.Constraint(expr=sum(mdl.z[s] for s in mdl.S) == mdl.do_maint)  # ty: ignore[not-subscriptable, not-iterable]

    # Hour t occupied iff a window started in {t-WINDOW+1, ..., t}
    def _occupied(mm, t):
        return mm.y[t] == sum(mm.z[s] for s in mm.S if t - WINDOW + 1 <= s <= t)

    mdl.occupied = pyo.Constraint(mdl.T, rule=_occupied)

    # Age dynamics, exact single-reset linearization: a_t = A0 + t - sum (A0+s) z_s
    def _age(mm, t):
        return mm.age[t] == A0 + t - sum((A0 + s) * mm.z[s] for s in mm.S if s <= t)

    mdl.age_rule = pyo.Constraint(mdl.T, rule=_age)

    def _loss(mm):
        downtime_cost = sum(v_w[t] * mm.y[t] for t in mm.T)
        crew = sum(CREW_COST * float(CREW_MULT[s]) * mm.z[s] for s in mm.S)
        fail_risk = sum((LAM0 + K * mm.age[t]) * Lbar_w[t] for t in mm.T)
        return downtime_cost + crew + fail_risk

    mdl.loss = pyo.Objective(rule=_loss, sense=pyo.minimize)
    return mdl


def solve(model: pyo.ConcreteModel):
    for name in ("appsi_highs", "highs", "cbc", "glpk"):
        opt = pyo.SolverFactory(name)
        if opt.available(exception_flag=False):
            return opt.solve(model)
    raise RuntimeError("No MILP solver found (easiest: pip install highspy)")


def solution(model: pyo.ConcreteModel) -> Solution:
    performed = pyo.value(model.do_maint) > 0.5
    start = (
        next((s for s in model.S if pyo.value(model.z[s]) > 0.5), None)  # ty: ignore[not-iterable, not-subscriptable]
        if performed
        else None
    )
    dt = downtime_e(start)
    return Solution(
        action=start,
        objective=pyo.value(model.loss),
        extras={
            "model": NAME,
            "windows": [start] if performed else [],
            "age_end": pyo.value(model.age[T - 1]),  # ty: ignore[not-subscriptable]
            "downtime": dt,
            "crew": crew_cost(start),
            "failure_loss": pyo.value(model.loss) - dt - crew_cost(start),
        },
    )


def run(rho: float = 0.0) -> Solution:  # rho accepted for parity, ignored
    mdl = build()
    solve(mdl)
    return solution(mdl)


if __name__ == "__main__":
    sol = run()
    print(f"[{NAME}] action: {sol.action}  objective: {sol.objective:,.0f} EUR")
