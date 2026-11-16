"""article/models/linear.py

Nominal (risk-neutral) single-week MILP for the maintenance <-> failure
interlock.

Structure
---------
Decision : one optional maintenance window (start s in S, or skip), via
           binaries z[s] and indicator do_maint.
Hazard   : lambda_t = LAM0 + K * age_t, age = hours since last maintenance.
           Because age is LINEAR in the binaries under the single-reset
           convention (at most one window per week),

               age[t] = A0 + t - sum_{s<=t} (A0 + s) * z[s],      (*)

           the expected failure loss is linear -> the whole problem is a
           small MILP. Equation (*) is EXACT (no big-M, no relaxation).
Costs    : expected production value lost inside the window (downtime,
           which can be negative on negative-price hours) + crew cost
           (CREW_COST * CREW_MULT[s]: doubled off-hours/weekends)
           + expected failure loss sum_t lambda_t * Lbar_w[t].

NOTE on parameters: LAM0 and K are read DYNAMICALLY from article.data at
build time (data.LAM0 / data.K), not copied at import. This is deliberate:
article.endogeneity patches them to plan under mis-specified hazard beliefs.

Interface (identical across article.models.*):
    build() / solve() / solution() / run(rho ignored for parity)
"""

from __future__ import annotations

import pyomo.environ as pyo

import article.data as data
from article.data import A0, CREW_COST, CREW_MULT, T, WINDOW, Solution, crew_cost, downtime_e, v_w

NAME = "linear"


def build() -> pyo.ConcreteModel:
    mdl = pyo.ConcreteModel()
    mdl.T = pyo.RangeSet(0, T - 1)
    mdl.S = pyo.RangeSet(0, T - WINDOW)              # admissible start hours

    mdl.do_maint = pyo.Var(domain=pyo.Binary)        # maintenance performed?
    mdl.z = pyo.Var(mdl.S, domain=pyo.Binary)        # z[s]=1: window starts at s
    mdl.y = pyo.Var(mdl.T, bounds=(0, 1))            # hour t inside the window
    mdl.age = pyo.Var(mdl.T, domain=pyo.NonNegativeReals)

    # Exactly one start iff maintenance is performed
    mdl.one_start = pyo.Constraint(expr=sum(mdl.z[s] for s in mdl.S) == mdl.do_maint)

    # Hour t occupied iff a window started in {t-WINDOW+1, ..., t}
    def _occupied(mm, t):
        return mm.y[t] == sum(mm.z[s] for s in mm.S if t - WINDOW + 1 <= s <= t)
    mdl.occupied = pyo.Constraint(mdl.T, rule=_occupied)

    # Exact single-reset linearization (*) -- see module docstring
    def _age(mm, t):
        return mm.age[t] == A0 + t - sum((A0 + s) * mm.z[s] for s in mm.S if s <= t)
    mdl.age_rule = pyo.Constraint(mdl.T, rule=_age)

    def _loss(mm):
        downtime_cost = sum(v_w[t] * mm.y[t] for t in mm.T)
        crew = sum(CREW_COST * float(CREW_MULT[s]) * mm.z[s] for s in mm.S)
        fail_risk = sum((data.LAM0 + data.K * mm.age[t]) * data.Lbar_w[t]
                        for t in mm.T)
        return downtime_cost + crew + fail_risk
    mdl.loss = pyo.Objective(rule=_loss, sense=pyo.minimize)
    return mdl


def solve(model: pyo.ConcreteModel):
    """Solver discovery shared with every Pyomo-based model."""
    for name in ("appsi_highs", "highs", "cbc", "glpk"):
        opt = pyo.SolverFactory(name)
        if opt.available(exception_flag=False):
            return opt.solve(model)
    raise RuntimeError("No MILP solver found (easiest: pip install highspy)")


def solution(model: pyo.ConcreteModel) -> Solution:
    performed = pyo.value(model.do_maint) > 0.5
    start = next((s for s in model.S if pyo.value(model.z[s]) > 0.5), None) \
        if performed else None
    dt = downtime_e(start)
    cw = crew_cost(start)
    return Solution(
        action=start,
        objective=pyo.value(model.loss),
        extras={
            "model": NAME,
            "windows": [start] if performed else [],
            "age_end": pyo.value(model.age[T - 1]),
            "downtime": dt,
            "crew": cw,
            "failure_loss": pyo.value(model.loss) - dt - cw,
        },
    )


def run(rho: float = 0.0) -> Solution:      # rho accepted for parity, ignored
    mdl = build()
    solve(mdl)
    return solution(mdl)


if __name__ == "__main__":
    sol = run()
    print(f"[{NAME}] action: {sol.action}  objective: {sol.objective:,.0f} EUR")
