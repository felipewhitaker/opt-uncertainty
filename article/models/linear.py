"""article/models/linear.py

Nominal (risk-neutral) MILP for the maintenance <-> failure interlock.

  * One optional maintenance window of exactly WINDOW consecutive hours.
  * Hazard grows linearly with age: lambda_t = LAM0 + K * a_t, reset by
    maintenance; age is linear in the binary start variables, so the
    expected loss is linear -> a small MILP.

Interface (identical to article.models.dddro, only the internals differ):
    build() / solve() / solution() / run()

Note: run() accepts a `rho` argument for interface parity with dddro;
it is ignored here because this model trusts the nominal hazard exactly.
"""

from __future__ import annotations

import pyomo.environ as pyo

from article.data import (A0, K, L, LAM0, T, WINDOW, Solution, downtime, v)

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

    # Age dynamics, exact linearization: a_t = A0 + t - sum_{s<=t} (A0+s) z_s
    def _age(mm, t):
        return mm.age[t] == A0 + t - sum((A0 + s) * mm.z[s] for s in mm.S if s <= t)
    mdl.age_rule = pyo.Constraint(mdl.T, rule=_age)

    # Downtime cost + expected failure cost (a window-overlapping failure is
    # slightly double counted; negligible at these hazard levels).
    def _loss(mm):
        downtime_cost = sum(v[t] * mm.y[t] for t in mm.T)
        fail_risk = sum((LAM0 + K * mm.age[t]) * L[t] for t in mm.T)
        return downtime_cost + fail_risk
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
    start = next((s for s in model.S if pyo.value(model.z[s]) > 0.5), None) \
        if performed else None
    return Solution(
        action=start,
        objective=pyo.value(model.loss),
        extras={
            "model": NAME,
            "age_end": pyo.value(model.age[T - 1]),
            "downtime": downtime(start),
            "expected_failure_loss": pyo.value(model.loss) - downtime(start),
        },
    )


def run(rho: float = 0.0) -> Solution:      # rho accepted for parity, ignored
    mdl = build()
    solve(mdl)
    return solution(mdl)


if __name__ == "__main__":
    sol = run()
    print(f"[{NAME}] action: {sol.action}  objective: {sol.objective:,.0f} EUR")
