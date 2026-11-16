"""article/model.py

MILP for the maintenance <-> failure interlock (see earlier discussion).

  * One optional maintenance window of exactly WINDOW consecutive hours.
  * Hazard grows linearly with age (hours since last maintenance):
        lambda_t = LAM0 + K * a_t,  reset to LAM0 by maintenance,
    so the failure distribution depends on the maintenance decision
    (endogenous uncertainty). Because age is linear in the binary start
    variables, the expected loss is linear and the problem is a small MILP.

Objective: maintenance downtime cost + expected failure loss.
Usage: python -m article.model
"""

import pyomo.environ as pyo

from src.article.data import A0, K, L, LAM0, OUTAGE, T, WINDOW, v


def build(do_maint_allowed: bool = True) -> pyo.ConcreteModel:
    """Build the MILP. Set do_maint_allowed=False to force the baseline."""
    mdl = pyo.ConcreteModel()
    mdl.T = pyo.RangeSet(0, T - 1)
    mdl.S = pyo.RangeSet(0, T - WINDOW)              # admissible start hours

    mdl.do_maint = pyo.Var(domain=pyo.Binary)        # maintenance performed?
    mdl.z = pyo.Var(mdl.S, domain=pyo.Binary)        # z[s]=1: window starts at s
    mdl.y = pyo.Var(mdl.T, bounds=(0, 1))            # hour t inside the window
    mdl.age = pyo.Var(mdl.T, domain=pyo.NonNegativeReals)  # hours since last maint.

    # Exactly one start iff maintenance is performed
    mdl.one_start = pyo.Constraint(expr=sum(mdl.z[s] for s in mdl.S) == mdl.do_maint)

    # Hour t is occupied iff a window started in {t-WINDOW+1, ..., t}
    def _occupied(mm, t):
        return mm.y[t] == sum(mm.z[s] for s in mm.S if t - WINDOW + 1 <= s <= t)
    mdl.occupied = pyo.Constraint(mdl.T, rule=_occupied)

    # Age dynamics, exact linearization:
    #   a_t = A0 + t - sum_{s <= t} (A0 + s) * z_s
    def _age(mm, t):
        return mm.age[t] == A0 + t - sum((A0 + s) * mm.z[s] for s in mm.S if s <= t)
    mdl.age_rule = pyo.Constraint(mdl.T, rule=_age)

    # Downtime cost + expected failure cost. A failure overlapping the window
    # is slightly double counted; negligible at these hazard levels.
    def _loss(mm):
        downtime = sum(v[t] * mm.y[t] for t in mm.T)
        fail_risk = sum((LAM0 + K * mm.age[t]) * L[t] for t in mm.T)
        return downtime + fail_risk
    mdl.loss = pyo.Objective(rule=_loss, sense=pyo.minimize)

    if not do_maint_allowed:
        mdl.do_maint.fix(0)
    return mdl


def solve(model: pyo.ConcreteModel):
    for name in ("appsi_highs", "highs", "cbc", "glpk"):
        opt = pyo.SolverFactory(name)
        if opt.available(exception_flag=False):
            return opt.solve(model)
    raise RuntimeError("No MILP solver found (easiest: pip install highspy)")


def solution(model: pyo.ConcreteModel) -> dict:
    """Extract (performed, start hour) from a solved model."""
    performed = bool(pyo.value(model.do_maint) > 0.5)
    start = next((s for s in model.S if pyo.value(model.z[s]) > 0.5), None) \
        if performed else None
    return {"performed": performed, "start": start}


if __name__ == "__main__":
    mdl = build()
    solve(mdl)
    sol = solution(mdl)
    print(f"maintenance performed: {sol['performed']}")
    if sol["performed"]:
        print(f"optimal window: hours {sol['start']}..{sol['start'] + WINDOW - 1}")
    else:
        print("optimal decision: skip maintenance this week")
    print(f"optimal expected loss : {pyo.value(mdl.loss):,.0f}")

    base = build(do_maint_allowed=False)
    solve(base)
    print(f"baseline (no maintenance): {pyo.value(base.loss):,.0f}")
    print(f"value of the maintenance decision: "
          f"{pyo.value(base.loss) - pyo.value(mdl.loss):,.0f}")
