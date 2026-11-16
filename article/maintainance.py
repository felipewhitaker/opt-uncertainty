"""
Weekly wind-farm maintenance timing with endogenous failure risk (Pyomo MILP).

Scope (as requested): only the maintenance <-> failure interlock.
  * One optional maintenance window of exactly WINDOW consecutive hours
    (binary start variables + an indicator for "maintenance performed").
  * Hourly failure hazard grows LINEARLY with age (hours since last maintenance):
        lambda_t = LAM0 + K * a_t,     with a_t reset to 0 by maintenance,
    so the failure distribution depends on the maintenance decision
    (endogenous uncertainty).
  * A failure at hour t forces an OUTAGE-hour outage: the forecast production
    value v_t .. v_{t+OUTAGE-1} (truncated at the horizon) is lost.
  * Hours inside the maintenance window lose v_t (downtime).

Key modeling point: because the hazard is linear in age and age is linear in
the binary start variables, the expected loss is LINEAR in the decisions ->
the whole problem is a small MILP. No scenario tree needed at this stage.

Deliberately omitted extensions: robustness to price/generation/curtailment
forecasts; a decision-dependent divergence ball around the nominal hazard
(a KL tilt would yield an exponential-cone reformulation); a cap on the
hazard; terminal credit for risk reduction beyond the horizon; overlap
correction between failure outages and maintenance downtime (see note below).
"""

import numpy as np
import pyomo.environ as pyo

# ------------------------------------------------------------------ data
rng = np.random.default_rng(0)
T, WINDOW, OUTAGE = 168, 4, 24          # horizon, maintenance length, outage length
A0 = 72                                 # hours since last maintenance at t = 0 (known state)
LAM0 = 1e-4                             # baseline hourly failure probability right after maintenance
K = 2e-6                                # hazard growth per hour of age -> lambda = LAM0 + K * age

# Per-hour value of lost production (forecast). Synthetic stand-in:
# replace with forecast_generation[t] * forecast_price[t].
v = np.clip(50 + 40 * np.sin(np.arange(T) / 12.0) + rng.normal(0, 10, T), 0, None)

# L[t] = value lost if a failure hits at hour t (outage truncated at the horizon)
L = np.array([v[t:t + OUTAGE].sum() for t in range(T)])


# ------------------------------------------------------------------ model builder
def build(do_maint_allowed=True):
    mdl = pyo.ConcreteModel()
    mdl.T = pyo.RangeSet(0, T - 1)
    mdl.S = pyo.RangeSet(0, T - WINDOW)           # admissible maintenance start hours

    mdl.do_maint = pyo.Var(domain=pyo.Binary)     # 1 if maintenance is performed
    mdl.z = pyo.Var(mdl.S, domain=pyo.Binary)      # z[s] = 1: window starts at hour s
    mdl.y = pyo.Var(mdl.T, bounds=(0, 1))          # hour t lies inside the window
    mdl.age = pyo.Var(mdl.T, domain=pyo.NonNegativeReals)  # a_t: hours since last maintenance

    # Exactly one start iff maintenance is performed
    mdl.one_start = pyo.Constraint(expr=sum(mdl.z[s] for s in mdl.S) == mdl.do_maint)

    # Hour t is occupied iff a window started in {t-WINDOW+1, ..., t}
    def _occupied(mm, t):
        return mm.y[t] == sum(mm.z[s] for s in mm.S if t - WINDOW + 1 <= s <= t)
    mdl.occupied = pyo.Constraint(mdl.T, rule=_occupied)

    # Age dynamics, linearized exactly:
    #   a_t = A0 + t - sum_{s <= t} (A0 + s) * z_s
    # before any window, age grows from A0; from a start at s onward, age = t - s.
    def _age(mm, t):
        return mm.age[t] == A0 + t - sum((A0 + s) * mm.z[s] for s in mdl.S if s <= t)
    mdl.age_rule = pyo.Constraint(mdl.T, rule=_age)

    # Objective: maintenance downtime + EXPECTED failure loss.
    # Note: a failure during/overlapping the maintenance window is (slightly)
    # double counted with downtime; negligible at these hazard levels. Removing
    # the overlap would weight outaged hours by (1 - y_u), introducing bilinear terms.
    def _loss(mm):
        downtime = sum(v[t] * mm.y[t] for t in mm.T)
        fail_risk = sum((LAM0 + K * mm.age[t]) * L[t] for t in mm.T)
        return downtime + fail_risk
    mdl.loss = pyo.Objective(rule=_loss, sense=pyo.minimize)

    if not do_maint_allowed:
        mdl.do_maint.fix(0)
    return mdl


def solve(model):
    for name in ("appsi_highs", "highs", "cbc", "glpk"):
        opt = pyo.SolverFactory(name)
        if opt.available(exception_flag=False):
            return name, opt.solve(model)
    raise RuntimeError("No MILP solver found (easiest: pip install highspy)")


# ------------------------------------------------------------------ optimize timing
mdl = build()
solver_name, results = solve(mdl)

print(f"solver: {solver_name}   status: {results.solver.termination_condition}")
if pyo.value(mdl.do_maint) > 0.5:
    s = next(s for s in mdl.S if pyo.value(mdl.z[s]) > 0.5)
    print(f"optimal window: hours {s}..{s + WINDOW - 1}")
    print(f"age at end of week: {pyo.value(mdl.age[T - 1]):.0f} h "
          f"(vs {A0 + T - 1:.0f} h without maintenance)")
else:
    print("optimal decision: skip maintenance this week")
print(f"optimal expected loss : {pyo.value(mdl.loss):,.0f}")

# ------------------------------------------------------------------ baseline: no maintenance allowed
mdl0 = build(do_maint_allowed=False)
_, _ = solve(mdl0)
base = pyo.value(mdl0.loss)
print(f"baseline (no maintenance): {base:,.0f}")
print(f"value of the maintenance decision: {base - pyo.value(mdl.loss):,.0f}")
