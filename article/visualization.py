"""
Visualization of the optimal maintenance solution (companion to the MILP model).

Builds and solves the same weekly maintenance-timing MILP, then plots, on a
shared hourly axis:
  1. generation forecast g_t
  2. price forecast     p_t
  3. realized revenue   r_t = g_t * p_t, zeroed during the chosen maintenance
     window (no failure realization is drawn; the expected-hazard term lives
     in the objective only)
The maintenance window is shaded across all three panels.
"""

import numpy as np
import pyomo.environ as pyo
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ data
rng = np.random.default_rng(0)
T, WINDOW, OUTAGE = 168, 4, 24
A0, LAM0, K = 72, 1e-4, 2e-6

# Generation (MW) and price (EUR/MWh) forecasts -- now kept separate so they
# can be plotted individually; the model only sees their product v_t.
hours = np.arange(T)
g = np.clip(35 + 25 * np.sin(hours / 12.0) + rng.normal(0, 8, T), 0, None)
p = np.clip(1.5 + 1.0 * np.sin(hours / 16.0 + 1.0) + rng.normal(0, 0.5, T), -0.5, None)
v = g * p                       # value of production, EUR per hour
L = np.array([v[t:t + OUTAGE].sum() for t in range(T)])

# ------------------------------------------------------------------ model
def build(do_maint_allowed=True):
    mdl = pyo.ConcreteModel()
    mdl.T = pyo.RangeSet(0, T - 1)
    mdl.S = pyo.RangeSet(0, T - WINDOW)

    mdl.do_maint = pyo.Var(domain=pyo.Binary)
    mdl.z = pyo.Var(mdl.S, domain=pyo.Binary)
    mdl.y = pyo.Var(mdl.T, bounds=(0, 1))
    mdl.age = pyo.Var(mdl.T, domain=pyo.NonNegativeReals)

    mdl.one_start = pyo.Constraint(expr=sum(mdl.z[s] for s in mdl.S) == mdl.do_maint)

    def _occupied(mm, t):
        return mm.y[t] == sum(mm.z[s] for s in mm.S if t - WINDOW + 1 <= s <= t)
    mdl.occupied = pyo.Constraint(mdl.T, rule=_occupied)

    def _age(mm, t):
        return mm.age[t] == A0 + t - sum((A0 + s) * mm.z[s] for s in mdl.S if s <= t)
    mdl.age_rule = pyo.Constraint(mdl.T, rule=_age)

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
            return opt.solve(model)
    raise RuntimeError("No MILP solver found (easiest: pip install highspy)")


mdl = build()
solve(mdl)

maintained = pyo.value(mdl.do_maint) > 0.5
start = next((s for s in mdl.S if pyo.value(mdl.z[s]) > 0.5), None)

# ------------------------------------------------------------------ solution series
r = v.copy()
if maintained:
    r[start:start + WINDOW] = 0.0          # downtime zeroes realized revenue
    age_end = pyo.value(mdl.age[T - 1])
else:
    age_end = A0 + T - 1

print(f"maintenance performed: {maintained}")
if maintained:
    print(f"window: hours {start}..{start + WINDOW - 1}")
    print(f"downtime cost: {v[start:start + WINDOW].sum():,.0f} EUR")
print(f"total week revenue under policy: {r.sum():,.0f} EUR")

# ------------------------------------------------------------------ plot
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

panels = [
    (g, "Generation forecast (MW)", "tab:green"),
    (p, "Price forecast (EUR/MWh)", "tab:orange"),
    (r, "Realized revenue under policy (EUR/h)", "tab:blue"),
]

for ax, (series, ylabel, color) in zip(axes, panels):
    ax.plot(hours, series, lw=1.2, color=color)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)

# Reference line at zero (prices can dip below it)
axes[1].axhline(0, color="grey", lw=0.8, ls="--")

if maintained:
    for ax in axes:
        ax.axvspan(start, start + WINDOW - 1, color="red", alpha=0.30, zorder=0)
    axes[0].annotate(
        f"maintenance\nhours {start}-{start + WINDOW - 1}",
        xy=(start + WINDOW / 2, axes[0].get_ylim()[1]),
        xytext=(start + WINDOW / 2, axes[0].get_ylim()[1] * 1.12),
        ha="center", color="red", fontsize=10, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="red"))
else:
    axes[0].set_title("Optimal policy: skip maintenance this week", loc="right")

axes[2].set_xlabel("Hour of week")
axes[0].set_title(
    f"Weekly maintenance scheduling — optimal window "
    f"(age at week end: {age_end:.0f} h vs {A0 + T - 1:.0f} h without)")

fig.tight_layout()
plt.show()
# fig.savefig("maintenance_solution.png", dpi=150)   # uncomment to save
