"""article/visualization.py

Time-series view of the optimal maintenance solution: generation, price and
realized revenue on a shared hourly axis, with the chosen maintenance window
shaded. Uses the model from src.article.model and the data from src.article.data.

Usage: python -m article.visualization
"""

import matplotlib.pyplot as plt
import pyomo.environ as pyo

from src.article.data import A0, T, WINDOW, g, p, v
from src.article.model import build, solution, solve

# ------------------------------------------------------------------ solve
mdl = build()
solve(mdl)
sol = solution(mdl)

# Realized revenue under the policy: downtime zeroes revenue during the window.
# No failure is drawn -- the hazard acts in the objective only.
r = v.copy()
if sol["performed"]:
    s = sol["start"]
    r[s:s + WINDOW] = 0.0
    age_end = pyo.value(mdl.age[T - 1])
else:
    age_end = A0 + T - 1

print(f"maintenance performed: {sol['performed']}")
if sol["performed"]:
    print(f"window: hours {s}..{s + WINDOW - 1}, "
          f"downtime cost: {v[s:s + WINDOW].sum():,.0f} EUR")
print(f"total week revenue under policy: {r.sum():,.0f} EUR")

# ------------------------------------------------------------------ plot
hours = range(T)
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

axes[1].axhline(0, color="grey", lw=0.8, ls="--")   # prices can dip below zero

if sol["performed"]:
    for ax in axes:
        ax.axvspan(s, s + WINDOW - 1, color="red", alpha=0.30, zorder=0)
    axes[0].annotate(
        f"maintenance\nhours {s}-{s + WINDOW - 1}",
        xy=(s + WINDOW / 2, axes[0].get_ylim()[1]),
        xytext=(s + WINDOW / 2, axes[0].get_ylim()[1] * 1.12),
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
