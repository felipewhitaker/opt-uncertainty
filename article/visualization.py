"""article/visualization.py

Renders the solution of ANY model in article.models: both return the
uniform article.data.Solution, so a single plotting routine suffices --
pass `--model linear` or `--model dddro` on the command line (or call
plot_solution yourself) and only the title/extras change.

Panels (shared hourly axis): generation, price, realized revenue under the
policy, with the chosen maintenance window shaded. Failures are not drawn:
the hazard enters the objective (expected or worst-case), not the realization.
"""

from __future__ import annotations

import numpy as np

from article.data import A0, T, WINDOW, Solution, g, p, v


def revenue_series(sol: Solution) -> np.ndarray:
    """Realized hourly revenue: v_t with the maintenance window zeroed."""
    r = v.copy()
    if sol.performed:
        s = sol.action
        r[s:s + WINDOW] = 0.0
    return r


def plot_solution(sol: Solution, title: str | None = None, show: bool = True):
    import matplotlib.pyplot as plt

    r = revenue_series(sol)
    hours = range(T)
    age_end = sol.extras.get("age_end", A0 + T - 1)

    if title is None:
        act = "skip maintenance" if not sol.performed else f"window at hour {sol.action}"
        title = (f"[{sol.extras.get('model', 'model')}] {act} — "
                 f"objective {sol.objective:,.0f} EUR "
                 f"(week-end age {age_end:.0f} h vs {A0 + T - 1:.0f} h without)")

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

    if sol.performed:
        s = sol.action
        for ax in axes:
            ax.axvspan(s, s + WINDOW - 1, color="red", alpha=0.30, zorder=0)
        axes[0].annotate(
            f"maintenance\nhours {s}-{s + WINDOW - 1}",
            xy=(s + WINDOW / 2, axes[0].get_ylim()[1]),
            xytext=(s + WINDOW / 2, axes[0].get_ylim()[1] * 1.12),
            ha="center", color="red", fontsize=10, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="red"))

    axes[2].set_xlabel("Hour of week")
    axes[0].set_title(title)
    fig.tight_layout()

    if show:
        plt.show()
    return fig
# fig.savefig("solution.png", dpi=150)  # or: fig = plot_solution(sol, show=False)
