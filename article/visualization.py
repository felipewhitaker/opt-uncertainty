"""article/visualization.py

Renders the solution of ANY model in article.models: all return the uniform
article.data.Solution, so a single plotting routine suffices -- pass
`--model linear | dddro | multistage` on the command line (or call
plot_solution yourself) and only the title/extras change.

Panels (shared hourly axis, full 4-week horizon for all models):
expected generation, expected price, realized revenue under the policy;
every maintenance window of the solution is shaded. Failures are not drawn:
the hazard enters the objective (expected or worst-case), not the realization.
"""

from __future__ import annotations

import numpy as np

from article.data import A0, T, T_TOT, WEEKS, WINDOW, Solution, g, p, v


def revenue_series(sol: Solution) -> np.ndarray:
    """Realized hourly revenue over the full horizon: v_t with every window
    of the solution zeroed."""
    r = v.copy()
    for s in sol.extras.get("windows", []):
        r[s:s + WINDOW] = 0.0
    return r


def plot_solution(sol: Solution, title: str | None = None, show: bool = True):
    import matplotlib.pyplot as plt

    r = revenue_series(sol)
    hours = range(T_TOT)
    age_end = sol.extras.get("age_end", A0 + T_TOT - 1)
    windows = sol.extras.get("windows", [])
    rho = sol.extras.get("rho")

    if title is None:
        act = (f"{len(windows)} window(s) at hours {windows}" if windows
               else "skip maintenance")
        title = (f"[{sol.extras.get('model', 'model')}] {act} — "
                 f"objective {sol.objective:,.0f} EUR"
                 + (f" (rho={rho})" if rho else "")
                 + f" — horizon-end age {age_end:.0f} h vs {A0 + T_TOT - 1:.0f} h without")

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    panels = [
        (g, "Expected generation (MW)", "tab:green"),
        (p, "Expected price (EUR/MWh)", "tab:orange"),
        (r, "Realized revenue under policy (EUR/h)", "tab:blue"),
    ]
    for ax, (series, ylabel, color) in zip(axes, panels):
        ax.plot(hours, series, lw=1.0, color=color)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        for wk in range(1, WEEKS):                       # week boundaries
            ax.axvline(wk * T, color="grey", lw=0.7, ls=":", alpha=0.7)

    axes[1].axhline(0, color="grey", lw=0.8, ls="--")    # reference at zero

    for s in windows:
        for ax in axes:
            ax.axvspan(s, s + WINDOW - 1, color="red", alpha=0.30, zorder=0)
        axes[0].annotate(
            f"maintenance\n{s}-{s + WINDOW - 1}",
            xy=(s + WINDOW / 2, axes[0].get_ylim()[1]),
            xytext=(s + WINDOW / 2, axes[0].get_ylim()[1] * 1.12),
            ha="center", color="red", fontsize=9, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="red"))

    axes[2].set_xlabel("Hour of horizon")
    axes[0].set_title(title)
    fig.tight_layout()

    if show:
        plt.show()
    return fig
