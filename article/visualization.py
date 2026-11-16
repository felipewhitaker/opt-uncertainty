"""article/visualization.py

Renders the solution of ANY model in article.models: all return the uniform
article.data.Solution, so a single plotting routine suffices -- pass
`--model linear | dddro | multistage` on the command line (or call
plot_solution yourself) and only the title/extras change.

Panels (shared hourly axis, full 4-week horizon for all models):
  1. generation scenarios -- mean line + 10-90% percentile band (seaborn
     `errorbar=("pi", 80)` when available, matplotlib fill_between otherwise)
  2. price scenarios -- same treatment, with the zero line
  3. realized revenue under the policy (scenario-mean v with windows zeroed)
Every maintenance window of the solution is shaded; failures are not drawn
(the hazard enters the objective, not the realization).
"""

from __future__ import annotations

import numpy as np

from article.data import A0, T, T_TOT, WEEKS, WINDOW, Solution, G, P, v

try:
    import pandas as pd
    import seaborn as sns
except ImportError:                     # graceful fallback to pure matplotlib
    pd = None
    sns = None


def revenue_series(sol: Solution) -> np.ndarray:
    """Realized hourly revenue over the full horizon: v_t with every window
    of the solution zeroed."""
    r = v.copy()
    for s in sol.extras.get("windows", []):
        r[s:s + WINDOW] = 0.0
    return r


def _line_with_band(ax, scenarios: np.ndarray, color: str, ylabel: str):
    """Mean line + 10-90% percentile band across the scenario axis (axis 0)."""
    hours = np.arange(scenarios.shape[1])
    if sns is not None and pd is not None:
        long = pd.DataFrame({
            "hour": np.tile(hours, scenarios.shape[0]),
            "value": scenarios.ravel(),
        })
        sns.lineplot(data=long, x="hour", y="value", errorbar=("pi", 80),
                     color=color, lw=1.0, ax=ax)
    else:
        mean = scenarios.mean(axis=0)
        lo, hi = np.percentile(scenarios, [10, 90], axis=0)
        ax.fill_between(hours, lo, hi, color=color, alpha=0.25)
        ax.plot(hours, mean, color=color, lw=1.0)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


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
    _line_with_band(axes[0], G, "tab:green", "Generation scenarios (MW)\nmean + 10–90% band")
    _line_with_band(axes[1], P, "tab:orange", "Price scenarios (EUR/MWh)\nmean + 10–90% band")
    axes[1].axhline(0, color="grey", lw=0.8, ls="--")    # prices can dip below zero
    axes[2].plot(hours, r, lw=1.0, color="tab:blue")
    axes[2].set_ylabel("Realized revenue under policy (EUR/h)")
    axes[2].grid(alpha=0.3)

    for ax in axes:                                      # week boundaries
        for wk in range(1, WEEKS):
            ax.axvline(wk * T, color="grey", lw=0.7, ls=":", alpha=0.7)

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
