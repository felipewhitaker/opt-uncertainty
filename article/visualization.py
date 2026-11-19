"""article/visualization.py

Renders the solution of ANY model in article.models: all return the uniform
article.data.Solution, so a single plotting routine suffices -- pass
`--model linear | dddro | multistage` on the command line (or call
plot_solution yourself) and only the title/extras change.

Panels (shared hourly axis, full 4-week horizon for all models):
  1. generation scenarios -- mean line + 10-90% percentile band (seaborn
     `errorbar=("pi", 80)` when available, matplotlib fill_between otherwise)
  2. price scenarios -- same treatment, with the zero line
  3. realized revenue under the policy for ONE SIMULATED REALIZATION:
     scenario-mean v with windows zeroed, PLUS seeded failure draws
     (at most one 24h outage per week, hour ~ lambda_t of the chosen policy)
     shaded orange. Failures are thus visible, as requested.
Every maintenance window is shaded red; the realization seed is fixed so the
figure is reproducible (SIM_SEED, editable).
"""

import numpy as np

from article.data import A0, T_TOT, WEEKS, WINDOW, G, P, Solution, T, v
from article.simulate import simulate_failures

try:
    import pandas as pd
    import seaborn as sns
except ImportError:  # graceful fallback to pure matplotlib
    pd = None
    sns = None

SIM_SEED = 7  # failure-realization seed for the illustration figure


def revenue_series(sol: Solution) -> np.ndarray:
    """Realized hourly revenue over the full horizon: v_t with every window
    of the solution zeroed."""
    r = v.copy()
    for s in sol.extras.get("windows", []):
        r[s : s + WINDOW] = 0.0
    return r


def _line_with_band(ax, scenarios: np.ndarray, color: str, ylabel: str):
    """Mean line + 10-90% percentile band across the scenario axis (axis 0)."""
    hours = np.arange(scenarios.shape[1])
    if sns is not None and pd is not None:
        long = pd.DataFrame(
            {
                "hour": np.tile(hours, scenarios.shape[0]),
                "value": scenarios.ravel(),
            }
        )
        sns.lineplot(
            data=long,
            x="hour",
            y="value",
            errorbar=("pi", 80),
            color=color,
            lw=1.0,
            ax=ax,
        )
    else:
        mean = scenarios.mean(axis=0)
        lo, hi = np.percentile(scenarios, [10, 90], axis=0)
        ax.fill_between(hours, lo, hi, color=color, alpha=0.25)
        ax.plot(hours, mean, color=color, lw=1.0)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def plot_solution(
    sol: Solution, title: str | None = None, show: bool = True, sim_seed: int = SIM_SEED
):
    import matplotlib.pyplot as plt

    r = revenue_series(sol)
    hours = range(T_TOT)
    age_end = sol.extras.get("age_end", A0 + T_TOT - 1)
    windows = sol.extras.get("windows", [])
    rho = sol.extras.get("rho")

    # Seeded failure realization under THIS policy's windows
    rng = np.random.default_rng(sim_seed)
    failures = simulate_failures(windows, rng)
    for f in failures:  # 24h forced outage on revenue
        r[f : f + 24] = 0.0

    if title is None:
        act = (
            f"{len(windows)} window(s) at hours {windows}"
            if windows
            else "skip maintenance"
        )
        title = (
            f"[{sol.extras.get('model', 'model')}] {act} — "
            f"objective {sol.objective:,.0f} EUR"
            + (f" (rho={rho})" if rho else "")
            + f" — horizon-end age {age_end:.0f} h vs {A0 + T_TOT - 1:.0f} h without"
        )

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    _line_with_band(
        axes[0], G, "tab:green", "Generation scenarios (MW)\nmean + 10–90% band"
    )
    _line_with_band(
        axes[1], P, "tab:orange", "Price scenarios (EUR/MWh)\nmean + 10–90% band"
    )
    axes[1].axhline(0, color="grey", lw=0.8, ls="--")  # prices can dip below zero
    axes[2].plot(hours, r, lw=1.0, color="tab:blue")
    axes[2].set_ylabel("Revenue, one realization (EUR/h)")
    axes[2].grid(alpha=0.3)

    for ax in axes:  # week boundaries
        for wk in range(1, WEEKS):
            ax.axvline(wk * T, color="grey", lw=0.7, ls=":", alpha=0.7)

    for s in windows:  # maintenance windows
        for ax in axes:
            ax.axvspan(s, s + WINDOW - 1, color="red", alpha=0.30, zorder=0)
        axes[0].annotate(
            f"maintenance\n{s}-{s + WINDOW - 1}",
            xy=(s + WINDOW / 2, axes[0].get_ylim()[1]),
            xytext=(s + WINDOW / 2, axes[0].get_ylim()[1] * 1.12),
            ha="center",
            color="red",
            fontsize=9,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "red"},
        )

    for f in failures:  # failure outages
        for ax in axes:
            ax.axvspan(f, f + 23, color="darkorange", alpha=0.35, zorder=1)
        axes[2].annotate(
            "failure (24h outage)",
            xy=(f + 12, 0.5),
            xycoords=("data", "axes fraction"),
            fontsize=8,
            color="darkorange",
            ha="center",
            rotation=90,
            va="center",
        )

    if failures and not windows:
        axes[0].set_title(
            f"Optimal policy: skip maintenance ({len(failures)} failure(s) drawn)",
            loc="right",
        )

    axes[2].set_xlabel("Hour of horizon")
    axes[0].set_title(title)
    fig.tight_layout()

    if show:
        plt.show()
    return fig
