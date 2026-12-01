"""article/visualization.py

Renders the solution of ANY model in article.models: all return the uniform
article.data.Solution, so a single plotting routine suffices -- pass
`--model linear | dddro | multistage` on the command line (or call
plot_solution yourself) and only the title/extras change.

CONSUMED CONTRACT (all of it from Solution): action, objective, and
extras["model"], extras["windows"] (absolute start hours), optional
extras["rho"], extras["age_end"]. MAY NOT assume: any other extras key
(every read is .get() with a sane fallback), or window ordering (windows
are used purely as spans).

COUPLING (kept deliberately): the failure panel calls
article.simulate.simulate_failures, so this figure stays consistent with the
simulator's failure model by construction. Change one, review the other.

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

from article.data import A0, LOSSES, T_TOT, WEEKS, WINDOW, Action, G, P, Solution, T, v
from article.simulate import simulate_failures

try:
    import pandas as pd
    import seaborn as sns
except ImportError:  # graceful fallback to pure matplotlib
    pd = None
    sns = None

SIM_SEED = 7  # failure-realization seed for the illustration figure


def revenue_series(sol: Solution) -> np.ndarray:
    """Scenario-mean hourly revenue (EUR/h) over the full horizon: v with
    every window in sol.extras['windows'] zeroed. Failures are NOT applied
    here -- plot_solution overlays a seeded realization on top."""
    r = v.copy()
    for s in sol.extras.get("windows", []):
        r[s : s + WINDOW] = 0.0
    return r


def _line_with_band(ax, scenarios: np.ndarray, color: str, ylabel: str) -> None:
    """Plot a scenario ensemble (2-D: scenarios x hours) as a mean line plus a
    10-90% percentile band across the scenario axis (axis 0). Uses seaborn's
    errorbar=('pi', 80) when available, else matplotlib fill_between."""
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
    """Three-panel figure for any Solution: (1) generation scenario band (MW),
    (2) price scenario band (EUR/MWh, zero line drawn), (3) realized revenue
    for ONE seeded failure realization (EUR/h) under the policy's windows,
    plus a fresh seeded draw of the failure process from
    simulate.simulate_failures. Maintenance windows shaded red, forced
    outages shaded orange, week boundaries dotted. Returns the figure (shown
    unless show=False). Reproducible for a given sol + sim_seed."""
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


def plot_rho_distributions(
    action: Action | None = None,
    rhos: tuple[float, ...] = (0.0, 0.01, 0.05, 0.1, 0.3),
    show: bool = True,
):
    """How the KL radius rho reshapes the adversary's chosen failure
    distribution for a FIXED action (default: the skip policy).

    Left panel: conditional distribution of the FAILURE HOUR (week 0), i.e.
    q over hours 0..T-1 renormalized to sum 1 -- the 'no failure' mass is
    excluded, otherwise it (~ >= 0.9) flattens everything else. Black dashed
    = nominal p_hat(a); colored lines = worst case q*(rho) with intensity
    growing in rho. The chosen maintenance window (if any) is shaded grey.

    Right panel: worst-case expected loss sup_q E_q[loss] (EUR) as a function
    of rho, up to slightly beyond the saturation radius kmax where the ball
    swallows the point mass on the costliest hour (then sup = max(LOSSES)).

    Contract: reads ONLY the public dddro seam (nominal_probs,
    kl_ball_worst_case) and data.LOSSES -- no model internals, no Pyomo.
    Returns the figure; shown unless show=False.
    """
    import matplotlib.pyplot as plt

    from article.models.dddro import kl_ball_worst_case, nominal_probs

    p = nominal_probs(action)  # length T+1, sums to 1
    losses = LOSSES  # EUR per outcome (failure at t / none)
    i_star = int(losses.argmax())  # costliest failure hour
    kmax = float(-np.log(p[i_star]))  # KL radius of the corner point mass

    fig, (ax_q, ax_v) = plt.subplots(1, 2, figsize=(14, 4.5))

    ax_q.plot(
        np.arange(T),
        p[:T] / p[:T].sum(),
        color="black",
        ls="--",
        lw=1.2,
        label="nominal $\\hat{p}(a)$",
    )
    alphas = np.linspace(0.25, 0.9, len(rhos)) if rhos else ()
    for alpha, rho in zip(alphas, rhos):
        _, q = kl_ball_worst_case(p, losses, float(rho))
        qc = q[:T] / q[:T].sum()
        ax_q.plot(np.arange(T), qc, lw=1.0, alpha=alpha, label=f"$\\rho$={rho:g}")
    if action is not None:
        ax_q.axvspan(action, action + WINDOW - 1, color="grey", alpha=0.25, zorder=0)
        ax_q.annotate(
            f"window\n{action}",
            xy=(action + WINDOW / 2, ax_q.get_ylim()[1]),
            ha="center",
            va="top",
            fontsize=8,
            color="grey",
        )
    ax_q.set_xlabel("Failure hour (week 0)")
    ax_q.set_ylabel("P(failure hour | failure)")
    ax_q.set_title(
        f"Worst-case failure-hour distribution"
        f"{' (skip)' if action is None else f', action={action}'}"
    )
    ax_q.legend(fontsize=8)
    ax_q.grid(alpha=0.3)

    grid = np.linspace(0.0, 1.2 * kmax, 121)
    vals = [kl_ball_worst_case(p, losses, float(r))[0] for r in grid]
    ax_v.plot(grid, vals, lw=1.2)
    ax_v.axhline(float(losses.max()), color="grey", lw=0.8, ls="--")
    ax_v.annotate(
        f"corner: {losses.max():,.0f} EUR\n(all mass on hour {i_star})",
        xy=(grid[-1], losses.max()),
        ha="right",
        va="top",
        fontsize=8,
        color="grey",
    )
    for rho in rhos:  # mark the inspected radii
        ax_v.axvline(rho, color="grey", lw=0.6, ls=":", alpha=0.6)
    ax_v.set_xlabel("$\\rho$ (nats)")
    ax_v.set_ylabel("sup$_q$ E$_q$[loss] (EUR)")
    ax_v.set_title("Value of the ambiguity ball")
    ax_v.grid(alpha=0.3)

    fig.suptitle(
        "Decision-dependent DRO: effect of the KL radius on the "
        "adversary's distribution",
        fontsize=11,
    )
    fig.tight_layout()

    if show:
        plt.show()
    return fig

def plot_backtest(results: dict, show: bool = True):
    """Visualize main.py's backtest payload {model: {'profit': ndarray(EUR,
    per sim), 'n_failures': ndarray, 'windows': ndarray, 'yardstick': float}}.

    Panels (one row per model, shared x-scale):
      1. histogram of realized profit (EUR) over the nsim simulations,
         with the model's nominal yardstick marked (dashed line) -- the
         yardstick is the EXPECTED cost of the policy, so the simulated
         profit distribution should center near minus-yardstick (+ noise
         from the fresh (g, p) draws);
      2. histogram of the number of failures per realization.

    Contract: consumes only the keys above; tolerant to missing
    'yardstick'. Returns the figure; shown unless show=False.
    """
    import matplotlib.pyplot as plt

    names = list(results.keys())
    fig, axes = plt.subplots(len(names), 2,
                             figsize=(12, 3.0 * max(len(names), 1)),
                             squeeze=False)
    for i, name in enumerate(names):
        r = results[name]
        axes[i][0].hist(r["profit"], bins=40, color="tab:blue", alpha=0.75)
        if "yardstick" in r:
            axes[i][0].axvline(-r["yardstick"], color="crimson", ls="--", lw=1.2,
                               label=f"nominal yardstick {-r['yardstick']:,.0f} EUR")
            axes[i][0].legend(fontsize=8)
        axes[i][0].set_ylabel(f"{name}\n(sims)")
        axes[i][0].grid(alpha=0.3)
        axes[i][1].hist(r["n_failures"], bins=np.arange(-0.5, WEEKS + 1.5),
                        color="darkorange", alpha=0.75)
        axes[i][1].set_ylabel("(sims)")
        axes[i][1].grid(alpha=0.3)
    axes[0][0].set_title("Realized profit (EUR)")
    axes[0][1].set_title("Failures per realization")
    for ax in axes[-1]:
        ax.set_xlabel("EUR" if ax is axes[-1][0] else "count")
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_rho_tilt(action: Action | None = None,
                  rhos: tuple[float, ...] = (0.0, 0.05, 0.2, 0.5, 1.5),
                  show: bool = True):
    """How the KL radius rho tilts the failure distribution for a FIXED
    action (default: skip). Two panels:

      Left : P(failure hour | failure) over week 0 -- black dashed nominal
             p_hat(a), colored lines worst-case q(rho), color/alpha coded
             growing in rho. Conditional because the 'no failure' mass
             (>= 0.9) would otherwise flatten everything.
      Right: the implied multiplicative tilt weight exp(b*loss) per hour,
             shown against LOSSES (grey). This is the adversary's shape:
             hours where it exceeds 1 gain mass, hours below 1 lose it.
             rho=0 is omitted here (weight == 1 identically).

    Contract: reads only models.dddro.kl_ball_worst_case / nominal_probs
    and data.LOSSES. Returns the figure.
    """
    import matplotlib.pyplot as plt
    from article.models.dddro import kl_ball_worst_case, nominal_probs

    p = nominal_probs(action)                 # length T+1, last cell = no failure
    ell = LOSSES                              # EUR per outcome
    hours = np.arange(T)

    fig, (ax_q, ax_w) = plt.subplots(1, 2, figsize=(14, 4.5))

    # ---- left: nominal vs tilted conditional failure-hour distributions
    cond = p[:T] / p[:T].sum()
    ax_q.plot(hours, cond, color="black", ls="--", lw=1.3, label=r"nominal $\hat p$")
    for rho in rhos:
        _, q = kl_ball_worst_case(p, ell, float(rho))
        qc = q[:T] / q[:T].sum()
        frac = 0.0 if rho == rhos[-1] else (rho - rhos[0]) / max(rhos[-1] - rhos[0], 1e-9)
        ax_q.plot(hours, qc, lw=1.0,
                  color=plt.cm.viridis(frac), alpha=0.5 + 0.5 * frac,
                  label=rf"$\rho={rho:g}$")
    if action is not None:
        ax_q.axvspan(action, action + WINDOW - 1, color="grey", alpha=0.25, zorder=0)
    ax_q.set_xlabel("Failure hour (week 0)")
    ax_q.set_ylabel("P(failure hour | failure)")
    ax_q.set_title(f"Worst-case tilt of the failure distribution"
                   f"{' (skip)' if action is None else f', action={action}'}")
    ax_q.legend(fontsize=8)
    ax_q.grid(alpha=0.3)

    # ---- right: the exponential weights behind each q
    ax_w.plot(hours, ell[:T], color="grey", lw=0.8, ls=":",
              label="loss profile (EUR)")
    for rho in rhos:
        if rho <= 0.0:
            continue
        _, q = kl_ball_worst_case(p, ell, float(rho))
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(p[:T] > 0, q[:T] / p[:T], np.nan)   # = exp(b*ell)/Z
        frac = (rho - rhos[1]) / max(rhos[-1] - rhos[1], 1e-9)
        ax_w.plot(hours, w, lw=1.0, color=plt.cm.viridis(frac),
                  alpha=0.5 + 0.5 * frac, label=rf"$\rho={rho:g}$")
    ax_w.axhline(1.0, color="black", lw=0.8, ls="--")
    ax_w.set_xlabel("Failure hour (week 0)")
    ax_w.set_ylabel("tilt weight  $q/\hat p$  (x1 = unchanged)")
    ax_w.set_title(r"The adversary's exponential tilt $\exp(b\,\ell)$")
    ax_w.legend(fontsize=8)
    ax_w.grid(alpha=0.3)

    fig.tight_layout()
    if show:
        plt.show()
    return fig