"""article/backtest.py

Suggestion #1: Monte Carlo policy evaluation ("rolling backtest", simplistic
version as agreed). The candidate policies are fixed HERE-AND-NOW by the
models; reality is then simulated nsim times and the realized profit of each
policy is compared.

Policies evaluated:
  baseline     : never maintain (the yardstick every gain must beat)
  linear       : week-0 nominal MILP window (nothing in weeks 1-3)
  dddro(rho)   : week-0 DD-DRO window (nothing in weeks 1-3)
  multistage(rho): rho=0 -> 4-week here-and-now MILP; rho>0 -> rolling DD-DRO

Simulation: article.simulate.simulate_realization -- fresh (g, p) path from
the same generative process, at most one failure per week (hour ~ lambda_t),
24h outages, crew cost subtracted. Common random numbers across policies
(same base seed), so profit differences are attributable to the POLICY, not
the draw.

Known approximations (deliberate):
  * policies do NOT react to realized failures (no re-optimization mid-week);
    this evaluates the commitment value of each here-and-now policy.
  * the simulator draws at most one failure per week, matching the models'
    nominal scenario space -- if you relax that in the models, relax here.

Run: python -m article.backtest [--rho 0.05] [--nsim 500]
    python -m article.main --backtest
"""

import argparse

import numpy as np

from article.data import crew_cost
from article.models import get
from article.simulate import simulate_realization

BASE_SEED = 1234
DEFAULT_RHO = 0.05


def policies(rho: float) -> dict[str, list[int]]:
    """Name -> window list for every candidate policy."""
    lin = get("linear").run()
    dd = get("dddro").run(rho=rho)
    ms = get("multistage").run(rho=rho)
    return {
        "baseline": [],
        "linear": lin.extras["windows"],
        "dddro": dd.extras["windows"],
        "multistage": ms.extras["windows"],
    }


def run(rho: float = DEFAULT_RHO, nsim: int = 500, show: bool = True):
    pol = policies(rho)

    results = {name: {"profit": [], "n_fail": []} for name in pol}
    for name, windows in pol.items():
        for i in range(nsim):  # common random numbers:
            rng = np.random.default_rng([BASE_SEED, i])  # same draws per policy
            sim = simulate_realization(windows, rng)
            results[name]["profit"].append(sim["profit"])
            results[name]["n_fail"].append(len(sim["failures"]))

    # ------------------------------------------------------------ report
    print(f"\nBacktest: {nsim} simulated horizons (4 weeks), rho={rho}\n")
    header = (
        f"{'policy':<12} {'windows':<28} {'mean profit':>12} {'std':>9} "
        f"{'p5':>10} {'E[fails]':>9} {'crew':>8}"
    )
    print(header)
    print("-" * len(header))
    for name in pol:
        prof = np.array(results[name]["profit"])
        wins = pol[name]
        wtxt = str(wins) if len(wins) <= 4 else str(wins[:2])[:-1] + ", ...]"
        crew = sum(crew_cost(s) for s in wins)
        print(
            f"{name:<12} {wtxt:<28} {prof.mean():>12,.0f} {prof.std():>9,.0f} "
            f"{np.percentile(prof, 5):>10,.0f} "
            f"{np.mean(results[name]['n_fail']):>9.2f} {crew:>8,.0f}"
        )

    # ------------------------------------------------------------ box plot
    fig = None
    if show:
        import matplotlib.pyplot as plt

        names = list(pol)
        data = [results[n]["profit"] for n in names]
        try:
            import pandas as pd
            import seaborn as sns

            long = pd.DataFrame(
                [(n, p_) for n, d in zip(names, data) for p_ in d],
                columns=["policy", "realized profit (EUR)"],
            )
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.boxplot(data=long, x="policy", y="realized profit (EUR)", ax=ax)
            sns.stripplot(
                data=long,
                x="policy",
                y="realized profit (EUR)",
                ax=ax,
                alpha=0.15,
                size=2,
                color="0.3",
            )
        except ImportError:
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.boxplot(data, tick_label=names)  # ty: ignore[unknown-argument]
            ax.set_ylabel("Realized profit (EUR)")
        ax.set_title(f"Realized 4-week profit by policy ({nsim} sims, rho={rho})")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        plt.show()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--rho", type=float, default=DEFAULT_RHO)
    ap.add_argument("--nsim", type=int, default=500)
    args = ap.parse_args()
    run(args.rho, args.nsim)
