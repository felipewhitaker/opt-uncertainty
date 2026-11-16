"""article/backtest.py

EXPERIMENT 1 -- policy ladder under the true model: baseline / linear /
dddro(rho) / multistage(rho), all evaluated with common random numbers.

This module also hosts the SHARED EVALUATION CORE (evaluate) used by every
experiment in the package (endogeneity reuses it), so all experiments share
identical simulation semantics and seeds:

    evaluate(policies: {name: windows}, nsim, base_seed)
        -> {name: {"profit": ndarray, "n_fail": ndarray}}

Simulation (article.simulate.simulate_realization): fresh (g, p) path from
the same generative process, at most one failure per week (hour ~ lambda_t
of the POLICY), 24h outages, crew cost subtracted.

With outdir=..., writes:
  <outdir>/backtest_long_<rho>_<nsim>.csv     (one row per policy x sim)
  <outdir>/backtest_summary_<rho>_<nsim>.csv  (one row per policy)

Known approximations (deliberate): policies are here-and-now commitments
(no re-optimization after realized failures); one failure per week cap.

Run: python -m article.main --backtest [--rho 0.05] [--nsim 1000] [--outdir results]
"""

from __future__ import annotations

import argparse

import numpy as np

from article.data import crew_cost
from article.models import get
from article.reporting import ensure_dir, save_long
from article.simulate import simulate_realization

BASE_SEED = 1234
DEFAULT_RHO = 0.05


def policies(rho: float) -> dict[str, list[int]]:
    """Name -> window list for the default candidate ladder."""
    lin = get("linear").run()
    dd = get("dddro").run(rho=rho)
    ms = get("multistage").run(rho=rho)
    return {
        "baseline": [],
        "linear": lin.extras["windows"],
        "dddro": dd.extras["windows"],
        "multistage": ms.extras["windows"],
    }


def evaluate(policies: dict[str, list[int]], nsim: int = 500,
             base_seed: int = BASE_SEED) -> dict[str, dict[str, np.ndarray]]:
    """Simulate nsim horizon realizations per policy with common random
    numbers (stream [base_seed, i] shared across policies). Returns
    {name: {"profit": (nsim,), "n_fail": (nsim,)}}.

    IMPORTANT: call OUTSIDE any planning context -- the simulator must always
    run under the TRUE hazard constants of article.data.
    """
    results = {name: {"profit": np.empty(nsim), "n_fail": np.empty(nsim)}
               for name in policies}
    for name, windows in policies.items():
        for i in range(nsim):
            rng = np.random.default_rng([base_seed, i])
            sim = simulate_realization(windows, rng)
            results[name]["profit"][i] = sim["profit"]
            results[name]["n_fail"][i] = len(sim["failures"])
    return results


def paired_regret(results: dict, reference: str = "multistage") -> dict[str, np.ndarray]:
    """Per-simulation paired profit differences vs. a reference policy.
    Paired differences (common random numbers) have far lower variance than
    raw profits -- this is the statistic the article's significance claims
    should rest on."""
    ref = results[reference]["profit"]
    return {name: ref - res["profit"] for name, res in results.items()}


def run(rho: float = DEFAULT_RHO, nsim: int = 500, show: bool = True,
        outdir: str | None = None):
    pol = policies(rho)
    results = evaluate(pol, nsim=nsim)
    regrets = paired_regret(results, reference="multistage")

    # ------------------------------------------------------------ report
    print(f"\nBacktest (policy ladder): {nsim} simulated horizons, "
          f"rho={rho}, paired vs. multistage\n")
    header = (f"{'policy':<12} {'windows':<28} {'mean profit':>12} {'std':>9} "
              f"{'p5':>10} {'E[fails]':>9} {'crew':>8} {'regret':>8}")
    print(header)
    print("-" * len(header))
    for name in pol:
        prof = results[name]["profit"]
        wins = pol[name]
        wtxt = str(wins) if len(wins) <= 4 else str(wins[:2])[:-1] + ", ...]"
        crew = sum(crew_cost(s) for s in wins)
        print(f"{name:<12} {wtxt:<28} {prof.mean():>12,.0f} {prof.std():>9,.0f} "
              f"{np.percentile(prof, 5):>10,.0f} "
              f"{results[name]['n_fail'].mean():>9.2f} {crew:>8,.0f} "
              f"{regrets[name].mean():>8,.0f}")

    # ------------------------------------------------------------ persist
    if outdir:
        ensure_dir(outdir)
        tag = f"rho{rho}_nsim{nsim}"
        long_rows = [
            {"experiment": "backtest", "policy": name, "sim": i,
             "profit": float(res["profit"][i]), "n_fail": int(res["n_fail"][i]),
             "windows": ";".join(map(str, pol[name])), "rho": rho}
            for name, res in results.items() for i in range(nsim)
        ]
        save_long(f"{outdir}/backtest_long_{tag}.csv", long_rows)
        summary_rows = [
            {"policy": name,
             "windows": ";".join(map(str, pol[name])),
             "mean_profit": float(results[name]["profit"].mean()),
             "std_profit": float(results[name]["profit"].std()),
             "p5_profit": float(np.percentile(results[name]["profit"], 5)),
             "mean_failures": float(results[name]["n_fail"].mean()),
             "crew": sum(crew_cost(s) for s in pol[name]),
             "paired_regret_vs_multistage": float(regrets[name].mean()),
             "rho": rho}
            for name in pol
        ]
        save_long(f"{outdir}/backtest_summary_{tag}.csv", summary_rows)

    # ------------------------------------------------------------ figure
    if show:
        import matplotlib.pyplot as plt
        names = list(pol)
        data_pl = [results[n]["profit"] for n in names]
        try:
            import pandas as pd
            import seaborn as sns
            long = pd.DataFrame([(n, p_) for n, d in zip(names, data_pl)
                                 for p_ in d],
                                columns=["policy", "realized profit (EUR)"])
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.boxplot(data=long, x="policy", y="realized profit (EUR)", ax=ax)
            sns.stripplot(data=long, x="policy", y="realized profit (EUR)",
                          ax=ax, alpha=0.15, size=2, color="0.3")
        except ImportError:
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.boxplot(data_pl, tick_label=names)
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
    ap.add_argument("--outdir", type=str, default=None)
    args = ap.parse_args()
    run(args.rho, args.nsim, outdir=args.outdir)
