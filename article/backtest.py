"""article/backtest.py

THE EXPERIMENT: three maintenance policies, compared on simulated revenue.

  do-nothing : never maintain  (windows = [])
  nominal    : multistage MILP at rho = 0 — plans with the failure hazard,
               trusts scenario means  (the risk-neutral benchmark)
  robust     : multistage at rho > 0 — plans against a joint ambiguity ball
               over scenarios AND failures

Evaluation: common random numbers (seed stream [BASE_SEED, i] shared across
policies), multi-failure per-hour simulator, crew cost subtracted.

Headline statistics (paired, per simulation, minimal variance):
  value-of-planning : nominal_profit(i) - do-nothing_profit(i)
  robustness premium: nominal_profit(i) - robust_profit(i)

Reference for 'regret' columns is the NOMINAL policy (project decision):
the robust policy's expected shortfall is then attributable to robustness
alone, because the simulated world is exactly the nominal planner's model.

Writes with outdir:
  <outdir>/backtest_long_<rho>_<nsim>.csv     (one row per policy x sim)
  <outdir>/backtest_summary_<rho>_<nsim>.csv  (one row per policy)

Run: python -m article.main [--rho 0.05] [--nsim 1000] [--outdir results]
"""

from __future__ import annotations

import numpy as np

from article.data import crew_cost
from article.models import multistage
from article.reporting import ensure_dir
from article.reporting import save_long
from article.simulate import simulate_realization

BASE_SEED = 1234
DEFAULT_RHO = 0.05
REFERENCE = "nominal"  # paired deltas are vs. this policy


def policies(rho: float) -> dict[str, list[int]]:
    """The three candidate policies' window lists."""
    nominal = multistage.run(rho=0.0)
    robust = multistage.run(rho=rho)
    return {
        "do-nothing": [],
        "nominal": nominal.extras["windows"],
        "robust": robust.extras["windows"],
    }


def evaluate(
    policy_windows: dict[str, list[int]], nsim: int = 1000, base_seed: int = BASE_SEED
) -> dict[str, dict[str, np.ndarray]]:
    """Simulate nsim horizon realizations per policy with common random
    numbers (stream [base_seed, i] shared across policies). Returns
    {name: {"profit": (nsim,), "n_fail": (nsim,)}}."""
    results = {
        name: {"profit": np.empty(nsim), "n_fail": np.empty(nsim)} for name in policy_windows
    }
    for name, windows in policy_windows.items():
        for i in range(nsim):
            rng = np.random.default_rng([base_seed, i])
            sim = simulate_realization(windows, rng)
            results[name]["profit"][i] = sim["profit"]
            results[name]["n_fail"][i] = len(sim["failures"])
    return results


def paired_deltas(results: dict, reference: str = REFERENCE) -> dict[str, np.ndarray]:
    """Per-simulation paired profit differences vs. the reference policy.
    Positive = the reference did better. Minimal variance under CRN."""
    ref = results[reference]["profit"]
    return {name: ref - res["profit"] for name, res in results.items()}


def run(
    rho: float = DEFAULT_RHO,
    nsim: int = 1000,
    show: bool = True,
    outdir: str | None = None,
):
    pol = policies(rho)
    results = evaluate(pol, nsim=nsim)
    deltas = paired_deltas(results)  # vs. nominal reference

    # ------------------------------------------------------------ report
    print(
        f"\nMaintenance-policy comparison: {nsim} paired simulations "
        f"(robust rho={rho}), reference = nominal\n"
    )
    header = (
        f"{'policy':<12} {'windows':<28} {'mean profit':>12} "
        f"{'std':>9} {'p5':>10} {'E[fails]*':>10} {'crew':>8} "
        f"{'d vs nominal':>13}"
    )
    print(header)
    print("-" * len(header))
    for name in pol:
        prof = results[name]["profit"]
        wins = pol[name]
        wtxt = str(wins) if len(wins) <= 4 else str(wins[:2])[:-1] + ", ...]"
        crew = sum(crew_cost(s) for s in wins)
        print(
            f"{name:<12} {wtxt:<28} {prof.mean():>12,.0f} {prof.std():>9,.0f} "
            f"{np.percentile(prof, 5):>10,.0f} "
            f"{results[name]['n_fail'].mean():>10.2f} {crew:>8,.0f} "
            f"{deltas[name].mean():>13,.0f}"
        )
    print("* E[fails]: per-hour failure draws; may exceed WEEKS (multi-failure).")
    if "do-nothing" in results and "nominal" in results:
        vp = float(-(results["do-nothing"]["profit"] - results["nominal"]["profit"]).mean())
        rp = float(deltas["robust"].mean())
        print(f"\nvalue of planning   (nominal - do-nothing): {vp:,.0f}")
        print(f"robustness premium  (nominal - robust)     : {rp:,.0f}")

    # ------------------------------------------------------------ persist
    if outdir:
        ensure_dir(outdir)
        tag = f"rho{rho}_nsim{nsim}"
        long_rows = [
            {
                "policy": name,
                "sim": i,
                "profit": float(res["profit"][i]),
                "n_fail": int(res["n_fail"][i]),
                "windows": ";".join(map(str, pol[name])),
                "rho": rho,
            }
            for name, res in results.items()
            for i in range(nsim)
        ]
        save_long(f"{outdir}/backtest_long_{tag}.csv", long_rows)
        summary_rows = [
            {
                "policy": name,
                "windows": ";".join(map(str, pol[name])),
                "mean_profit": float(results[name]["profit"].mean()),
                "std_profit": float(results[name]["profit"].std()),
                "p5_profit": float(np.percentile(results[name]["profit"], 5)),
                "mean_failures": float(results[name]["n_fail"].mean()),
                "crew": sum(crew_cost(s) for s in pol[name]),
                "paired_delta_vs_nominal": float(deltas[name].mean()),
                "ci95_delta": float(1.96 * deltas[name].std(ddof=1) / np.sqrt(nsim))
                if nsim > 1
                else 0.0,
                "rho": rho,
            }
            for name in pol
        ]
        save_long(f"{outdir}/backtest_summary_{tag}.csv", summary_rows)

    # ------------------------------------------------------------ figure
    if show:
        import matplotlib.pyplot as plt

        names = list(pol)
        profits = [results[n]["profit"] for n in names]
        try:
            import pandas as pd
            import seaborn as sns

            long = pd.DataFrame(
                [(n, p_) for n, d in zip(names, profits, strict=True) for p_ in d],
                columns=["policy", "realized profit"],
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=long, x="policy", y="realized profit", ax=ax)
            sns.stripplot(
                data=long,
                x="policy",
                y="realized profit",
                ax=ax,
                alpha=0.15,
                size=2,
                color="0.3",
            )
        except ImportError:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.boxplot(profits, tick_label=names)  # ty: ignore[unknown-argument]
            ax.set_ylabel("Realized profit")
        ax.set_title(f"Realized 4-week profit by policy ({nsim} paired sims, rho={rho})")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        plt.show()
    return results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--rho", type=float, default=DEFAULT_RHO)
    ap.add_argument("--nsim", type=int, default=1000)
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    run(args.rho, args.nsim, outdir=args.outdir, show=not args.no_show)
