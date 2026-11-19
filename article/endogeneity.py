"""article/endogeneity.py

EXPERIMENT 2 -- the price of ignoring (or mis-specifying) decision-dependence.

Design
------
Every planner faces the SAME physical world -- failures truly follow
lambda_t = LAM0 + K * age_t -- but they PLAN under different BELIEFS:

  view            planning hazard             expected behaviour
  --------------  --------------------------  -------------------------------
  exogenous       K_plan = 0 (flat lambda0)   maintenance is pure cost -> skip
  underestimate   K_plan = m * K_true, m < 1  too few windows -> excess failures
  true            K_plan = K_true             the benchmark policy
  overestimate    K_plan = m * K_true, m > 1  too many windows -> wasted crew

Mechanics: policies are built with article.models.multistage under each
belief (planning_view patches article.data's hazard constants during policy
building only; the models read them dynamically). Evaluation uses the SHARED
backtest.evaluate (common random numbers, TRUE hazard always).

Statistics: regret is PAIRED per simulation (profit_true(i) - profit_view(i)),
whose std is far below raw profit std, so ~100 EUR differences are resolvable
at nsim ~ 1000.

Levers to widen the gaps (constants live in article.data):
  * make the optimal window count steeply interior: raise K (3-5e-5) or lower
    CREW_COST so several windows pay decisively (near-break-even marginal
    windows make mis-specification cheap);
  * raise stakes: OUTAGE = 48, WEEKS = 8, A0 = 240 (worn equipment: first
    window decisive, punishes under-estimators specifically);
  * report regret as a share of the exogenous regret (the achievable range).

With outdir=..., writes:
  <outdir>/endogeneity_long_<rho>_<nsim>.csv     (one row per view x sim)
  <outdir>/endogeneity_summary_<rho>_<nsim>.csv   (one row per view, with CI)

Run: python -m article.main --endogeneity [--rho 0] [--nsim 1000]
                            [--mispec 0.1 0.5 2.0 4.0] [--outdir results]
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager

import numpy as np

from article import data
from article.data import Solution
from article.models import get
from article.reporting import ensure_dir, save_long


@contextmanager
def planning_view(k_factor: float = 1.0, lam0: float | None = None):
    """Patch article.data's hazard constants while POLICY BUILDING only.

    k_factor scales the wear-growth slope (K_plan = k_factor * K_true);
    lam0 overrides the baseline level (default: true value). Restoration is
    guaranteed even if a solver raises, so the simulator can never inherit a
    patched view.
    """
    saved = (data.LAM0, data.K)
    data.LAM0 = saved[0] if lam0 is None else float(lam0)
    data.K = saved[1] * float(k_factor)  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        data.LAM0, data.K = saved


def build_views(mispec: tuple[float, ...], rho: float) -> dict[str, list[int]]:
    """Plan one multistage policy per belief. 'exogenous' (m=0) and 'true'
    (m=1) are always included; mispec supplies the other factors."""
    factors = [0.0] + sorted(m for m in mispec if 0.0 < m != 1.0) + [1.0]
    out: dict[str, list[int]] = {}
    for m in factors:
        name = "exogenous" if m == 0.0 else ("true" if m == 1.0 else f"K x {m:g}")
        with planning_view(k_factor=m):
            sol: Solution = get("multistage").run(rho=rho)
        out[name] = list(sol.extras["windows"])
    return out


def run(
    rho: float = 0.0,
    nsim: int = 1000,
    mispec: tuple[float, ...] = (0.1, 0.5, 2.0, 4.0),
    show: bool = True,
    outdir: str | None = None,
):
    pol = build_views(mispec, rho)
    results = evaluate(pol, nsim=nsim)  # true hazard, common RNG

    # ------------------------------------------------------------ report
    true_prof = results["true"]["profit"]
    scale = float(true_prof.mean() - results["exogenous"]["profit"].mean())
    print(
        f"\nPrice of ignoring endogeneity: {nsim} paired simulations "
        f"(planner = multistage, rho={rho})\n"
    )
    header = (
        f"{'view':<12} {'planned windows':<30} {'mean profit':>12} "
        f"{'regret':>9} {'95% CI':>16} {'sig.':>5} {'share':>7} {'E[fails]':>9}"
    )
    print(header)
    print("-" * len(header))
    shares, regrets_by_name = {}, {}
    for name in pol:
        prof = results[name]["profit"]
        diff = true_prof - prof  # PAIRED regret per simulation
        mean = float(diff.mean())
        ci = 1.96 * float(diff.std(ddof=1)) / np.sqrt(nsim)
        sig = "yes" if ci > 0 and mean - ci > 0 else ""
        shares[name] = mean / scale if scale else float("nan")
        regrets_by_name[name] = (mean, ci)
        wins = pol[name]
        wtxt = str(wins) if len(wins) <= 4 else str(wins[:2])[:-1] + ", ...]"
        print(
            f"{name:<12} {wtxt:<30} {prof.mean():>12,.0f} {mean:>9,.0f} "
            f"{'+/- %6.0f' % ci:>16} {sig:>5} {shares[name]:>6.0%} "  # noqa: UP031
            f"{results[name]['n_fail'].mean():>9.2f}"
        )
    print(
        f"\nachievable range (exogenous regret): {scale:,.0f} EUR = 100%; "
        f"'share' expresses each view's regret on that scale."
    )

    # ------------------------------------------------------------ persist
    if outdir:
        ensure_dir(outdir)
        tag = f"rho{rho}_nsim{nsim}"
        long_rows = [
            {
                "experiment": "endogeneity",
                "view": name,
                "sim": i,
                "profit": float(results[name]["profit"][i]),
                "n_fail": int(results[name]["n_fail"][i]),
                "windows": ";".join(map(str, pol[name])),
                "paired_regret_vs_true": float(
                    true_prof[i] - results[name]["profit"][i]
                ),
                "rho": rho,
            }
            for name in results
            for i in range(nsim)
        ]
        save_long(f"{outdir}/endogeneity_long_{tag}.csv", long_rows)
        summary_rows = [
            {
                "view": name,
                "windows": ";".join(map(str, pol[name])),
                "mean_profit": float(results[name]["profit"].mean()),
                "mean_failures": float(results[name]["n_fail"].mean()),
                "paired_regret_vs_true": regrets_by_name[name][0],
                "ci95": regrets_by_name[name][1],
                "share_of_exogenous": shares[name],
                "rho": rho,
            }
            for name in pol
        ]
        save_long(f"{outdir}/endogeneity_summary_{tag}.csv", summary_rows)

    # ------------------------------------------------------------ figure
    fig = None
    if show:
        import matplotlib.pyplot as plt

        names = list(pol)
        regrets = [regrets_by_name[n][0] for n in names]
        cis = [regrets_by_name[n][1] for n in names]
        order = np.argsort(regrets)[::-1]
        names = [names[i] for i in order]
        regrets = [regrets[i] for i in order]
        cis = [cis[i] for i in order]
        colors = [
            "tab:red"
            if n == "exogenous"
            else "tab:green"
            if n == "true"
            else "tab:grey"
            for n in names
        ]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(names, regrets, yerr=cis, capsize=4, color=colors)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("Paired regret vs. true view (EUR, 95% CI)")
        ax.set_title(
            "Price of planning under a mis-specified hazard\n"
            f"({nsim} paired simulations, rho={rho})"
        )
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        plt.show()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--rho", type=float, default=0.0)
    ap.add_argument("--nsim", type=int, default=1000)
    ap.add_argument(
        "--mispec",
        type=float,
        nargs="*",
        default=(0.1, 0.5, 2.0, 4.0),
        help="K mis-specification factors m (K_plan = m * K_true)",
    )
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    run(
        args.rho,
        args.nsim,
        tuple(args.mispec),
        outdir=args.outdir,
        show=not args.no_show,
    )
