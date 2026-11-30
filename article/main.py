"""article/main.py

Unified entry point for the article's models and experiments.

Usage:
    # single-model inspection (plots the chosen schedule + failure draw)
    python -m article.main                          # linear model
    python -m article.main --model dddro            # single-week DRO
    python -m article.main --model multistage        # 4-week MILP / rolling DRO

    # experiments (persist results with --outdir results)
    python -m article.main --backtest --nsim 1000 --outdir results
    python -m article.main --endogeneity --nsim 1000 --outdir results
    python -m article.main --endogeneity --nsim 1000 --mispec 0.5 --outdir results

CONSUMED CONTRACTS (everything main.py relies on -- see INTERFACES.md):
    models.get(name)          -> module exposing run(rho) -> Solution
    Solution.action/objective + extras["model"/"windows"/"rho"]
    simulate.simulate_realization(windows, rng) -> realization dict
    visualization.plot_solution(sol)

rho semantics per model (dispatch is BY NAME, not by capability probing):
    linear      : ignored (nominal model, no ambiguity ball)
    dddro       : KL ambiguity radius (nats); default 0.05
    multistage  : rho == 0 -> here-and-now MILP; rho > 0 -> rolling DD-DRO.
                  CHANGING rho CHANGES THE ALGORITHM, not just a parameter
                  value -- keep this in mind when sweeping (scripts/rho_sweep.sh).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from article import data
from article.models import MODELS, get
from article.simulate import simulate_realization
from article.visualization import plot_solution


# ------------------------------------------------------------------ helpers
def _describe(sol) -> str:
    """Human-readable one-liner for a Solution: model, windows, objective."""
    wins = sol.extras.get("windows", [])
    rho = sol.extras.get("rho")
    act = f"{len(wins)} window(s) at hours {wins}" if wins else "skip maintenance"
    tail = f" (rho={rho})" if rho is not None else ""
    return (
        f"[{sol.extras.get('model', '?')}] {act} — "
        f"objective {sol.objective:,.0f} EUR{tail}"
    )


def _report(payload: dict, outdir: Path, stem: str) -> None:
    """Persist an experiment result dict to outdir/stem as .npz (arrays) --
    or replace with your original writer if it differed."""
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / f"{stem}.npz", **payload)


# ------------------------------------------------------------------ experiments
def backtest(nsims: int, seed: int = 0) -> dict:
    """Monte Carlo backtest: for EVERY model, run(rho) once to get a policy,
    then evaluate that FIXED policy (extras["windows"]) over `nsims` fresh
    horizon realizations. Returns model -> dict of arrays over sims."""
    rng = np.random.default_rng(seed)
    out: dict = {}
    for name in MODELS:
        sol = get(name).run(rho=args_rho_default(name))
        windows = sol.extras.get("windows", [])
        profits, fails = [], []
        for _ in range(nsims):
            r = simulate_realization(windows, rng)
            profits.append(r["profit"])
            fails.append(len(r["failures"]))
        out[name] = {
            "profit": np.array(profits),
            "n_failures": np.array(fails),
            "windows": np.array(windows),
        }
    return out


def args_rho_default(name: str) -> float:
    """Default rho per model, mirroring each module's own run() default:
    dddro 0.05, others 0.0. TODO(confirm): if your original main.py used a
    single --rho for all models instead, delete this and pass args.rho."""
    return 0.05 if name == "dddro" else 0.0


def endogeneity(nsims: int, mispec: float | None, seed: int = 0) -> dict:
    """Plan-under-wrong-beliefs experiment: the model optimizes against a
    MIS-SPECIFIED hazard (data.K scaled by `mispec`, e.g. 0.5 = believes the
    equipment ages half as fast), while the SIMULATOR keeps the TRUE hazard
    restored from article.data at evaluation time. This works ONLY because
    models read LAM0/K dynamically (the documented data-seam invariant).
    Order matters: scale K -> run model -> restore K -> simulate."""
    k_true = data.K
    results = {}
    try:
        if mispec is not None:
            data.K = k_true * mispec  # ty: ignore[invalid-assignment]
        for name in MODELS:
            sol = get(name).run(args_rho_default(name))
            windows = sol.extras.get("windows", [])
            # restore TRUE hazard before evaluating the policy
            data.K = k_true
            rng = np.random.default_rng(seed)
            profits = [
                simulate_realization(windows, rng)["profit"] for _ in range(nsims)
            ]
            results[name] = {"profit": np.array(profits), "windows": np.array(windows)}
    finally:
        data.K = k_true  # never leak the mis-specification
    return results


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[1] or "Article models & experiments"
    )
    p.add_argument(
        "--model",
        choices=list(MODELS),
        default="linear",
        help="which formulation to run (single-model mode)",
    )
    p.add_argument(
        "--rho",
        type=float,
        default=None,
        help="KL radius; per-model meaning -- see module docstring",
    )
    p.add_argument(
        "--backtest",
        action="store_true",
        help="evaluate every model's policy on fresh realizations",
    )
    p.add_argument(
        "--endogeneity",
        action="store_true",
        help="plan under a mis-specified hazard belief",
    )
    p.add_argument(
        "--mispec",
        type=float,
        default=None,
        help="scale on data.K used by the PLANNER (truth restored for simulation)",
    )
    p.add_argument("--nsim", type=int, default=1000)
    p.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="directory for persisted experiment results",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args(argv)

    if a.backtest:
        res = backtest(a.nsim, a.seed)
        if a.outdir:
            _report(res, a.outdir, f"backtest_n{a.nsim}")
        return

    if a.endogeneity:
        res = endogeneity(a.nsim, a.mispec, a.seed)
        if a.outdir:
            _report(res, a.outdir, f"endogeneity_n{a.nsim}")
        return

    # single-model mode
    mod = get(a.model)
    rho = a.rho if a.rho is not None else args_rho_default(a.model)
    sol = mod.run(rho)
    print(_describe(sol))
    if not a.no_plot:
        plot_solution(sol)


if __name__ == "__main__":
    main()
