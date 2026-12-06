"""article/main.py

Unified entry point for the article's models and experiments.

Usage:
    # single-model inspection (prints schedule + comparable cost, then plots)
    python -m article.main
    python -m article.main --model dddro
    python -m article.main --model multistage --rho 0.05

    # policy backtest: every model's policy on fresh horizon realizations
    python -m article.main --backtest --nsim 1000 --outdir results

OBJECTIVE COMPARABILITY (read before comparing numbers):
    Models' OWN objectives are NOT mutually comparable -- different horizons
    (week 0 vs 4 weeks) and different semantics (nominal optimum vs robust
    value vs summed per-stage robust costs). Every line main prints therefore
    reports BOTH:
      objective : the model's own optimum, semantics per its module docstring
      yardstick : data.nominal_cost(windows) -- the common nominal expected
                  cost of the CHOSEN policy over the full 4-week horizon
                  (EUR). THIS is the only number to compare across models.

    Per-model objective semantics:
      linear            week-0 nominal optimum
      dddro             week-0 robust value, KL radius rho (nats)
      multistage, rho=0 : 4-week nominal optimum
      multistage, rho>0 : SUM of per-stage robust costs (a policy cost, not
                           a single program's optimum)

Consumed contracts (see INTERFACES.md): models.get(name) -> module with
run(rho) -> Solution; Solution.extras["windows"]; simulate.simulate_
realization; data.nominal_cost; visualization.plot_solution.

rho semantics per model (dispatch is BY NAME): linear ignores rho; dddro
uses it as the KL radius; multistage SWITCHES ALGORITHM at rho > 0
(here-and-now MILP -> rolling DD-DRO) -- sweeping rho on multistage changes
the method, not just a parameter.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from article.data import nominal_cost
from article.models import MODELS, get
from article.simulate import simulate_realization
from article.visualization import plot_solution


def _default_rho(name: str) -> float:
    """Mirror each module's own run() default: dddro 0.05, others 0.0."""
    return 0.05 if name == "dddro" else 0.0


def _obj_semantics(model: str, rho: float | None) -> str:
    """One-line label of what `objective` means for this run."""
    if model == "linear":
        return "week-0 nominal optimum"
    if model == "dddro":
        return "week-0 robust value"
    return "4-week nominal optimum" if rho == 0.0 else \
        "sum of per-stage robust costs"


def _describe(sol) -> str:
    """One comparable line: model, policy, own objective (labeled), and the
    cross-model nominal yardstick for the chosen windows."""
    wins = sol.extras.get("windows", [])
    rho = sol.extras.get("rho")
    act = (f"{len(wins)} window(s) at hours {wins}" if wins
           else "skip maintenance")
    model = sol.extras.get("model", "model")
    yard = nominal_cost(wins)
    return (f"[{model}] {act} — objective {sol.objective:,.0f} EUR "
            f"({_obj_semantics(model, rho)})"
            f"{' (rho=%g)' % rho if rho is not None else ''} | "
            f"nominal 4-week policy cost {yard:,.0f} EUR")


def backtest(nsims: int, seed: int = 0) -> dict:
    """For every model: run(rho) once to obtain the policy, then evaluate that
    FIXED policy (extras['windows']) on `nsims` fresh realizations. Returns
    model -> {'profit' (EUR, per sim), 'n_failures', 'windows', 'yardstick'}
    (yardstick = data.nominal_cost, the comparable cost)."""
    rng = np.random.default_rng(seed)
    out: dict = {}
    for name in MODELS:
        sol = get(name).run(_default_rho(name))
        windows = sol.extras.get("windows", [])
        profits, fails = [], []
        for _ in range(nsims):
            r = simulate_realization(windows, rng)
            profits.append(r["profit"])
            fails.append(len(r["failures"]))
        out[name] = {"profit": np.array(profits),
                     "n_failures": np.array(fails),
                     "windows": np.array(windows),
                     "yardstick": nominal_cost(windows)}
    return out


def _report(payload: dict, outdir: Path, stem: str) -> None:
    """Persist an experiment result dict to outdir/stem.npz."""
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / f"{stem}.npz", **payload)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Article models & experiments (see module docstring "
                    "for objective comparability)")
    p.add_argument("--model", choices=list(MODELS), default="linear",
                   help="which formulation to run (single-model mode)")
    p.add_argument("--rho", type=float, default=None,
                   help="KL radius; linear ignores it, multistage switches "
                        "algorithm at rho > 0")
    p.add_argument("--backtest", action="store_true",
                   help="evaluate every model's policy on fresh realizations")
    p.add_argument("--nsim", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=Path, default=None,
                   help="directory for persisted experiment results")
    p.add_argument("--no-plot", action="store_true")

    p.add_argument("--figs", action="store_true")
    p.add_argument("--rhos-vis", default="0,0.05,0.25",
                   help="rho values to draw as curves in the misspec figure")

    a = p.parse_args(argv)

    if a.backtest:
        res = backtest(a.nsim, a.seed)
        for name, r in res.items():
            print(f"[{name}] windows={r['windows'].tolist()}  "
                  f"mean profit {r['profit'].mean():,.0f} EUR  "
                  f"mean failures {r['n_failures'].mean():.2f}  "
                  f"yardstick {r['yardstick']:,.0f} EUR")
        if a.outdir:
            _report(res, a.outdir, f"backtest_n{a.nsim}")
        if not a.no_plot:
            from article.visualization import plot_backtest
            plot_backtest(res)
        return

    if a.all or a.figs:
        from article.experiments import make_figures
        rhos_vis = tuple(float(x) for x in a.rhos_vis.split(","))
        saved = make_figures(a.outdir, rhos_vis)
        print(f"[figs] {len(saved)} figures -> {a.outdir / 'fig'}")

    rho = a.rho if a.rho is not None else _default_rho(a.model)
    sol = get(a.model).run(rho)
    print(_describe(sol))
    if not a.no_plot:
        plot_solution(sol)


if __name__ == "__main__":
    main()