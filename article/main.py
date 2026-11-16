"""article/main.py

Unified entry point for the article's models and experiments.

Usage:
    # single-model inspection (plots the chosen schedule + failure draw)
    python -m article.main                          # linear (week 0 only)
    python -m article.main --model dddro --rho 0.1  # single-week DD-DRO
    python -m article.main --model multistage       # 4-week MILP / rolling DRO

    # experiments (persist results with --outdir results)
    python -m article.main --backtest --nsim 1000 --outdir results
    python -m article.main --endogeneity --nsim 1000 --outdir results
    python -m article.main --endogeneity --mispec 0.1 0.25 0.5 2.0 4.0

    # diagnostics
    python -m article.main --check        # dddro(rho=0) must reproduce linear
"""

from __future__ import annotations

import argparse

from article.data import WINDOW
from article.models import get
from article.visualization import plot_solution


def _describe(sol) -> str:
    windows = sol.extras.get("windows", [])
    if not windows:
        return "skip maintenance"
    spans = ", ".join(f"{s}-{s + WINDOW - 1}" for s in windows)
    return f"maintenance window(s) at hours {spans}"


def _report(sol) -> None:
    print(f"model    : {sol.extras.get('model')}")
    print(f"decision : {_describe(sol)}")
    print(f"objective: {sol.objective:,.0f} EUR (expected LOSS, minimize)")
    for key, value in sol.extras.items():
        if key != "model":
            print(f"  {key:>26}: {value}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--model", default="linear",
                        choices=("linear", "dddro", "multistage"),
                        help="model to solve (default: linear)")
    parser.add_argument("--rho", type=float, default=0.05,
                        help="KL ambiguity radius in nats (dddro / multistage)")
    parser.add_argument("--nsim", type=int, default=1000,
                        help="simulation count for the experiments")
    parser.add_argument("--outdir", type=str, default=None,
                        help="directory for experiment CSV outputs")
    parser.add_argument("--mispec", type=float, nargs="*",
                        default=(0.1, 0.5, 2.0, 4.0),
                        help="K mis-specification factors for --endogeneity")
    parser.add_argument("--check", action="store_true",
                        help="verify that dddro at rho = 0 reproduces linear")
    parser.add_argument("--backtest", action="store_true",
                        help="run the policy-ladder backtest")
    parser.add_argument("--endogeneity", action="store_true",
                        help="run the mis-specified-hazard experiment")
    parser.add_argument("--no-show", action="store_true",
                        help="suppress figures (write CSVs only)")
    args = parser.parse_args(argv)

    show = not args.no_show

    if args.check:
        lin = get("linear").run()
        dd = get("dddro").run(rho=0.0)
        verdict = "match" if (lin.action == dd.action
                              and abs(lin.objective - dd.objective) < 1e-6) \
            else "MISMATCH"
        print(f"cross-check: linear -> action {lin.action}, obj {lin.objective:,.2f} | "
              f"dddro(rho=0) -> action {dd.action}, obj {dd.objective:,.2f}  "
              f"[{verdict}]\n")

    if args.backtest:
        from article.backtest import run as run_backtest
        run_backtest(rho=args.rho, nsim=args.nsim, show=show, outdir=args.outdir)
        return

    if args.endogeneity:
        from article.endogeneity import run as run_endog
        run_endog(rho=args.rho, nsim=args.nsim, mispec=tuple(args.mispec),
                  show=show, outdir=args.outdir)
        return

    mod = get(args.model)
    sol = mod.run(rho=args.rho)
    _report(sol)
    plot_solution(sol, show=show)


if __name__ == "__main__":
    main()
