"""article/main.py

Entry point: imports the selected model (default: linear), solves it, and
shows the solution through article.visualization. Also exposes the backtest.

Usage:
    python -m article.main                          # linear, week 1 of 4
    python -m article.main --model dddro            # single-week DD-DRO, rho = 0.05
    python -m article.main --model dddro --rho 0.2
    python -m article.main --model multistage       # 4-week here-and-now MILP (rho = 0)
    python -m article.main --model multistage --rho 0.1   # rolling DD-DRO policy
    python -m article.main --check                  # consistency checks
    python -m article.main --backtest               # Monte Carlo policy evaluation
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
    print(f"objective: {sol.objective:,.0f} EUR")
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
    parser.add_argument("--nsim", type=int, default=500,
                        help="simulation count for --backtest")
    parser.add_argument("--check", action="store_true",
                        help="verify that dddro at rho = 0 reproduces linear")
    parser.add_argument("--backtest", action="store_true",
                        help="run the Monte Carlo policy backtest instead of "
                             "solving/plottting a single model")
    args = parser.parse_args(argv)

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
        run_backtest(rho=args.rho, nsim=args.nsim)
        return

    mod = get(args.model)
    sol = mod.run(rho=args.rho)
    _report(sol)
    plot_solution(sol)


if __name__ == "__main__":
    main()
