"""article/main.py

Entry point: imports the selected model (default: linear), solves it, and
shows the solution through article.visualization.

Usage:
    python -m article.main                     # linear (nominal MILP)
    python -m article.main --model dddro       # DD-DRO, rho = 0.05
    python -m article.main --model dddro --rho 0.2
    python -m article.main --check             # rho=0 dddro must match linear
"""

from __future__ import annotations

import argparse

from article.data import WINDOW
from article.models import get
from article.visualization import plot_solution


def _describe(sol) -> str:
    if not sol.performed:
        return "skip maintenance this week"
    s = sol.action
    return f"maintenance window at hours {s}-{s + WINDOW - 1}"


def _report(sol) -> None:
    print(f"model    : {sol.extras.get('model')}")
    print(f"decision : {_describe(sol)}")
    print(f"objective: {sol.objective:,.0f} EUR")
    for key, value in sol.extras.items():
        if key != "model":
            print(f"  {key:>24}: {value}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--model", default="linear", choices=("linear", "dddro"),
                        help="model to solve (default: linear)")
    parser.add_argument("--rho", type=float, default=0.05,
                        help="KL ambiguity radius in nats (dddro only)")
    parser.add_argument("--check", action="store_true",
                        help="verify that dddro at rho=0 reproduces linear")
    args = parser.parse_args(argv)

    if args.check:
        lin = get("linear").run()
        dd = get("dddro").run(rho=0.0)
        verdict = "match" if lin.action == dd.action else "MISMATCH"
        print(f"cross-check at rho=0: linear -> {lin.action}, "
              f"dddro -> {dd.action}  [{verdict}]\n")

    mod = get(args.model)
    sol = mod.run(rho=args.rho)     # linear ignores rho (nominal model)
    _report(sol)
    plot_solution(sol)


if __name__ == "__main__":
    main()
