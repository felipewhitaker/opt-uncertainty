"""article/main.py

Unified entry point (v4, narrowed to the three-policy comparison).

Usage:
    python -m article.main                          # nominal MILP + figure
    python -m article.main --rho 0.05               # robust planner + figure
    python -m article.main --check                  # rolling(0) == MILP objective
    python -m article.main --nsim 1000 --outdir results   # THE comparison

    # optional: real 2025 ONS generation + CCEE PLD before solving
    python -m article.main --hydrate --data-dir data --usina "FURNAS" \
        --tipo UHE --subm SE --rho 0.05
"""

import argparse
from datetime import datetime

from article.data import WINDOW
from article.models import multistage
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
    print(f"objective: {sol.objective:,.0f} (expected LOSS, minimize)")
    for key, value in sol.extras.items():
        if key != "model":
            print(f"  {key:>26}: {value}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--rho", type=float, default=0.05, help="KL ambiguity radius (robust planner)"
    )
    parser.add_argument(
        "--nsim", type=int, default=1000, help="simulation count for the comparison"
    )
    parser.add_argument(
        "--outdir", type=str, default=None, help="directory for experiment CSV outputs"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify joint scoring at rho=0 reproduces the MILP objective",
    )
    parser.add_argument("--no-show", action="store_true", help="suppress figures")
    # --------------------------- optional hydration ---------------------------
    parser.add_argument(
        "--hydrate",
        action="store_true",
        help="locate/download 2025 ONS generation + CCEE "
        "hourly PLD before solving (opt-in; without "
        "this flag nothing external is touched)",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--usina", nargs="*", default=None)
    parser.add_argument("--tipo", nargs="*", default=None)
    parser.add_argument("--subm", default="SE")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--ons-months", type=int, nargs="*", default=(1,))
    parser.add_argument("--start", type=str, default=None)
    args = parser.parse_args(argv)

    show = not args.no_show

    if args.check:
        ok, milp_obj, joint_obj = multistage.check_objective()
        verdict = "match" if ok else "MISMATCH"
        print(
            f"cross-check: MILP objective {milp_obj:,.2f} vs "
            f"joint-scoring(0) {joint_obj:,.2f}  [{verdict}]"
        )

    if args.hydrate:
        from article import data
        from article.data.hydrate import HydrationError

        try:
            data.hydrate(
                data_dir=args.data_dir,
                usina=args.usina,
                tipo=args.tipo,
                subm=args.subm,
                year=args.year,
                months=[(args.year, m) for m in args.ons_months],
                start=datetime.fromisoformat(args.start) if args.start else None,
            )
        except HydrationError as exc:
            raise SystemExit(f"HYDRATION FAILED:{exc}") from exc

    if args.check and not (args.rho and not args.check):
        return  # --check-only run

    if args.outdir is not None or args.nsim != 1000:
        from article.backtest import run as run_backtest

        run_backtest(rho=args.rho, nsim=args.nsim, show=show, outdir=args.outdir)
        return

    sol = multistage.run(rho=args.rho)
    _report(sol)
    plot_solution(sol, show=show)


if __name__ == "__main__":
    main()
