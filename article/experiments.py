"""article/experiments.py

Generates every result artifact for the Results section: validation against
exhaustive enumeration, the single-week rho sweep, the hazard-misspecification
experiment, and the figures. Persists raw arrays (.npz), a summary (.json),
and LaTeX macros (macros.tex) so NO number in the paper is hand-typed.

Experiment design
-----------------
In-sample  : truth == belief (data.LAM0/K as shipped). rho > 0 pays a pure
             premium -> the "opportunity cost" story.
Out-of-sample: plan under the belief, evaluate under truth K* = m * K,
             m in {1, 1.5, 2, 3}. Policies are planned ONCE under the belief
             (models read the hazard dynamically at build/run time), then
             evaluated under each truth (the simulator reads the same seam).
Common random numbers: one fresh rng per (rho, truth) cell with a fixed seed
             derived from the base seed, so cross-rho comparisons at a fixed
             truth are paired.

Outputs (outdir/): validate.npz|json, sweep.npz|json, misspec.npz|json,
macros.tex, fig/*.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from article import data
from article.data import ACTIONS, nominal_cost
from article.models import get
from article.simulate import simulate_realization


# ----------------------------------------------------------------- helpers
def _slug_rho(rho: float) -> str:
    return f"r{round(rho * 1000):03d}"


def _slug_mult(m: float) -> str:
    return f"m{round(m * 10):02d}"


def _fmt(x: float) -> str:
    """EUR integer with thin-space thousands separators, LaTeX-safe."""
    return f"{x:,.0f}".replace(",", "\\,")


def plan(name: str, rho: float):
    """Plan under the CURRENT (belief) hazard; returns the Solution."""
    return get(name).run(rho)


def evaluate(
    windows: list[int],
    nsims: int,
    rng: np.random.Generator,
    truth: tuple[float, float] | None = None,
    noise_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Realized profits under a possibly misspecified truth hazard.

    Sets data.LAM0/K to `truth` for the duration (the dynamic seam), then
    restores the belief. The (g, p) path may be made more volatile via
    noise_scale (1.0 = shipped calibration). Callers wanting the BELIEF
    yardstick (nominal_cost) must call it BEFORE this flips the state.
    """
    backup = (data.LAM0, data.K)
    if truth is not None:
        data.LAM0, data.K = truth  # ty: ignore[invalid-assignment]
    try:
        profits = np.empty(nsims)
        fails = np.empty(nsims, dtype=int)
        for i in range(nsims):
            r = simulate_realization(windows, rng, noise_scale=noise_scale)
            profits[i] = r["profit"]
            fails[i] = len(r["failures"])
    finally:
        data.LAM0, data.K = backup
    return profits, fails


def stats(profits: np.ndarray) -> dict:
    return {
        "mean": float(profits.mean()),
        "median": float(np.median(profits)),
        "std": float(profits.std(ddof=1)),
        "iqr": float(np.subtract(*np.percentile(profits, [75, 25]))),
        "p05": float(np.percentile(profits, 5)),
    }


def median_delta_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Percentile bootstrap CI for median(a) - median(b) (paired benefit of
    policy a over baseline b)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    deltas = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    return {
        "delta": float(np.median(a) - np.median(b)),
        "lo": float(np.percentile(deltas, 2.5)),
        "hi": float(np.percentile(deltas, 97.5)),
    }


# ----------------------------------------------------------------- experiments
def validate(outdir: Path) -> dict:
    """MILP/robust programs vs. exhaustive enumeration (single week) and the
    nominal_cost identity (multistage)."""
    lin = plan("linear", 0.0)
    dd0 = plan("dddro", 0.0)
    enum = {a: nominal_cost([] if a is None else [a], H=data.T) for a in ACTIONS}
    best_a = min(enum, key=enum.get)  # ty: ignore[no-matching-overload]
    ms = plan("multistage", 0.0)
    out = {
        "enum_best_action": best_a,
        "enum_best_cost": enum[best_a],
        "linear_action": lin.action,
        "linear_objective": lin.objective,
        "linear_enum_gap": abs(lin.objective - enum[lin.action]),
        "dddro_rho0_action": dd0.action,
        "dddro_rho0_objective": dd0.objective,
        "dddro_rho0_enum_gap": abs(dd0.objective - enum[dd0.action]),
        "multistage_windows": ms.extras["windows"],
        "multistage_objective": ms.objective,
        "multistage_identity_gap": abs(
            ms.objective - nominal_cost(ms.extras["windows"])
        ),
    }
    np.savez(outdir / "validate.npz", **out)  # ty: ignore[invalid-argument-type]
    return out


def sweep_single(outdir: Path, rhos: tuple[float, ...], nsims: int, seed: int) -> dict:
    """Single-week rho sweep, in-sample: policy planned per rho, evaluated on
    fresh full-horizon realizations under the nominal truth."""
    lin = plan("linear", 0.0)
    out: dict = {
        "linear": {
            "window": lin.action,
            "robust_value": lin.objective,
            "yardstick_full": nominal_cost(lin.extras["windows"]),
            **stats(
                evaluate(lin.extras["windows"], nsims, np.random.default_rng(seed))[0]
            ),
        }
    }
    for rho in rhos:
        sol = plan("dddro", rho)

        profits, fails = evaluate(
            sol.extras["windows"], nsims, np.random.default_rng(seed)
        )
        out[_slug_rho(rho)] = {
            "window": sol.action,
            "robust_value": sol.objective,
            "yardstick_full": nominal_cost(sol.extras["windows"]),
            "n_failures_mean": float(fails.mean()),
            **stats(profits),
        }
    np.savez(
        outdir / "sweep.npz",
        rhos=np.array(rhos),
        **{f"profit_{k}": v for k, v in out.items()},
    )
    return out


def misspec(
    outdir: Path,
    rhos_sw: tuple[float, ...],
    rhos_ms: tuple[float, ...],
    mults: tuple[float, ...],
    nsims: int,
    seed: int,
) -> dict:
    """Plan under the belief; evaluate under truth K* = m * K for each m.
    Families: 'sw' = dddro (week-0 planner), 'ms' = multistage
    (rho=0 MILP, rho>0 rolling). Baseline for deltas: smallest rho.

    Persists, additionally to the summary dict:
      outdir/misspec_full.npz  -- raw per-cell arrays for the figures:
        profit_<fam>_<rslug>_<mslug>   (float, EUR, shape (nsims,))
        fail_<fam>_<rslug>_<mslug>     (int,  count per sim)
      outdir/policies.json     -- windows of every planned policy
                                  (recorded under the BELIEF hazard).
    """
    out: dict = {}
    raw: dict[str, np.ndarray] = {}  # NEW: accumulate raw arrays
    policies_used: dict[str, list[int]] = {}  # NEW: record the policies
    for fam, rhos in (("sw", rhos_sw), ("ms", rhos_ms)):
        name = "dddro" if fam == "sw" else "multistage"
        policies = {r: plan(name, r) for r in rhos}  # planned under BELIEF
        base_rho = min(rhos)
        for rho in rhos:
            policies_used[f"{fam}_{_slug_rho(rho)}"] = list(
                policies[rho].extras["windows"]
            )
        for m in mults:
            for rho in rhos:
                profits, fails = evaluate(
                    policies[rho].extras["windows"],
                    nsims,
                    np.random.default_rng(seed),
                    truth=(data.LAM0, data.K * m),
                )
                # NEW: keep the raw arrays under the same slug scheme
                raw[f"profit_{fam}_{_slug_rho(rho)}_{_slug_mult(m)}"] = profits
                raw[f"fail_{fam}_{_slug_rho(rho)}_{_slug_mult(m)}"] = fails
                out[f"{fam}_{_slug_rho(rho)}_{_slug_mult(m)}"] = {
                    "truth_mult": m,
                    "rho": rho,
                    "n_failures_mean": float(fails.mean()),
                    **stats(profits),
                }
            base_key = f"{fam}_{_slug_rho(base_rho)}_{_slug_mult(m)}"
            for rho in rhos:
                if rho == base_rho:
                    continue
                key = f"{fam}_{_slug_rho(rho)}_{_slug_mult(m)}"
                out[key + "_vs_base"] = median_delta_ci(
                    raw[f"profit_{key}"], raw[f"profit_{base_key}"]
                )
                # Paired CI: re-run the two cells sharing one rng for exact
                # common random numbers within the bootstrap.
                rng = np.random.default_rng(seed)
                pa, _ = evaluate(
                    policies[rho].extras["windows"],
                    nsims,
                    rng,
                    truth=(data.LAM0, data.K * m),
                )
                pb, _ = evaluate(
                    policies[base_rho].extras["windows"],
                    nsims,
                    rng,
                    truth=(data.LAM0, data.K * m),
                )
                out[f"{fam}_{_slug_rho(rho)}_{_slug_mult(m)}_vs_base"] = (
                    median_delta_ci(pa, pb)
                )
    np.savez(
        outdir / "misspec.npz",
        mults=np.array(mults),
        rhos_sw=np.array(rhos_sw),
        rhos_ms=np.array(rhos_ms),
    )
    np.savez(outdir / "misspec_full.npz", **raw)  # ty: ignore[invalid-argument-type]
    (outdir / "policies.json").write_text(json.dumps(policies_used, indent=2))
    return out


def make_figures(
    outdir: Path, rhos_vis: tuple[float, ...] = (0.0, 0.05, 0.25)
) -> list[str]:
    """Save: window-placement figures per model/rho, the rho-tilt figure pair,
    and the misspec median/dispersion figure.

    The misspec panel (results/fig/misspec.pdf) is a 1x2 figure:
      left  -- single-week family ('sw'): median realized profit vs truth
               multiplier m, one curve per rho in rhos_vis (band = IQR);
      right -- multistage family ('ms'), same treatment with its own rhos.
    Reads raw arrays from misspec_full.npz (written by misspec()); rhos are
    taken from misspec.npz (the grid actually run), intersected with
    rhos_vis so a curve is only drawn for radii that exist in the data.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from article.visualization import (
        plot_rho_distributions,
        plot_rho_tilt,
        plot_solution,
    )

    figdir = outdir / "fig"
    figdir.mkdir(parents=True, exist_ok=True)
    saved = []

    # ---- window-placement + tilt figures (as before) --------------------
    for name, rho in (
        ("linear", 0.0),
        ("dddro", 0.05),
        ("multistage", 0.0),
        ("multistage", 0.05),
    ):
        fig = plot_solution(plan(name, rho), show=False)
        p = figdir / f"win_{name}_r{round(rho * 1000):03d}.pdf"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    for fn, stem in ((plot_rho_tilt, "rho_tilt"), (plot_rho_distributions, "rho_dist")):
        fig = fn(show=False)
        p = figdir / f"{stem}.pdf"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    # ---- misspec figure (NEW: wired to misspec_full.npz) ----------------
    spec_path = outdir / "misspec.npz"
    full_path = outdir / "misspec_full.npz"
    if not (spec_path.exists() and full_path.exists()):
        print(
            "[figs] misspec files not found -- skipping misspec.pdf "
            "(run --misspec first)"
        )
        return saved

    spec = np.load(spec_path)
    full = np.load(full_path)
    mults = [float(m) for m in spec["mults"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, fam, rhos_run in (
        (axes[0], "sw", [float(r) for r in spec["rhos_sw"]]),
        (axes[1], "ms", [float(r) for r in spec["rhos_ms"]]),
    ):
        for rho in [r for r in rhos_vis if r in rhos_run]:
            rslug = _slug_rho(rho)
            med, lo, hi = [], [], []
            for m in mults:
                mslug = _slug_mult(m)
                key = f"profit_{fam}_{rslug}_{mslug}"
                if key not in full:
                    med.append(np.nan)
                    lo.append(np.nan)
                    hi.append(np.nan)
                    continue
                p = full[key]
                q25, q50, q75 = np.percentile(p, [25, 50, 75])
                med.append(q50)
                lo.append(q25)
                hi.append(q75)
            med, lo, hi = (np.array(x) for x in (med, lo, hi))
            (line,) = ax.plot(
                mults, med, marker="o", ms=3, lw=1.2, label=rf"$\rho$={rho:g}"
            )
            ax.fill_between(mults, lo, hi, alpha=0.15, color=line.get_color())
        ax.set_xlabel(r"truth multiplier $m$ (hazard severity)")
        ax.set_ylabel("realized profit (EUR)")
        ax.set_title("week-0 planner" if fam == "sw" else "multistage")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Out-of-sample performance under hazard misspecification (median, band = IQR)",
        fontsize=11,
    )
    fig.tight_layout()
    p = figdir / "misspec.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))
    return saved


# ----------------------------------------------------------------- macros
def emit_macros(payloads: dict, path: Path) -> None:
    """Write \\newcommand macros for every number used in the Results LaTeX."""
    lines: list[str] = []

    def add(name: str, val) -> None:
        if isinstance(val, float):
            lines.append(f"\\newcommand{{\\{name}}}{{{_fmt(val)}}}")
        else:
            lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    from article.data import T_TOT

    add("Ttot", str(T_TOT))

    v = payloads.get("validate", {})
    add("valEnumBestAction", str(v.get("enum_best_action", "--")))
    add("valEnumBest", v.get("enum_best_cost", float("nan")))
    add("valLinearAction", str(v.get("linear_action", "--")))  # NEW
    add("valLinearObj", v.get("linear_objective", float("nan")))
    add("valLinearGap", v.get("linear_enum_gap", float("nan")))
    add("valDddroZeroAction", str(v.get("dddro_rho0_action", "--")))  # NEW
    add("valDddroZeroObj", v.get("dddro_rho0_objective", float("nan")))
    add("valDddroGap", v.get("dddro_rho0_enum_gap", float("nan")))
    add("valMsWindows", ", ".join(map(str, v.get("multistage_windows", []))))  # NEW
    add("valMsObj", v.get("multistage_objective", float("nan")))
    add("valMsGap", v.get("multistage_identity_gap", float("nan")))
    add("Nsims", str(payloads.get("nsim", 0)))  # FIX: was "nsim"

    for key, d in payloads.get("sweep", {}).items():
        tag = "Lin" if key == "linear" else key.capitalize()
        for suf, field in (
            ("Win", "window"),
            ("Rob", "robust_value"),
            ("Yard", "yardstick_full"),
            ("Med", "median"),
            ("Mean", "mean"),
            ("Std", "std"),
            ("Fail", "n_failures_mean"),
        ):
            add(f"sw{tag}{suf}", d.get(field, float("nan")))

    for key, d in payloads.get("misspec", {}).items():
        if key.endswith("_vs_base"):
            base_key = key[: -len("_vs_base")]
            fam, rslug, mslug = base_key.split("_")[:3]
            prefix = f"ms{fam.capitalize()}{rslug}{mslug.capitalize()}"  # FIX casing
            add(prefix + "Delta", d.get("delta", float("nan")))
            add(prefix + "Lo", d.get("lo", float("nan")))
            add(prefix + "Hi", d.get("hi", float("nan")))
        else:
            fam, rslug, mslug = key.split("_")[:3]
            prefix = f"ms{fam.capitalize()}{rslug}{mslug.capitalize()}"  # FIX casing
            add(prefix + "Med", d.get("median", float("nan")))
            add(prefix + "Std", d.get("std", float("nan")))

    path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validate", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--misspec", action="store_true")
    p.add_argument("--figs", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--rhos", default="0,0.01,0.05,0.1,0.25,0.5")
    p.add_argument("--rhos-ms", default="0,0.05")
    p.add_argument(
        "--rhos-vis",
        default="0,0.05,0.25",
        help="rho values drawn as curves in the misspec figure",
    )
    p.add_argument("--mults", default="1,1.5,2,3")
    p.add_argument("--nsim", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=Path, default=Path("results"))
    a = p.parse_args(argv)

    outdir = a.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    rhos = tuple(float(x) for x in a.rhos.split(","))
    rhos_ms = tuple(float(x) for x in a.rhos_ms.split(","))
    mults = tuple(float(x) for x in a.mults.split(","))

    payloads: dict = {}
    if a.all or a.validate:
        payloads["validate"] = validate(outdir)
        print("[validate]", json.dumps(payloads["validate"], default=str))
    if a.all or a.sweep:
        payloads["sweep"] = sweep_single(outdir, rhos, a.nsim, a.seed)
    if a.all or a.misspec:
        payloads["misspec"] = misspec(outdir, rhos, rhos_ms, mults, a.nsim, a.seed)

    if payloads:  # fix: macros only rewritten if an
        payloads["nsim"] = a.nsim  # experiment actually ran this call
        emit_macros(payloads, outdir / "macros.tex")
        (outdir / "summary.json").write_text(
            json.dumps(payloads, indent=2, default=str)
        )
        print(f"[macros] -> {outdir / 'macros.tex'}")

    if a.all or a.figs:  # fix: the missing dispatch
        saved = make_figures(outdir, tuple(float(x) for x in a.rhos_vis.split(",")))
        print(f"[figs] {len(saved)} figures -> {outdir / 'fig'}")


if __name__ == "__main__":
    main()
