"""article/models/multistage.py

The single planner module: one optimization problem, two regimes. At most
ONE maintenance window per week over the WEEKS-week horizon; equipment age
carries across weeks — window STARTS reset it, failures do NOT (a corrective
repair restores function, not the preventive schedule) — so early
maintenance lowers the hazard later: the interlock spans stages.

AGE CONVENTION (aligned package-wide): a reset applies AT the window start
hour; age then increments every hour, through the window too. MILP and
rolling scoring share this convention exactly (matches age_profile_multi
and the simulator).

rho = 0   -> NOMINAL (here-and-now) MILP. Scenarios enter via their mean,
             failures via the linear hazard: the model the simulated world
             implements, hence the risk-neutral benchmark. Exact big-M
             incremental age recursion (BIG_M > max reachable age).
rho > 0   -> ROBUST planner: coordinate refinement over plans. Sweep the
             weeks; per week try every start slot and skip holding the
             others fixed; score the COMPLETE plan with the JOINT DD-DRO
             objective (one KL ball over scenarios x failures, see
             _joint_ball); accept strict improvements only -> monotone
             descent, guaranteed termination (max_sweeps guard). Starts
             from the EMPTY plan (no warm start needed). At rho = 0 the
             joint objective reduces EXACTLY to the MILP objective -- the
             --check regression exploits this at the MILP's own solution
             (coordinate descent may legitimately stop at a local optimum,
             so the check compares OBJECTIVES at the MILP plan, not plans).

Interface: build() / solve() / solution() / run(rho) / check_objective()
"""

import numpy as np
import pyomo.environ as pyo

from article import data
from article.data import A0
from article.data import CREW_COST
from article.data import CREW_MULT
from article.data import PI
from article.data import T_TOT
from article.data import WEEKS
from article.data import WINDOW
from article.data import Solution
from article.data import T
from article.data import age_profile_multi
from article.data import crew_cost
from article.data import downtime_e
from article.data import v
from article.models.robust import kl_ball_worst_case

NAME = "multistage"
BIG_M = A0 + T_TOT + 1.0  # must exceed the maximum reachable age
_EPS = 1e-9


# =================================================================== joint ball
def _joint_ball(windows: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Nominal distribution and losses on the JOINT point set.

    Points: (scenario i, failure at hour t) with prob pi_i * lambda_t and
    loss downtime_i + L_sc[i, t]; plus ONE no-failure point PER SCENARIO
    with prob pi_i * (1 - sum_t lambda_t) and loss downtime_i (the window
    is paid whether or not a failure occurs).

    The vector sums to 1 EXACTLY whenever sum_t lambda_t <= 1, and its
    expectation is E_sc[downtime] + sum_t lambda_t * Lbar_t — exactly the
    MILP objective minus crew, so the rho=0 reduction is exact. When a
    plan's total hazard exceeds 1 (possible only for heavily degraded,
    unmaintained equipment), the no-failure mass is clipped at 0 and the
    vector is renormalized (documented approximation, same convention as
    the earlier single-week DRO)."""
    lam = data.hazard(age_profile_multi(windows))
    dt = np.zeros(data.N_SCEN)  # per-scenario downtime
    for s in windows:
        dt += data.V[:, s : s + WINDOW].sum(axis=1)
    resid = max(1.0 - float(lam.sum()), 0.0)
    probs = np.concatenate([(np.outer(PI, lam)).ravel(), PI * resid])
    losses = np.concatenate([(dt[:, None] + data.L_sc).ravel(), dt])
    if resid == 0.0 and lam.sum() > 1.0:
        probs = probs / probs.sum()  # documented approximation
    return probs, losses


def robust_plan_cost(windows: list[int], rho: float) -> float:
    """JOINT DD-DRO plan objective: crew + worst case over the KL(rho) ball
    around the joint scenario x failure distribution. At rho = 0 this
    equals crew + E_sc[downtime] + sum_t lambda_t * Lbar_t = the MILP
    objective exactly."""
    cw = sum(crew_cost(s) for s in windows)
    probs, losses = _joint_ball(windows)
    wc, _ = kl_ball_worst_case(probs, losses, rho)
    return cw + wc


def check_objective() -> tuple[bool, float, float]:
    """Regression: the joint scoring function at rho = 0 must reproduce the
    MILP objective AT THE MILP'S OWN SOLUTION (exact reduction test)."""
    mdl = build()
    solve(mdl)
    milp_obj = float(pyo.value(mdl.loss))
    windows = sorted(w * T + s for w in mdl.Wk for s in mdl.Sw if pyo.value(mdl.z[w, s]) > 0.5)  # ty: ignore[not-iterable, not-subscriptable]
    joint_obj = robust_plan_cost(windows, 0.0)
    return abs(joint_obj - milp_obj) < 1e-6, milp_obj, joint_obj


# =================================================================== rho = 0: MILP
def build() -> pyo.ConcreteModel:
    mdl = pyo.ConcreteModel()
    mdl.Th = pyo.RangeSet(0, T_TOT - 1)
    mdl.Wk = pyo.RangeSet(0, WEEKS - 1)
    mdl.Sw = pyo.RangeSet(0, T - WINDOW)

    mdl.do_maint = pyo.Var(mdl.Wk, domain=pyo.Binary)
    mdl.z = pyo.Var(mdl.Wk, mdl.Sw, domain=pyo.Binary)
    mdl.y = pyo.Var(mdl.Th, bounds=(0, 1))
    mdl.age = pyo.Var(mdl.Th, domain=pyo.NonNegativeReals)

    def _one_per_week(mm, w):
        return sum(mm.z[w, s] for s in mm.Sw) == mm.do_maint[w]

    mdl.one_per_week = pyo.Constraint(mdl.Wk, rule=_one_per_week)

    # Occupancy (downtime cost only; age resets key on STARTS below)
    def _occupied(mm, t):
        w, loc = t // T, t % T
        return mm.y[t] == sum(mm.z[w, s] for s in mm.Sw if loc - WINDOW + 1 <= s <= loc)

    mdl.occupied = pyo.Constraint(mdl.Th, rule=_occupied)

    def _start(mm, t):
        w, loc = divmod(t, T)
        return mm.z[w, loc] if loc <= T - WINDOW else 0.0

    # Exact incremental age recursion, reset AT the window-start hour:
    #   age[t] = 0 at a start; else age[t] = age[t-1] + 1 (through windows)
    mdl.age0 = pyo.Constraint(expr=mdl.age[0] == A0 * (1 - _start(mdl, 0)))  # ty: ignore[not-subscriptable]

    def _age_up(mm, t):
        return mm.age[t] <= mm.age[t - 1] + 1

    mdl.age_up = pyo.Constraint(pyo.RangeSet(1, T_TOT - 1), rule=_age_up)

    def _age_reset_lo(mm, t):
        return mm.age[t] >= mm.age[t - 1] + 1 - BIG_M * _start(mm, t)

    mdl.age_reset_lo = pyo.Constraint(pyo.RangeSet(1, T_TOT - 1), rule=_age_reset_lo)

    def _age_reset_hi(mm, t):
        return mm.age[t] <= BIG_M * (1 - _start(mm, t))

    mdl.age_reset_hi = pyo.Constraint(pyo.RangeSet(1, T_TOT - 1), rule=_age_reset_hi)

    def _loss(mm):
        downtime_cost = sum(v[t] * mm.y[t] for t in mm.Th)
        crew = sum(
            CREW_COST * float(CREW_MULT[w * T + s]) * mm.z[w, s] for w in mm.Wk for s in mm.Sw
        )
        fail_risk = sum((data.LAM0 + data.K * mm.age[t]) * data.Lbar[t] for t in mm.Th)
        return downtime_cost + crew + fail_risk

    mdl.loss = pyo.Objective(rule=_loss, sense=pyo.minimize)
    return mdl


def solution(model: pyo.ConcreteModel) -> Solution:
    windows = sorted(
        w * T + s
        for w in model.Wk  # ty: ignore[not-iterable]
        for s in model.Sw  # ty: ignore[not-iterable]
        if pyo.value(model.z[w, s]) > 0.5  # ty: ignore[not-subscriptable]
    )
    dt = sum(downtime_e(s) for s in windows)
    cw = sum(crew_cost(s) for s in windows)
    return Solution(
        action=windows[0] if windows else None,
        objective=pyo.value(model.loss),
        extras={
            "model": NAME,
            "windows": windows,
            "rho": 0.0,
            "age_end": float(pyo.value(model.age[T_TOT - 1])),  # ty: ignore[not-subscriptable]
            "downtime": dt,
            "crew": cw,
            "failure_loss": pyo.value(model.loss) - dt - cw,
        },
    )


def solve(model: pyo.ConcreteModel):
    for name in ("appsi_highs", "highs", "cbc", "glpk"):
        opt = pyo.SolverFactory(name)
        if opt.available(exception_flag=False):
            return opt.solve(model)
    raise RuntimeError("No MILP solver found (easiest: pip install highspy)")


# =================================================================== rho > 0: robust planner
def _refine(windows: list[int], rho: float, max_sweeps: int = 3) -> tuple[list[int], float]:
    """Coordinate refinement to a plan fixed point: sweep the weeks; per
    week try every start slot and skip holding the others fixed; accept
    STRICT improvements only (> eps) -> monotone descent, guaranteed
    termination; max_sweeps guards near-ties."""
    windows = sorted(windows)
    cur = robust_plan_cost(windows, rho)
    for _ in range(max_sweeps):
        improved = False
        for w in range(WEEKS):
            others = [s for s in windows if s // T != w]
            best_slot, best_cost = None, robust_plan_cost(sorted(others), rho)
            for s_loc in range(T - WINDOW + 1):
                cand = sorted(others + [w * T + s_loc])
                cost = robust_plan_cost(cand, rho)
                if cost < best_cost - _EPS:
                    best_slot, best_cost = s_loc, cost
            if best_slot is not None:
                windows = sorted(others + [w * T + best_slot])
                cur = best_cost
                improved = True
        if not improved:
            break
    return windows, cur


def run(rho: float = 0.0) -> Solution:
    if rho <= _EPS:
        mdl = build()
        solve(mdl)
        return solution(mdl)
    windows, cost = _refine([], rho)
    age_arr = age_profile_multi(windows)
    dt = sum(downtime_e(s) for s in windows)
    cw = sum(crew_cost(s) for s in windows)
    return Solution(
        action=windows[0] if windows else None,
        objective=cost,
        extras={
            "model": NAME,
            "windows": windows,
            "rho": rho,
            "age_end": float(age_arr[-1]),
            "downtime": dt,
            "crew": cw,
            "failure_loss": cost - dt - cw,
        },
    )


if __name__ == "__main__":
    for rho in (0.0, 0.05):
        sol = run(rho)
        print(
            f"[{NAME}] rho={rho}: windows={sol.extras['windows']}  objective: {sol.objective:,.0f}"
        )
