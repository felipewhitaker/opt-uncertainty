"""article/models/dddro.py

Single-week decision-dependent DRO. The ambiguity ball sits ONLY on the
failure distribution (exogenous g/p scenarios enter via expectation, per the
independence assumption in article.data):

    min_a  E[downtime](a) + crew(a) + sup_{q in P(a)} E_q[loss],
    P(a) = { q : KL(q || p_hat(a)) <= rho },

with p_hat(a) the decision-conditioned nominal hazard distribution. The crew
premium (double off-hours) is deterministic and enters outside the ball.
Inner max: exact exponential tilt (Donsker-Varadhan) + bisection; outer min:
exact enumeration over ACTIONS.

Interface: build() / solve() / solution() / run()
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from article.data import (ACTIONS, LOSSES, T, Solution, age_end, age_profile,
                          crew_cost, downtime_e, hazard)

NAME = "dddro"


# ------------------------------------------------- decision-conditioned nominal
def nominal_probs(action) -> np.ndarray:
    """Nominal scenario distribution p_hat(a): the ball's center moves with a."""
    lam = hazard(age_profile(action, H=T))
    return np.append(lam, max(1.0 - lam.sum(), 0.0))


# ------------------------------------------------- inner max over the KL ball
def kl_ball_worst_case(probs: np.ndarray, losses: np.ndarray, rho: float,
                       ) -> tuple[float, np.ndarray]:
    """sup_{q: KL(q||p) <= rho} E_q[losses]; returns (value, worst-case q).

    Worst case = exponential tilt q_b ~ p * exp(b*loss) with KL(q_b||p) = rho
    (bisection; KL increasing in b); if rho swallows the costliest point mass,
    the sup is max(loss) at that corner.
    """
    p = probs / probs.sum()
    if rho <= 0.0:
        return float(p @ losses), p

    m = losses.max()

    def logZ(b):                                  # log E_p exp(b*loss)
        return b * m + np.log(np.sum(p * np.exp(b * (losses - m))))

    def val(b):                                   # E_{q_b}[loss]
        w = p * np.exp(b * (losses - m))
        w /= w.sum()
        return float(w @ losses)

    def kl(b):                                    # KL(q_b || p), increasing in b
        return b * val(b) - logZ(b)

    kmax = -np.log(p[losses.argmax()])            # KL of the corner point mass
    if rho >= kmax:                               # ball swallows the corner
        q = np.zeros_like(p)
        q[losses.argmax()] = 1.0
        return m, q

    lo, hi = 0.0, 1.0
    while kl(hi) < rho and hi < 1e8:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if kl(mid) < rho else (lo, mid)
    b = 0.5 * (lo + hi)

    w = p * np.exp(b * (losses - m))
    q = w / w.sum()
    return float(q @ losses), q


# ------------------------------------------------- MILP-style lifecycle
@dataclass
class RobustProgram:
    """Stand-in for the Pyomo model, exposed through the same lifecycle:
    build() creates it, solve() populates it, solution() extracts a Solution."""
    rho: float
    costs: np.ndarray = field(init=False, default=None)
    best_action: int | None = field(init=False, default=None)


def build(rho: float = 0.05) -> RobustProgram:
    return RobustProgram(rho=rho)


def solve(model: RobustProgram) -> RobustProgram:
    model.costs = np.array([
        downtime_e(a) + crew_cost(a)
        + kl_ball_worst_case(nominal_probs(a), LOSSES, model.rho)[0]
        for a in ACTIONS
    ])
    model.best_action = ACTIONS[int(model.costs.argmin())]
    return model


def solution(model: RobustProgram) -> Solution:
    a = model.best_action
    wc_loss = float(model.costs.min() - downtime_e(a) - crew_cost(a))
    return Solution(
        action=a,
        objective=float(model.costs.min()),
        extras={
            "model": NAME,
            "windows": [a] if a is not None else [],
            "rho": model.rho,
            "age_end": age_end(a, H=T),
            "downtime": downtime_e(a),
            "crew": crew_cost(a),
            "failure_loss": wc_loss,
        },
    )


def run(rho: float = 0.05) -> Solution:
    prog = build(rho)
    solve(prog)
    return solution(prog)


if __name__ == "__main__":
    sol = run()
    print(f"[{NAME}] action: {sol.action}  objective: {sol.objective:,.0f} EUR  "
          f"(rho={sol.extras['rho']})")
