"""article/models/dddro.py

Decision-dependent DRO over the linear model's structure.

    min_a  downtime(a) + sup_{q in P(a)} E_q[loss],
    P(a) = { q : KL(q || p_hat(a)) <= rho }

p_hat(a) is the decision-conditioned nominal hazard distribution
(lambda_t(a) = LAM0 + K * age_t(a)), so the ambiguity ball MOVES WITH the
decision. The inner max has the exact exponential-tilt solution
(Donsker-Varadhan): q_b ~ p_hat * exp(b * loss), bisect b so KL = rho;
if rho reaches the costliest point mass, the sup is max loss. The outer
min is exact enumeration over ACTIONS (a single 1-in-168 choice).

Interface (identical to article.models.linear, only the internals differ):
    build() / solve() / solution() / run()
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from article.data import (ACTIONS, LOSSES, Solution, age_end, age_profile,
                          downtime, hazard)

NAME = "dddro"


# ------------------------------------------------- decision-conditioned nominal
def nominal_probs(action) -> np.ndarray:
    """Nominal scenario distribution p_hat(a): the ball's center moves with a."""
    lam = hazard(age_profile(action))
    return np.append(lam, max(1.0 - lam.sum(), 0.0))


# ------------------------------------------------- inner max over the KL ball
def kl_ball_worst_case(probs: np.ndarray, losses: np.ndarray, rho: float,
                       ) -> tuple[float, np.ndarray]:
    """sup_{q: KL(q||p) <= rho} E_q[losses]; returns (value, worst-case q)."""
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


# ------------------------------------------------- "model" object, MILP-style lifecycle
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
        downtime(a) + kl_ball_worst_case(nominal_probs(a), LOSSES, model.rho)[0]
        for a in ACTIONS
    ])
    model.best_action = ACTIONS[int(model.costs.argmin())]
    return model


def solution(model: RobustProgram) -> Solution:
    a = model.best_action
    wc_loss = float(model.costs.min() - downtime(a))
    return Solution(
        action=a,
        objective=float(model.costs.min()),
        extras={
            "model": NAME,
            "rho": model.rho,
            "age_end": age_end(a),
            "downtime": downtime(a),
            "worst_case_failure_loss": wc_loss,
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
