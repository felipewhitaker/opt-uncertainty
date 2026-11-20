"""article/models/robust.py

The robustness machinery: worst case over a KL ambiguity ball.

    sup_{q : KL(q || p) <= rho} E_q[losses]

attained by the exponential tilt q_b ∝ p * exp(b * losses) with
KL(q_b || p) = rho (bisection; KL increasing in b — Donsker-Varadhan), or
the costliest corner point mass when the ball swallows it. The robust
planner passes a JOINT nominal distribution: the product of scenario
probabilities π and the plan-conditioned failure distribution, with joint
losses (scenario downtime + scenario outage loss) — one call covers
exogenous AND endogenous ambiguity.
"""

import numpy as np

TOL = 1e-12


def kl_ball_worst_case(
    probs: np.ndarray,
    losses: np.ndarray,
    rho: float,
) -> tuple[float, np.ndarray]:
    """sup_{q: KL(q||p) <= rho} E_q[losses]; returns (value, worst-case q).

    Worst case = exponential tilt q_b ~ p * exp(b*loss) with KL(q_b||p)=rho
    (bisection; KL increasing in b); if rho swallows the costliest point
    mass, the sup is max(loss) at that corner."""
    p = probs / probs.sum()
    if rho <= TOL:
        return float(p @ losses), p

    m = losses.max()

    def logZ(b):  # log E_p exp(b*loss)
        return b * m + np.log(np.sum(p * np.exp(b * (losses - m))))

    def val(b):  # E_{q_b}[loss]
        w = p * np.exp(b * (losses - m))
        w /= w.sum()
        return float(w @ losses)

    def kl(b):  # KL(q_b || p), increasing in b
        return b * val(b) - logZ(b)

    kmax = -np.log(p[losses.argmax()])  # KL of the corner point mass
    if rho >= kmax:  # ball swallows the corner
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
