"""article/simulate.py

Monte Carlo realization under a fixed maintenance policy (v4):

  * Age is a deterministic function of the window list: window STARTS
    reset it to 0; it increments every hour otherwise. Failures do NOT
    reset it (a corrective repair restores function, not the preventive
    maintenance schedule) — hence the hazard vector is precomputable per
    policy and memoized. The simulated world is therefore EXACTLY the
    nominal planner's model.
  * Every hour t draws an independent Bernoulli(lambda_t); a hit starts an
    OUTAGE-hour forced outage during which no new failure can start.
    Multiple failures per week (and horizon) are possible, seed-dependent.
    Draws continue during maintenance windows (the unit is offline; its
    revenue there is zero anyway).
  * CRN discipline: exactly ONE uniform per hour under EVERY policy, so
    common-random-number streams stay aligned across policies and the
    paired deltas of the backtest keep their minimal variance.

The planners' sum_t lambda_t * Lbar_t is the linearized expectation of
this process: exact when outages don't overlap, mild over-count otherwise
(documented; harmless for the RELATIVE three-policy comparison).
"""

from functools import cache

import numpy as np

from article.data import OUTAGE
from article.data import T_TOT
from article.data import WINDOW
from article.data import age_profile_multi
from article.data import crew_cost
from article.data import hazard
from article.data import synthetic_paths


@cache
def _hazard_cached(windows: tuple[int, ...]) -> np.ndarray:
    """Full-horizon hazard under a canonicalized (sorted) window tuple.

    Cache key omits LAM0/K intentionally: simulation must always run under
    article.data's TRUE constants. (v4 note: with endogeneity.py removed,
    nothing patches them anymore, but the guard costs nothing and keeps
    the invariant explicit.)"""
    return hazard(age_profile_multi(list(windows)))


def simulate_failures(windows: list[int], rng: np.random.Generator) -> list[int]:
    """Absolute failure-start hours for one realization (multi-failure;
    exclusion zone of OUTAGE hours after each hit; one uniform per hour,
    always, for CRN alignment across policies)."""
    lam = _hazard_cached(tuple(sorted(windows)))
    failures: list[int] = []
    busy_until = -1
    for t in range(T_TOT):
        u = rng.random()  # consumed every hour, every policy
        if t > busy_until and u < lam[t]:
            failures.append(t)
            busy_until = t + OUTAGE - 1
    return failures


def simulate_realization(windows: list[int], rng: np.random.Generator) -> dict:
    """One full-horizon realization: fresh (g, p) path, failure draws,
    revenue. Returns dict with 'revenue' (windows AND outages zeroed),
    'failures', 'crew', 'profit'."""
    g_path, p_path = synthetic_paths(rng)
    revenue = g_path * p_path
    for s in windows:  # maintenance downtime
        revenue[s : s + WINDOW] = 0.0
    failures = simulate_failures(windows, rng)
    for f in failures:  # forced outages
        revenue[f : f + OUTAGE] = 0.0
    crew = sum(crew_cost(s) for s in windows)
    return {
        "g": g_path,
        "p": p_path,
        "revenue": revenue,
        "failures": failures,
        "crew": crew,
        "profit": float(revenue.sum() - crew),
    }
