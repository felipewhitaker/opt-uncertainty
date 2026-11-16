"""article/simulate.py

Monte Carlo simulation of one horizon realization under a fixed maintenance
policy (list of window start hours). Used by the backtest and by the
visualization's failure panel.

Failure model in the simulator (kept consistent with the models' nominal
"at most one failure per week" scenario space): in each week,
    P(any failure)  = min(sum_t lambda_t, 1),
    failure hour ~ lambda_t / sum_t lambda_t   (categorical within the week).
Equipment keeps aging on the calendar during outages and windows (simplistic
view, as agreed); a failure can overlap a window (its revenue is zero anyway).
"""

from __future__ import annotations

import numpy as np

from article.data import (OUTAGE, T, WEEKS, WINDOW, age_profile_multi, crew_cost,
                          hazard, synthetic_paths)


def simulate_failures(windows: list[int], rng: np.random.Generator) -> list[int]:
    """Sorted absolute failure-start hours for one realization."""
    lam = hazard(age_profile_multi(windows))
    failures: list[int] = []
    for w in range(WEEKS):
        sl = lam[w * T:(w + 1) * T]
        tot = float(sl.sum())
        if tot > 0.0 and rng.random() < min(tot, 1.0):
            failures.append(w * T + int(rng.choice(T, p=sl / tot)))
    return failures


def simulate_realization(windows: list[int], rng: np.random.Generator) -> dict:
    """One full-horizon realization: fresh (g, p) path, failure draw, revenue.

    Returns dict with 'revenue' (hourly, windows AND outages zeroed),
    'failures' (start hours), 'crew' (crew cost, EUR), 'profit' (EUR).
    """
    g_path, p_path = synthetic_paths(rng)
    revenue = g_path * p_path
    for s in windows:                          # maintenance downtime
        revenue[s:s + WINDOW] = 0.0
    failures = simulate_failures(windows, rng)
    for f in failures:                         # forced outages
        revenue[f:f + OUTAGE] = 0.0
    crew = sum(crew_cost(s) for s in windows)
    return {
        "g": g_path, "p": p_path, "revenue": revenue,
        "failures": failures, "crew": crew,
        "profit": float(revenue.sum() - crew),
    }
