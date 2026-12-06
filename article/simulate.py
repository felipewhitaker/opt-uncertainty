"""article/simulate.py

Monte Carlo simulation of one horizon realization under a fixed maintenance
policy. MODEL-INDEPENDENT: a policy here is just a list of absolute
window-start hours -- any model's `Solution.extras["windows"]` plugs straight
in. Used by main.py's backtest and by the visualization's failure panel.

Failure model in the simulator (kept consistent with the models' nominal
"at most one failure per week" scenario space): in each week,

    P(any failure)  = min(sum_t lambda_t, 1),
    failure hour ~ lambda_t / sum_t lambda_t   (categorical within the week),

with lambda read DYNAMICALLY from article.data.hazard over the full-horizon
age profile of the GIVEN windows. Equipment keeps aging on the calendar
during outages and windows (simplistic view, as agreed); a failure can
overlap a window (its revenue is zero anyway).

INVARIANT a caller may rely on: `profit` is in EUR, `revenue` in EUR/h over
the full T_TOT horizon with windows AND outages zeroed.
A caller may NOT assume: independence across weeks of the failure draws
(the hazard depends on the cumulative windows -- that is the interlock),
or that the (g, p) path equals any module scenario (fresh draw each call).
"""

from __future__ import annotations

import numpy as np

from article.data import (
    OUTAGE,
    WEEKS,
    WINDOW,
    T,
    age_profile_multi,
    crew_cost,
    hazard,
    synthetic_paths,
)


def simulate_failures(windows: list[int], rng: np.random.Generator) -> list[int]:
    """One realization of the failure process under policy `windows`
    (absolute start hours). Returns SORTED absolute failure-start hours,
    at most one per week. Draws (deterministically ordered by week) consume
    exactly two rng calls per week with positive hazard: one Bernoulli, one
    categorical -- seeded-rng sequences are therefore reproducible."""
    lam = hazard(age_profile_multi(windows))
    failures: list[int] = []
    for w in range(WEEKS):
        sl = lam[w * T : (w + 1) * T]
        tot = float(sl.sum())
        if tot > 0.0 and rng.random() < min(tot, 1.0):
            failures.append(w * T + int(rng.choice(T, p=sl / tot)))
    return failures


def simulate_realization(windows, rng, noise_scale: float = 1.0) -> dict:
    """One full-horizon realization under policy `windows`:
    fresh (g, p) path (synthetic_paths), then failures (simulate_failures),
    both driven by the SAME rng in that order.

    Returns a dict with:
        'revenue'  : (T_TOT,) EUR/h, windows AND forced outages zeroed
        'failures' : list of absolute failure-start hours
        'crew'     : total crew cost of the windows (EUR)
        'profit'   : revenue.sum() - crew (EUR)
        'g', 'p'   : the drawn path (MW, EUR/MWh)
    """
    g_path, p_path = synthetic_paths(rng, noise_scale=noise_scale)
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
