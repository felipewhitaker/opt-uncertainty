"""article/data.py

Shared data layer for ALL models.

Exogenous uncertainty: N_SCEN iid scenarios of generation and price over the
full multi-week horizon (fixed RNG). These are INDEPENDENT of failures: the
failure process is estimated within the models from the endogenous hazard
(condition/age), so (g, p) scenarios and failure scenarios factorize --

    E[loss] = sum_t lambda_t(a) * E_sc[ L_sc[t] ],

and the here-and-now models can simply use the scenario-mean series, staying
linear. The DD-DRO ambiguity ball is placed ONLY on the failure distribution.

Maintenance crew cost: windows starting OUTSIDE weekday office hours
(09:00-18:00 Mon-Fri) cost DOUBLE the office-rate crew cost (night/weekend
labor premium). Hour 0 of the horizon = Monday 00:00 of week 0.

Exports
-------
constants : T, WEEKS, T_TOT, WINDOW, OUTAGE, A0, LAM0, K, N_SCEN, PI
crew      : CREW_COST, OFFICE, CREW_MULT (T_TOT vector), crew_cost()
scenarios : G, P (N_SCEN x T_TOT), V = G*P, L_sc (outage loss per scenario)
means     : g, p, v (= E[V]), v_w (week 0), Lbar (= E[L_sc]), Lbar_w (week 0)
derived   : ACTIONS, LOSSES, Action
helpers   : age_profile, age_profile_multi, hazard, downtime_e, age_end
container : Solution (uniform result type every model returns)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ------------------------------------------------------------------ parameters
T = 168          # one week in hours
WEEKS = 4        # stages of the multistage model
T_TOT = WEEKS * T
WINDOW = 4       # maintenance window length in hours
OUTAGE = 24      # forced outage length after a failure, in hours
A0 = 72          # hours since last maintenance at t = 0 (known initial state)
LAM0 = 5e-2      # baseline hourly failure probability right after maintenance
K = 2e-1         # hazard growth per hour of age: lambda_t = LAM0 + K * age_t

# ------------------------------------------------------------------ (g, p) scenarios
N_SCEN = 30
_rng = np.random.default_rng(0)
_h = np.arange(T_TOT)

G = np.clip(35 + 25 * np.sin(_h / 12.0) + _rng.normal(0, 8, (N_SCEN, T_TOT)), 0, None)
P = np.clip(1.5 + 1.0 * np.sin(_h / 16.0 + 1.0) + _rng.normal(0, 0.5, (N_SCEN, T_TOT)),
            -0.5, None)
V = G * P                                   # hourly value of production per scenario
PI = np.full(N_SCEN, 1.0 / N_SCEN)          # scenario probabilities (uniform)

# Expected (scenario-mean) series -- what here-and-now models and plots use.
g = PI @ G
p = PI @ P
v = PI @ V
v_w = v[:T]                                 # week-0 slice for single-week models

# L_sc[sc, t] = value lost if a failure hits at hour t under scenario sc
# (outage truncated at the horizon).
_cs = np.hstack([np.zeros((N_SCEN, 1)), np.cumsum(V, axis=1)])
_idx = np.minimum(np.arange(T_TOT) + OUTAGE, T_TOT)
L_sc = _cs[:, _idx] - _cs[:, np.arange(T_TOT)]
Lbar = PI @ L_sc                            # expected outage loss per failure hour
Lbar_w = Lbar[:T]                           # week-0 slice for single-week models

# ------------------------------------------------------------------ crew cost of maintenance
CREW_COST = 50.0        # EUR per window at the weekday office-hour rate
                         # (placeholder -- calibrate against real O&M crew tariffs)
OFFICE = (9, 18)         # office hours: start inclusive, end exclusive
_hod = _h % 24           # hour of day
_dow = _h // 24 % 7      # day of week (0 = Monday of week 0)
_is_office = (_dow < 5) & (_hod >= OFFICE[0]) & (_hod < OFFICE[1])
CREW_MULT = np.where(_is_office, 1.0, 2.0)  # off-hours / weekend: DOUBLE cost


def crew_cost(action: Action) -> float:
    """Crew cost of a window starting at absolute hour `action`
    (weekday office rate, doubled on nights and weekends)."""
    if action is None:
        return 0.0
    return CREW_COST * float(CREW_MULT[action])


# ------------------------------------------------------------------ derived
Action = int | None
ACTIONS: list[Action] = [None] + list(range(T - WINDOW + 1))
LOSSES = np.append(Lbar_w, 0.0)             # week-0 scenarios: failure at t / none


def remaining_losses(h0: int) -> np.ndarray:
    """Expected outage-loss scenarios for failures at hours h0..T_TOT-1 (+'none')."""
    return np.append(Lbar[h0:], 0.0)


def age_profile(action: Action, h0: int = 0, a0: float = A0,
                H: int = T_TOT) -> np.ndarray:
    """Age over hours h0..H-1 under a single window at absolute hour `action`
    (or no window): a0 + t - h0 before the window, t - s from s onward."""
    hours = np.arange(h0, H)
    if action is None:
        return a0 + hours - h0
    return np.where(hours < action, a0 + hours - h0, hours - action)


def age_profile_multi(windows: list[int], a0: float = A0,
                      H: int = T_TOT) -> np.ndarray:
    """Age over the whole horizon with resets at each window start."""
    hours = np.arange(H)
    age = a0 + hours.astype(float)
    for s in windows:
        age = np.where(hours < s, age, hours - s)
    return age


def hazard(age: np.ndarray) -> np.ndarray:
    """Linear hazard lambda(age), capped at 1 (cap never binds here)."""
    return np.minimum(LAM0 + K * age, 1.0)


def downtime_e(action: Action) -> float:
    """EXPECTED value of production lost inside a window starting at `action`
    (absolute hour), averaged over the (g, p) scenarios. Negative only if the
    window falls on hours with negative net revenue (negative prices)."""
    if action is None:
        return 0.0
    return float(PI @ V[:, action:action + WINDOW].sum(axis=1))


def age_end(action: Action, a0: float = A0, H: int = T_TOT) -> float:
    """Age at the end of horizon H under a single window at `action`."""
    if action is not None:
        return float(H - 1 - action)
    return float(a0 + H - 1)


# ------------------------------------------------------------------ result container
@dataclass
class Solution:
    """Uniform result type returned by every model in article.models."""
    action: Action                        # first maintenance start hour, None = skip
    objective: float                      # model objective at the optimum (EUR)
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def performed(self) -> bool:
        return self.action is not None
