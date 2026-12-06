"""article/data.py

Shared data layer for ALL models. This module is not a container object: it
is MODULE-LEVEL STATE -- constants and scenario arrays computed at import
time from a FIXED RNG (seed 0). Two consequences, deliberate:
  * models read LAM0 / K dynamically (data.LAM0, data.hazard), so an
    experimenter can re-calibrate the hazard and rebuild WITHOUT restarting
    or touching model code;

THE DATA SEAM (invariant for every consumer):
  hour convention : absolute hour 0 = Monday 00:00 of week 0;
                    week w occupies hours [w*T, (w+1)*T)
  money           : EUR; per-hour revenue/value is EUR/h
  age/hazard      : age in hours since last maintenance (reset at window
                    START); hazard = min(LAM0 + K*age, 1), probability/hour
  policy          : any policy is a list of absolute window-start hours

Exogenous uncertainty: N_SCEN iid scenarios of generation and price over the
full multi-week horizon (fixed RNG). These are INDEPENDENT of failures: the
failure process is estimated within the models from the endogenous hazard
(condition/age), so (g, p) scenarios and failure scenarios factorize --

    E[loss] = sum_t lambda_t(a) * E_sc[ L_sc[t] ],

and the here-and-now models can simply use the scenario-mean series, staying
linear. The DD-DRO ambiguity ball is placed ONLY on the failure distribution.

CALIBRATION NOTE (recalibrated so the maintenance decision is non-trivial):
with K = 2e-6 the weekly failure probability was ~6% and one window saved
~tens of EUR, far below any realistic crew cost -> every model correctly
chose "do nothing". Now K = 1.5e-5 and CREW_COST = 150 EUR so that the
hazard savings of a window (~200-600 EUR over the horizons) compete with
the crew premium. ALL of LAM0, K, CREW_COST are placeholders to be replaced
by calibrated hazard estimates and O&M crew tariffs.

Maintenance crew cost: windows starting OUTSIDE weekday office hours
(09:00-18:00 Mon-Fri) cost DOUBLE the office-rate crew cost. Hour 0 of the
horizon = Monday 00:00 of week 0.

Maintenance cadence: ONE window per week (single-week models: at most one
window; multistage: at most one per week, up to WEEKS windows over the
horizon, with age carrying across weeks).

KNOWN CONVENTION DIFFERENCE (deliberate; do not "fix" silently): the MILPs
take the failure expectation as sum_t lambda_t * Lbar[t] WITHOUT
renormalizing when sum_t lambda_t exceeds 1, while dddro / the rolling path /
the simulator work on a normalized one-failure-per-week distribution with an
explicit "no failure" mass. Second-order at current calibration
(sum lambda_t per week ~ O(1)); revisit only if K grows.

Exports
-------
constants : T, WEEKS, T_TOT, WINDOW, OUTAGE, A0, LAM0, K, N_SCEN, PI
crew      : CREW_COST, OFFICE, CREW_MULT (T_TOT vector), crew_cost()
scenarios : G, P (N_SCEN x T_TOT), V = G*P, L_sc (outage loss per scenario)
means     : g, p, v (= E[V]), v_w (week 0), Lbar (= E[L_sc]), Lbar_w (week 0)
generative: synthetic_paths(rng) -- draw fresh (g, p) realizations (backtest)
derived   : ACTIONS, LOSSES, Action, remaining_losses(), nominal_cost()
helpers   : age_profile, age_profile_multi, hazard, downtime_e, age_end
container : Solution (uniform result type every model returns)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ------------------------------------------------------------------ parameters
T = 168  # one week in hours
WEEKS = 4  # stages of the multistage model
T_TOT = WEEKS * T
WINDOW = 4  # maintenance window length in hours
OUTAGE = 24  # forced outage length after a failure, in hours
A0 = 72  # hours since last maintenance at t = 0 (known initial state)
LAM0 = 1e-4  # baseline hourly failure probability right after maintenance
K = 1.5e-5  # hazard growth per hour of age: lambda_t = LAM0 + K * age_t

Action = int | None


# ------------------------------------------------------------------ (g, p) scenarios
N_SCEN = 16
_rng = np.random.default_rng(0)
_h = np.arange(T_TOT)


def synthetic_paths(
    rng: np.random.Generator, n: int = T_TOT, noise_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one fresh (generation, price) path of length n from the SAME
    generative process as the module scenarios (sinusoid + Gaussian noise,
    clipped): generation in MW (>= 0), price in EUR/MWh (floor -0.5).

    Used by the backtest simulator; independent of the failure process.
    Returns (g_draw, p_draw), each shape (n,), units MW and EUR/MWh.
    """
    h = np.arange(n)
    # replace the two noise terms:
    g_draw = np.clip(
        35 + 25 * np.sin(h / 12.0) + rng.normal(0, 8 * noise_scale, n), 0, None
    )
    p_draw = np.clip(
        1.5 + 1.0 * np.sin(h / 16.0 + 1.0) + rng.normal(0, 0.5 * noise_scale, n),
        -0.5,
        None,
    )
    return g_draw, p_draw


G = np.clip(35 + 25 * np.sin(_h / 12.0) + _rng.normal(0, 12, (N_SCEN, T_TOT)), 0, None)
P = np.clip(
    1.5 + 1.0 * np.sin(_h / 16.0 + 1.0) + _rng.normal(0, 4, (N_SCEN, T_TOT)),
    -0.5,
    None,
)
V = G * P  # hourly value of production per scenario (EUR/h)
PI = np.full(N_SCEN, 1.0 / N_SCEN)  # scenario probabilities (uniform)

# Expected (scenario-mean) series -- what here-and-now models and plots use.
g = PI @ G  # MW
p = PI @ P  # EUR/MWh
v = PI @ V  # EUR/h
v_w = v[:T]  # week-0 slice for single-week models

# L_sc[sc, t] = value lost (EUR) if a failure hits at hour t under scenario sc
# (24h outage truncated at the horizon end).
_cs = np.hstack([np.zeros((N_SCEN, 1)), np.cumsum(V, axis=1)])
_idx = np.minimum(np.arange(T_TOT) + OUTAGE, T_TOT)
L_sc = _cs[:, _idx] - _cs[:, np.arange(T_TOT)]
Lbar = PI @ L_sc  # expected outage loss per failure hour (EUR)
Lbar_w = Lbar[:T]  # week-0 slice for single-week models


# ------------------------------------------------------------------ crew cost of maintenance
CREW_COST = 150.0  # EUR per window at the weekday office-hour rate
OFFICE = (9, 18)  # office hours: start inclusive, end exclusive
_hod = _h % 24  # hour of day
_dow = _h // 24 % 7  # day of week (0 = Monday of week 0)
_is_office = (_dow < 5) & (_hod >= OFFICE[0]) & (_hod < OFFICE[1])
CREW_MULT = np.where(_is_office, 1.0, 2.0)  # off-hours / weekend: DOUBLE cost


def crew_cost(action: Action) -> float:
    """Crew cost in EUR of a window starting at absolute hour `action`
    (weekday office rate, doubled on nights and weekends); 0.0 for None.
    CONTRACT: `action` must be a valid absolute hour in [0, T_TOT - WINDOW];
    out-of-range indices raise IndexError (nothing else is checked)."""
    if action is None:
        return 0.0
    return CREW_COST * float(CREW_MULT[action])


# ------------------------------------------------------------------ derived
ACTIONS: list[Action] = [None] + list(range(T - WINDOW + 1))
LOSSES = np.append(Lbar_w, 0.0)  # week-0 scenarios: failure at t / none


def remaining_losses(h0: int) -> np.ndarray:
    """Expected outage-loss scenarios (EUR) for failures at absolute hours
    h0..T_TOT-1, plus a trailing "no failure" mass of 0. Length T_TOT - h0 + 1.
    The rolling DD-DRO path uses this over the remaining horizon each week."""
    return np.append(Lbar[h0:], 0.0)


def age_profile(
    action: Action, h0: int = 0, a0: float = A0, H: int = T_TOT
) -> np.ndarray:
    """Age over hours h0..H-1 (length H - h0) under a SINGLE window at
    absolute hour `action` (or no window): age = a0 + t - h0 before the
    window, t - s from s onward (reset at window START). Units: hours.
    Single-week models use this with H = T (week 0 only)."""
    hours = np.arange(h0, H)
    if action is None:
        return a0 + hours - h0
    return np.where(hours < action, a0 + hours - h0, hours - action)


def age_profile_multi(windows: list[int], a0: float = A0, H: int = T_TOT) -> np.ndarray:
    """Age over hours 0..H-1 (length H) with resets at EACH window start in
    `windows` (absolute hours, any order, any count). Used by the multistage
    MILP comparison, the rolling policy, and the simulator."""
    hours = np.arange(H)
    age = a0 + hours.astype(float)
    for s in windows:
        age = np.where(hours < s, age, hours - s)
    return age


def hazard(age: np.ndarray) -> np.ndarray:
    """Linear hazard lambda(age) = min(LAM0 + K * age, 1), probability/hour.
    Reads LAM0 / K DYNAMICALLY from module state -- recalibration here
    reaches every model and simulator on their next call (the endogeneity
    experiment depends on this)."""
    return np.minimum(LAM0 + K * age, 1.0)


def downtime_e(action: Action) -> float:
    """EXPECTED value of production lost in EUR inside a window starting at
    absolute hour `action`, averaged over the (g, p) scenarios; 0.0 for None.
    Can be NEGATIVE if the window falls on hours with negative net revenue
    (negative prices) -- maintenance then earns revenue. Same index contract
    as crew_cost()."""
    if action is None:
        return 0.0
    return float(PI @ V[:, action : action + WINDOW].sum(axis=1))


def age_end(action: Action, a0: float = A0, H: int = T_TOT) -> float:
    """Age in hours at the end of horizon H under a SINGLE window at
    `action`: H - 1 - action if maintained, else a0 + H - 1."""
    if action is not None:
        return float(H - 1 - action)
    return float(a0 + H - 1)


def nominal_cost(windows: list[int], h0: int = 0, H: int = T_TOT) -> float:
    """COMMON REPORTING YARDSTICK (EUR): nominal expected cost of a FIXED
    policy (list of absolute window-start hours) over hours h0..H-1:

        E[cost] = sum_s downtime_e(s) + sum_s crew_cost(s)
                  + sum_t lambda_t(age_profile_multi(windows)) * Lbar[t],

    i.e. the same nominal expectation functional the here-and-now MILPs
    minimize -- evaluated, never optimized. Use it to compare the POLICIES
    different models choose on one metric. Do NOT use it to rank robustness
    premiums: dddro / rolling-DD-DRO objectives are robust values and are
    deliberately incomparable to it.

    Windows must lie within [h0, H - WINDOW] (an end-of-slice window would
    spill past H in downtime_e).

    Identities at the current calibration (good sanity checks):
      * nominal_cost(windows, H=T_TOT) reproduces the multistage rho=0
        objective for ITS optimal windows;
      * nominal_cost([s], H=T) reproduces the linear objective.
    One systematic difference: hazard() clips lambda at 1, the MILPs do not
    -- irrelevant at current K, revisit if K grows.
    """
    wins = [s for s in windows if h0 <= s < H - WINDOW + 1]
    dt = sum(downtime_e(s) for s in wins)
    cw = sum(crew_cost(s) for s in wins)
    lam = hazard(age_profile_multi(wins, H=H))
    fail = float((lam * Lbar[h0:H]).sum())
    return dt + cw + fail


# ------------------------------------------------------------------ result container
@dataclass
class Solution:
    """Uniform result type returned by every model in article.models.

    Fields
    ------
    action    : first maintenance start hour (absolute), None = skip.
    objective : model objective at the optimum, EUR. NOTE for multistage with
                rho > 0 this is the summed per-stage ROBUST policy cost, not
                the optimum of one optimization problem.
    extras    : free-form dict; keys every model sets (relied on by main.py
                and visualization.py): "model", "windows" (list of absolute
                start hours), "age_end" (h); robust models add "rho".
                Common cost decomposition (EUR): "downtime", "crew",
                "failure_loss".

    A caller may NOT assume: any key beyond those above; a particular
    window ordering (multistage sorts; the rolling path appends in week
    order); or that `action` identifies the policy alone (use extras
    ["windows"] for anything multi-window).
    """

    action: Action  # first maintenance start hour, None = skip
    objective: float  # model objective at the optimum (EUR)
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def performed(self) -> bool:
        """True iff at least one maintenance window was scheduled."""
        return self.action is not None
