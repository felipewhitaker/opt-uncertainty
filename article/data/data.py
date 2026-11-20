"""article/data.py

Shared data layer for ALL models.

Exogenous uncertainty: N_SCEN scenarios of generation and price over the
full multi-week horizon — either synthetic (module defaults, self-contained)
or hydrated from real 2025 data via hydrate() / article.hydrate. These are
INDEPENDENT of failures: the failure process is driven by the endogenous
hazard, so E[loss] = sum_t lambda_t(a) * E_sc[L_sc[t]] and the nominal MILP
operates on scenario means, staying linear. The robust planner's ambiguity
ball sits on the JOINT scenario x failure distribution (see models.robust).

Failure semantics: per-hour Bernoulli(lambda_t) draws in the simulator; a
failure starts an OUTAGE-hour forced outage during which no NEW failure
can start. Multiple failures per week are possible. Failures do NOT reset
equipment age (a corrective repair restores function, not the preventive
maintenance schedule): age is a deterministic function of the window list —
hence the simulated world is exactly the nominal planner's model. The
planners' sum_t lambda_t * Lbar_t is the linearized expectation of this
process (exact when outages don't overlap; mild over-count otherwise).

Crew calendar: anchored to the DATA via configure_calendar(datetime) —
hour 0 of the horizon becomes a real timestamp and CREW_MULT is rebuilt IN
PLACE from actual weekdays/hours (office Mon-Fri 09-18, double otherwise).
Without anchoring, a positional fallback (hour 0 = Monday 00:00) applies
silently in synthetic mode.

In-place mutation discipline: set_scenarios_inplace and configure_calendar
mutate G/P/V/v/g/p/L_sc/Lbar/CREW_MULT with arr[:] = new, never rebinding,
because modules bind these arrays (and the views v_w, Lbar_w) at import;
rebinding would silently desynchronize them. Shapes are fixed at import
(N_SCEN x T_TOT); changing them requires a process restart.

Calibration note: LAM0, K, CREW_COST are placeholders. With real MW x
R$/MWh data, hourly revenue dwarfs CREW_COST=150 -> every planner
maintains aggressively; hydrate() prints a calibration report.

Exports
-------
constants : T, WEEKS, T_TOT, WINDOW, OUTAGE, A0, LAM0, K, N_SCEN, PI
crew      : CREW_COST, OFFICE, CREW_MULT, crew_cost(), configure_calendar()
scenarios : G, P, V; means g, p, v; losses L_sc, Lbar
mutators  : set_scenarios_inplace, register_history, hydrate
generative: synthetic_paths(rng) -- fresh (g, p) path (registered history
            preferred, sinusoidal fallback)
helpers   : age_profile_multi, hazard, downtime_e, pd_ts_to_dt
container : Solution
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timedelta
from typing import Any

import numpy as np

# ------------------------------------------------------------------ parameters
T = 168  # one week in hours
WEEKS = 4  # stages of the multistage model
T_TOT = WEEKS * T
WINDOW = 4  # maintenance window length in hours
OUTAGE = 24  # forced outage length; also the failure exclusion zone
A0 = 72  # hours since last maintenance at t = 0 (known state)
LAM0 = 1e-4  # baseline hourly failure probability right after maintenance
K = 1.5e-5  # hazard growth per hour of age: lambda_t = LAM0 + K * age_t

Action = int | None

# ------------------------------------------------------------------ scenarios (synthetic defaults)
N_SCEN = 8
PI = np.full(N_SCEN, 1.0 / N_SCEN)


def _synthetic_gp(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    h = np.arange(n)
    g = np.clip(35 + 25 * np.sin(h / 12.0) + rng.normal(0, 8, n), 0, None)
    p = np.clip(1.5 + 1.0 * np.sin(h / 16.0 + 1.0) + rng.normal(0, 0.5, n), -0.5, None)
    return g, p


_rng = np.random.default_rng(0)
G = np.empty((N_SCEN, T_TOT))
P = np.empty((N_SCEN, T_TOT))
for _i in range(N_SCEN):
    G[_i], P[_i] = _synthetic_gp(_rng, T_TOT)
V = G * P

g = PI @ G
p = PI @ P
v = PI @ V
v_w = v[:T]  # VIEW of v: follows in-place updates

_idx = np.minimum(np.arange(T_TOT) + OUTAGE, T_TOT)  # outage truncation index


def _loss_from_v(v_mat: np.ndarray) -> np.ndarray:
    cs = np.hstack([np.zeros((v_mat.shape[0], 1)), np.cumsum(v_mat, axis=1)])
    return cs[:, _idx] - cs[:, np.arange(T_TOT)]


L_sc = _loss_from_v(V)
Lbar = PI @ L_sc
Lbar_w = Lbar[:T]  # VIEW of Lbar (diagnostics)

# ------------------------------------------------------------------ crew cost
CREW_COST = 150.0  # EUR/window at the weekday office-hour rate (placeholder)
OFFICE = (9, 18)  # office hours: start inclusive, end exclusive
CALENDAR_ANCHOR: datetime | None = None
_positional_warned = False
CREW_MULT = np.ones(T_TOT)  # mutated in place, never rebound


def _positional_crew_mult() -> np.ndarray:
    """Legacy positional calendar: hour 0 = Monday 00:00."""
    hod = np.arange(T_TOT) % 24
    dow = np.arange(T_TOT) // 24 % 7
    return np.where((dow < 5) & (hod >= OFFICE[0]) & (hod < OFFICE[1]), 1.0, 2.0)


def _calendar_crew_mult(anchor: datetime) -> np.ndarray:
    """Weekday/hour pattern from a real anchor timestamp (pure datetime
    arithmetic: stamp.weekday(), stamp.hour)."""
    weekday = np.empty(T_TOT, dtype=int)
    hod = np.empty(T_TOT, dtype=int)
    for t in range(T_TOT):
        stamp = anchor + timedelta(hours=t)
        weekday[t] = stamp.weekday()
        hod[t] = stamp.hour
    return np.where((weekday < 5) & (hod >= OFFICE[0]) & (hod < OFFICE[1]), 1.0, 2.0)


def configure_calendar(anchor: datetime | None = None) -> datetime | None:
    """Anchor the horizon to a real timestamp and rebuild CREW_MULT IN PLACE.
    anchor=None restores the positional fallback (hour 0 = Monday 00:00)
    with a one-time warning when an anchored calendar is being discarded."""
    global CALENDAR_ANCHOR, _positional_warned
    if anchor is None:
        CREW_MULT[:] = _positional_crew_mult()
        if CALENDAR_ANCHOR is not None and not _positional_warned:
            warnings.warn(
                "crew calendar reset to positional fallback (horizon hour 0 = Monday 00:00)",
                stacklevel=2,
            )
            _positional_warned = True
        CALENDAR_ANCHOR = None
        return None
    CREW_MULT[:] = _calendar_crew_mult(anchor)
    CALENDAR_ANCHOR = anchor
    return anchor


CREW_MULT[:] = _positional_crew_mult()  # silent synthetic-mode default


def crew_cost(action: Action) -> float:
    """Crew cost of a window starting at absolute hour `action`."""
    if action is None:
        return 0.0
    return CREW_COST * float(CREW_MULT[action])


# ------------------------------------------------------------------ derived
def age_profile_multi(windows: list[int], a0: float = A0, H: int = T_TOT) -> np.ndarray:
    """Age over the whole horizon with resets AT each window start hour
    (age = 0 at the start; +1 every hour thereafter, through the window —
    the package-wide convention since v3.2)."""
    hours = np.arange(H)
    age = a0 + hours.astype(float)
    for s in windows:
        age = np.where(hours < s, age, hours - s)
    return age


def hazard(age: np.ndarray) -> np.ndarray:
    """Linear hazard lambda(age), capped at 1."""
    return np.minimum(LAM0 + K * age, 1.0)


def downtime_e(action: Action) -> float:
    """EXPECTED value of production lost inside a window starting at `action`.
    Negative only if the window falls on negative-net-revenue hours."""
    if action is None:
        return 0.0
    return float(PI @ V[:, action : action + WINDOW].sum(axis=1))


# ------------------------------------------------------------------ mutators
_history: dict[str, np.ndarray] = {}


def set_scenarios_inplace(g_new: np.ndarray, p_new: np.ndarray) -> None:
    """Replace scenario content IN PLACE (identity-preserving). Shapes must
    equal (N_SCEN, T_TOT) — fixed at import by design."""
    g_new = np.asarray(g_new, dtype=float)
    p_new = np.asarray(p_new, dtype=float)
    if g_new.shape != (N_SCEN, T_TOT) or p_new.shape != (N_SCEN, T_TOT):
        raise ValueError(
            f"scenarios must have shape {(N_SCEN, T_TOT)}; got "
            f"{g_new.shape} / {p_new.shape}. Reshape via the "
            f"bootstrap, or restart with different constants."
        )
    G[:] = g_new
    P[:] = p_new
    V[:] = G * P
    v[:] = PI @ V
    g[:] = PI @ G
    p[:] = PI @ P
    L_sc[:] = _loss_from_v(V)
    Lbar[:] = PI @ L_sc  # Lbar_w (view) follows


def register_history(gp: dict[str, np.ndarray]) -> None:
    """Register real (g, p) history; synthetic_paths draws fresh wrap-around
    blocks from it. Both arrays must share length."""
    lens = {k: len(x) for k, x in gp.items()}
    if len(set(lens.values())) != 1:
        raise ValueError(f"history lengths differ: {lens}")
    _history.clear()
    _history.update({k: np.asarray(x, dtype=float) for k, x in gp.items()})


def synthetic_paths(rng: np.random.Generator, n: int = T_TOT) -> tuple[np.ndarray, np.ndarray]:
    """One fresh (g, p) path: contiguous wrap-around block from the
    registered history, or the synthetic generator."""
    if _history:
        start = int(rng.integers(0, len(_history["g"])))
        idx = (start + np.arange(n)) % len(_history["g"])
        return _history["g"][idx], _history["p"][idx]
    return _synthetic_gp(rng, n)


# ------------------------------------------------------------------ hydration entry
def pd_ts_to_dt(ts) -> datetime:
    """pandas Timestamp -> tz-naive datetime (calendar anchoring)."""
    dt = ts.to_pydatetime()
    return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt


def hydrate(
    data_dir: str | Any = "data",
    usina: list[str] | None = None,
    tipo: list[str] | None = None,
    subm: str | None = "SE",
    year: int = 2025,
    months: list[tuple[int, int]] | None = None,
    seed: int = 0,
    start: datetime | None = None,
    calibrate_hint: bool = True,
) -> dict[str, Any]:
    """Download-or-discover real 2025 data, register history, rebuild the
    scenario arrays IN PLACE, anchor the crew calendar. Call BEFORE any
    experiment; raises article.hydrate.HydrationError when unresolvable."""
    from pathlib import Path

    from article.data.hydrate import block_bootstrap
    from article.data.hydrate import join_on_time
    from article.data.hydrate import load_ccee_pld
    from article.data.hydrate import load_ons_generation

    months = months or [(year, 1)]  # January alone: 744h >= 672h horizon
    print(f"hydrating: ONS generation {months} + CCEE PLD {year} [dir={data_dir}]")
    gen = load_ons_generation(Path(data_dir), months, usina=usina, tipo=tipo)
    price = load_ccee_pld(Path(data_dir), year, subm=subm)
    g_hist, p_hist = join_on_time(gen, price)
    register_history({"g": g_hist, "p": p_hist})

    rng = np.random.default_rng(seed)
    set_scenarios_inplace(
        block_bootstrap(g_hist, N_SCEN, T_TOT, rng), block_bootstrap(p_hist, N_SCEN, T_TOT, rng)
    )

    anchor = start or pd_ts_to_dt(gen.ts[0])
    configure_calendar(anchor)

    mean_rev = float(v.mean())
    print(f"  scenarios rebuilt in place; crew calendar anchored at {anchor}")
    print(
        f"  history: {len(g_hist)}h | mean hourly revenue ~ {mean_rev:,.0f} "
        f"| E[outage loss] ~ {float(Lbar.mean()):,.0f}"
    )
    if calibrate_hint:
        print(
            f"  CALIBRATION WARNING: CREW_COST={CREW_COST:.0f} is a "
            f"placeholder. With real MW x R$/MWh revenue, expected outage "
            f"losses dwarf the crew cost and every planner maintains at "
            f"every slot. Rescale CREW_COST (and optionally LAM0/K) so a "
            f"window's hazard saving stays the same order as its crew cost."
        )
    return {
        "hours": len(g_hist),
        "anchor": str(anchor),
        "mean_hourly_revenue": mean_rev,
        "mean_outage_loss": float(Lbar.mean()),
    }


# ------------------------------------------------------------------ result container
@dataclass
class Solution:
    """Uniform result type returned by every model in article.models."""

    action: Action
    objective: float
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def performed(self) -> bool:
        return self.action is not None
