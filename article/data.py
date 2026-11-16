"""article/data.py

Shared data layer for ALL models: constants, seeded synthetic series, and
the action-dependent quantities that both the linear MILP and the DD-DRO
model need. Swap the series definitions for real forecast files without
touching the models or the visualization.

Exports
-------
constants : T, WINDOW, OUTAGE, A0, LAM0, K
series    : g (MW), p (EUR/MWh), v (= g*p, EUR/h), L (outage loss if failure at t)
derived   : LOSSES (scenario losses incl. "no failure"), ACTIONS (candidates)
helpers   : age_profile, hazard, downtime, age_end   (used by both models)
container : Solution (uniform result type every model returns)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ------------------------------------------------------------------ parameters
T = 168        # horizon length in hours (one week)
WINDOW = 4     # maintenance window length in hours
OUTAGE = 24    # forced outage length after a failure, in hours
A0 = 72        # hours since last maintenance at t = 0 (known initial state)
LAM0 = 1e-4    # baseline hourly failure probability right after maintenance
K = 2e-6       # hazard growth per hour of age: lambda_t = LAM0 + K * age_t

# ------------------------------------------------------------------ series
_rng = np.random.default_rng(0)
_hours = np.arange(T)

g = np.clip(35 + 25 * np.sin(_hours / 12.0) + _rng.normal(0, 8, T), 0, None)
p = np.clip(1.5 + 1.0 * np.sin(_hours / 16.0 + 1.0) + _rng.normal(0, 0.5, T), -0.5, None)

v = g * p                                                        # value, EUR per hour
L = np.array([v[t:t + OUTAGE].sum() for t in range(T)])           # outage loss at t

# ------------------------------------------------------------------ derived
ACTIONS: list[int | None] = [None] + list(range(T - WINDOW + 1))
LOSSES = np.append(L, 0.0)     # scenarios: "failure at hour t" (t < T), "no failure"

Action = int | None


def age_profile(action: Action) -> np.ndarray:
    """age_t under action, same convention everywhere:
    A0 + t before the window, t - s from a window starting at s onward."""
    hours = np.arange(T)
    if action is None:
        return A0 + hours
    return np.where(hours < action, A0 + hours, hours - action)


def hazard(age: np.ndarray) -> np.ndarray:
    """Linear hazard lambda(age), capped at 1 (cap never binds here)."""
    return np.minimum(LAM0 + K * age, 1.0)


def downtime(action: Action) -> float:
    """Production value lost inside the maintenance window."""
    return 0.0 if action is None else float(v[action:action + WINDOW].sum())


def age_end(action: Action) -> float:
    """Equipment age (h) at the end of the week under action."""
    return float(T - 1 - action) if action is not None else float(A0 + T - 1)


# ------------------------------------------------------------------ result container
@dataclass
class Solution:
    """Uniform result type returned by every model in article.models."""
    action: Action                        # maintenance start hour, None = skip
    objective: float                      # model objective at the optimum (EUR)
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def performed(self) -> bool:
        return self.action is not None
