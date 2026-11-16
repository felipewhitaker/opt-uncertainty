"""article/data.py

Inputs for the weekly maintenance-timing problem. Currently synthetic data
from a fixed RNG; swap the functions for real forecast files later without
touching the model or the visualization.

Exports
-------
Constants : T, WINDOW, OUTAGE, A0, LAM0, K
Series    : g (MW), p (EUR/MWh), v (= g*p, EUR/h), L (outage loss if failure at t)
"""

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

# Value of production (EUR per hour) -- the only series the model needs
v = g * p

# L[t] = production value lost if a failure hits at hour t
# (outage truncated at the horizon)
L = np.array([v[t:t + OUTAGE].sum() for t in range(T)])
