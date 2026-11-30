"""article/models/__init__.py

Model registry: maps a model NAME to the module implementing it.

THE MODEL SEAM (the only contract main.py and visualization.py rely on)
------------------------------------------------------------------------
Every module listed in MODELS below must expose, at module level:

    NAME        : str                          -- same value as its key in MODELS
    build(...)  -> model object                -- Pyomo ConcreteModel or an
                                                  equivalent mutable program object
    solve(m)    -> Anything                    -- RETURN VALUE IS UNSPECIFIED;
                                                  callers must ignore it and use
                                                  solution(m) instead
    solution(m) -> article.data.Solution       -- THE real contract: uniform
                                                  result type for all consumers
    run(rho=0.0)-> Solution                    -- convenience: build + solve +
                                                  solution in one call

INVARATIANT (deliberate, supports article.endogeneity): every model reads the
hazard parameters LAM0 / K from article.data AT BUILD/SOLVE TIME (dynamically),
never copied at import time.

rho semantics: linear ignores it (trusts the nominal hazard); dddro uses it as
the KL ambiguity radius (nats); multistage switches between the here-and-now
MILP (rho = 0) and the rolling DD-DRO policy (rho > 0).

Extending for research: to add a new formulation, create `models/<name>.py`
implementing the five members above and append "<name>" to MODELS. No base
class, no plugin machinery -- this tuple is the whole registry. (If you change
main.py's --model argument choices, update them to match; they are not
auto-derived.)
"""

from __future__ import annotations

import importlib

MODELS = ("linear", "dddro", "multistage")


def get(name: str):
    """Return the model module registered under `name`.

    Raises ValueError for any name not in MODELS; callers should treat the
    returned object as opaque except for the five seam members documented in
    the module docstring.
    """
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
    return importlib.import_module(f"{__name__}.{name}")
