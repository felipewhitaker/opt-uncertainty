"""article/models/__init__.py

Model registry. Every model module in this package implements the SAME
interface, so main and visualization can consume any of them via
get(<name>) with only the name changing:

    NAME        : str
    build(rho=...) -> model object
    solve(m)    -> solved model
    solution(m) -> article.data.Solution
    run(rho=...) -> Solution            (build + solve + solution in one call)

rho semantics: linear ignores it (trusts the nominal hazard); dddro uses it
as the KL ambiguity radius; multistage switches between a here-and-now MILP
(rho = 0) and a rolling DD-DRO policy (rho > 0).
"""

from __future__ import annotations

import importlib

MODELS = ("linear", "dddro", "multistage")


def get(name: str):
    """Return the model module by name."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
    return importlib.import_module(f"{__name__}.{name}")
