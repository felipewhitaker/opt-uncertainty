"""article/models/__init__.py

Model registry. Every model module in this package implements the SAME
interface, so main and visualization can consume either one through
get(<name>) with only the name changing:

    NAME      : str                  -- module identifier
    build()   -> model object
    solve(m)  -> solved model
    solution(m) -> article.data.Solution
    run(...)  -> Solution            (build + solve + solution in one call)
"""

import importlib

MODELS = ("linear", "dddro")


def get(name: str):
    """Return the model module by name ('linear' or 'dddro')."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
    return importlib.import_module(f"{__name__}.{name}")
