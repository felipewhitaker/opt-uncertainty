"""article/reporting.py

Persistence helpers for experiment outputs. Every experiment in the package
can dump its results so the article's figures/tables are regenerated from
saved data rather than from console copy-paste.

Two formats:
  save_long()    one row per (policy, simulation) -- the tidy format seaborn
                 and pandas want for figures and paired statistics
  save_summary() one row per policy -- the numbers for the paper's tables
"""

from __future__ import annotations

import csv
from pathlib import Path


def ensure_dir(outdir: str | Path) -> Path:
    path = Path(outdir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_long(path: str | Path, records: list[dict]) -> Path:
    """Write a long-format CSV (records: list of dicts, keys = columns)."""
    path = Path(path)
    if not records:
        return path
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"  saved: {path}")
    return path


def save_summary(path: str | Path, rows: list[dict]) -> Path:
    """Alias of save_long (same mechanics); kept for readable call sites."""
    return save_long(path, rows)
