"""article/reporting.py

Persistence helpers for experiment outputs: long-format CSV (one row per
(policy, simulation)) — the tidy format seaborn and pandas want for figures
and paired statistics.
"""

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
