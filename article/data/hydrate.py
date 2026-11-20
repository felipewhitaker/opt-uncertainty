"""article/hydrate.py

Hydration of real 2025 Brazilian data for the `article` package:

  generation : ONS "Geração por Usina em Base Horária" (dataset
               geracao-usina-2), monthly CSVs `Geracao_Usina_2-2025-MM`,
               columns din_instante / nome_usina / cod_tipo_usina /
               val_geracao (hourly average MW). UTF-8, ';'-delimited,
               '.' decimals, dd/mm/yyyy timestamps (ONS data dictionary).
  price      : CCEE "PLD Horário" (dataset pld_horario), one yearly CSV
               `pld_horario_2025`, hourly PLD per submercado (R$/MWh).

Resolution order per file: (1) discover in the data dir (normalized,
case-insensitive stem match); (2) download via the portal's CKAN
package_show API (URL resolved at run time; only dataset IDs are
hard-coded); (3) print manual-fetch instructions and raise HydrationError.

Neither dataset carries both signals: ONS = MW only, CCEE = R$/MWh only.
The two sources are joined on the common hourly timeline by join_on_time().
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ONS_PACKAGE = "geracao-usina-2"
ONS_ENDPOINT = "https://dados.ons.org.br"
ONS_PAGE = f"{ONS_ENDPOINT}/dataset/geracao-usina-2"
CCEE_PACKAGE = "pld_horario"
CCEE_ENDPOINT = "https://dadosabertos.ccee.org.br"
CCEE_PAGE = f"{CCEE_ENDPOINT}/dataset/pld_horario"

HORIZON_HOURS = 4 * 168  # keep in sync with article.data.T_TOT
MIN_HISTORY_HOURS = HORIZON_HOURS  # >= one horizon of history required


class HydrationError(RuntimeError):
    """Data cannot be located/downloaded; message carries manual-fetch steps."""


@dataclass
class HydratedSeries:
    ts: pd.DatetimeIndex
    values: np.ndarray
    source: str


def _norm(name: str) -> str:
    """Normalization for tolerant filename matching."""
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")


def _discover(data_dir: Path, stem_core: str) -> Path | None:
    """Find an existing CSV/Parquet whose normalized name contains the
    normalized stem (e.g. stem 'geracao_usina_2-2025-01' matches
    'Geracao_Usina_2-2025-01.csv')."""
    if not data_dir.is_dir():
        return None
    want = _norm(stem_core)
    for f in sorted(data_dir.iterdir()):
        if f.suffix.lower() in (".csv", ".parquet") and want in _norm(f.stem):
            return f
    return None


def _ckan_resources(package_id: str, endpoint: str) -> list[dict]:
    import requests

    resp = requests.get(
        f"{endpoint}/api/3/action/package_show", params={"id": package_id}, timeout=60
    )
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("success"):
        raise HydrationError(f"CKAN API refused package_show for {package_id}")
    return payload["result"].get("resources", [])


def _download(resource_url: str, dest: Path) -> Path:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(resource_url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    return dest


def _fetch_or_discover(
    data_dir: Path,
    stem_core: str,
    dataset_page: str,
    resources: list[dict],
    match: Callable[[str], bool],
) -> Path:
    """(1) local tree; (2) CKAN download; (3) instructions + raise."""
    found = _discover(data_dir, stem_core)
    if found is not None:
        return found
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / f"{stem_core}.csv"
    for res in resources:
        blob = _norm(f"{res.get('name', '')} {res.get('url', '')}")
        if match(blob):
            url = res.get("url")
            if url:
                print(f"  downloading {res.get('name', stem_core)} ...")
                return _download(url, dest)
    raise HydrationError(
        f"\nCould not obtain data matching '{stem_core}'. Manual fetch:\n"
        f"  1. open {dataset_page}\n"
        f"  2. download the CSV resource for that period\n"
        f"  3. save it into {data_dir}/ (any filename containing "
        f"'{stem_core}' works, case-insensitive)\n"
    )


def _read_csv(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep=";", encoding="utf-8", dtype=str, engine="python")


def _to_num(series: pd.Series) -> pd.Series:
    """CCEE-style numeric cleaning: thousands dots dropped, comma decimal."""
    return pd.to_numeric(
        series.astype(str)
        .str.strip()
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False),
        errors="coerce",
    )


# ------------------------------------------------------------------ ONS side
def _ons_match(blob: str) -> bool:
    return "geracaousina" in blob and ".csv" in blob


def load_ons_generation(
    data_dir: str | Path,
    months: list[tuple[int, int]],
    usina: list[str] | None = None,
    tipo: list[str] | None = None,
) -> HydratedSeries:
    """Load, filter and aggregate ONS hourly generation (MW) over `months`."""
    data_dir = Path(data_dir)
    frames: list[pd.DataFrame] = []
    used: list[str] = []
    for yyyy, mm in months:
        stem = f"geracao_usina_2-{yyyy}-{mm:02d}"
        try:
            resources = _ckan_resources(ONS_PACKAGE, ONS_ENDPOINT)
            path = _fetch_or_discover(data_dir, stem, ONS_PAGE, resources, _ons_match)
        except HydrationError:
            found = _discover(data_dir, stem)  # API may lag the partition
            if found is None:
                raise
            path = found
        df = _read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        missing = {"din_instante", "val_geracao"} - set(df.columns)
        if missing:
            raise HydrationError(
                f"ONS file {path.name}: missing column(s) {missing}; found {list(df.columns)}"
            )
        if usina:
            import re

            pat = "|".join(re.escape(u) for u in usina)
            df = df[df["nome_usina"].str.contains(pat, case=False, na=False)]
        if tipo:
            df = df[df["cod_tipo_usina"].astype(str).str.upper().isin([t.upper() for t in tipo])]
        if df.empty:
            raise HydrationError(
                f"No rows after filtering (usina={usina}, tipo={tipo}) in {path.name}"
            )
        frames.append(df[["din_instante", "val_geracao"]])
        used.append(path.name)
        print(f"  ONS {yyyy}-{mm:02d} ({path.name}): {len(df):,} rows after filter")

    big = pd.concat(frames, ignore_index=True)
    big["din_instante"] = pd.to_datetime(big["din_instante"], dayfirst=True)
    big["val_geracao"] = _to_num(big["val_geracao"])
    if big["val_geracao"].isna().any():
        bad = int(big["val_geracao"].isna().sum())
        warnings.warn(f"ONS: {bad} non-numeric val_geracao rows dropped", stacklevel=2)
        big = big.dropna(subset=["val_geracao"])
    s = big.set_index("din_instante")["val_geracao"].sort_index().groupby(level=0).sum()
    idx = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(idx)
    gaps = int(s.isna().sum())
    if gaps:
        warnings.warn(
            f"ONS: {gaps} missing hours forward-filled "
            f"(DST-like gap/repeat pairs are expected pre-2019 only)",
            stacklevel=2,
        )
        s = s.ffill()
    src = (
        f"ONS {'|'.join(usina) if usina else 'ALL'}"
        f"{' tipo=' + '|'.join(tipo) if tipo else ''} [{', '.join(used)}]"
    )
    return HydratedSeries(s.index, s.to_numpy(dtype=float), src)


# ------------------------------------------------------------------ CCEE side
def _ccee_match(blob: str) -> bool:
    return "pld" in blob and "horario" in blob and ".csv" in blob


def load_ccee_pld(data_dir: str | Path, year: int, subm: str | None = None) -> HydratedSeries:
    """Load CCEE hourly PLD (R$/MWh) for `year`. Column roles are matched
    case-insensitively (timestamp / submercado / PLD value) because CCEE
    renamed columns across releases. If the file is long-format and `subm`
    is None, this raises — aggregating prices across submercados is not
    meaningful."""
    data_dir = Path(data_dir)
    stem = f"pld_horario_{year}"
    resources = _ckan_resources(CCEE_PACKAGE, CCEE_ENDPOINT)
    path = _fetch_or_discover(data_dir, stem, CCEE_PAGE, resources, _ccee_match)
    df = _read_csv(path)
    cols = {c.strip().lower(): c for c in df.columns}

    def col_with(*keys: str) -> str | None:
        for lc, orig in cols.items():
            if all(k in lc for k in keys):
                return orig
        return None

    tcol = col_with("instante") or col_with("data") or col_with("date")
    scol = col_with("submercado")
    vcol = col_with("pld") or col_with("preco") or col_with("valor")
    missing = [nm for nm, c in (("timestamp", tcol), ("pld value", vcol)) if not c]
    if missing:
        raise HydrationError(
            f"CCEE file {path.name}: could not identify {missing} column(s); "
            f"found {list(df.columns)}"
        )
    if scol is None:
        if subm:
            warnings.warn(
                f"CCEE file has no submercado column; ignoring filter '{subm}'", stacklevel=2
            )
    elif not subm:
        raise HydrationError("CCEE file contains multiple submercados; pass subm (e.g. 'SE')")
    else:
        df = df[df[scol].astype(str).str.contains(subm, case=False, na=False)]
        if df.empty:
            raise HydrationError(f"Submercado filter '{subm}' matched nothing")
    ts = pd.to_datetime(df[tcol], dayfirst=True)
    val = _to_num(df[vcol])
    bad = int(val.isna().sum())
    if bad:
        warnings.warn(f"CCEE: {bad} non-numeric PLD rows dropped", stacklevel=2)
    s = val.dropna().groupby(ts).sum().sort_index()
    idx = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(idx)
    gaps = int(s.isna().sum())
    if gaps:
        warnings.warn(f"CCEE: {gaps} missing hours forward-filled", stacklevel=2)
        s = s.ffill()
    return HydratedSeries(
        s.index, s.to_numpy(dtype=float), f"CCEE PLD {subm or '(file-wide)'} {year}"
    )


# ------------------------------------------------------------------ helpers
def block_bootstrap(
    history: np.ndarray, n_scen: int, n_hours: int, rng: np.random.Generator
) -> np.ndarray:
    """Contiguous wrap-around block bootstrap: n_scen draws of n_hours
    consecutive hours (wrapping at the end of history). Preserves diurnal
    cycles and autocorrelation — NOT iid hour resampling."""
    n = len(history)
    if n < MIN_HISTORY_HOURS:
        raise HydrationError(
            f"history too short: {n}h < required {MIN_HISTORY_HOURS}h; drop "
            f"more monthly ONS partitions into the data dir"
        )
    out = np.empty((n_scen, n_hours))
    for i in range(n_scen):
        start = int(rng.integers(0, n))
        out[i] = history[(start + np.arange(n_hours)) % n]
    return out


def join_on_time(gen: HydratedSeries, price: HydratedSeries) -> tuple[np.ndarray, np.ndarray]:
    """Intersect both series on their common hourly index; raise if the
    intersection is shorter than the horizon."""
    common = gen.ts.intersection(price.ts)
    if len(common) < MIN_HISTORY_HOURS:
        raise HydrationError(
            f"generation and price histories overlap only {len(common)}h "
            f"(< {MIN_HISTORY_HOURS}h needed); align downloaded periods"
        )
    gi = pd.Series(gen.values, index=gen.ts).reindex(common)
    pi = pd.Series(price.values, index=price.ts).reindex(common)
    return gi.to_numpy(dtype=float), pi.to_numpy(dtype=float)
