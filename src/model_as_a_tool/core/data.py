"""Workspace data access.

Datasets are CSV or Parquet files in the data directory (``MAT_DATA_DIR``,
default ``./data``). The dataset name is the file stem. The first column named
``timestamp``/``time``/``t`` (or else the first column) is the time index; it
may be datetimes or plain numbers (e.g. hours). Every other numeric column is a
series. A series is addressed as ``"<dataset>/<column>"`` (an optional
``ds://`` prefix is accepted), so the agent passes references, never arrays.

Optional sidecar ``<dataset>.meta.json`` adds per-series metadata::

    {"series": {"FT_B": {"unit": "m3/h", "description": "syrup flow",
                         "normal": 0.2, "min": 0.0, "max": 0.5}}}
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TIME_COLUMNS = ("timestamp", "time", "t", "datetime", "date")
SUFFIXES = (".parquet", ".csv")


def data_dir() -> Path:
    return Path(os.environ.get("MAT_DATA_DIR", "data")).resolve()


def user_data_dir() -> Path:
    """Writable store for datasets registered at runtime (the main data dir may be read-only)."""
    default = Path(os.environ.get("MAT_RESULTS_DIR", "results")) / "datasets"
    return Path(os.environ.get("MAT_USER_DATA_DIR", default)).resolve()


def data_dirs() -> list[Path]:
    return [data_dir(), user_data_dir()]


@dataclass(frozen=True)
class SeriesRef:
    dataset: str
    column: str

    @classmethod
    def parse(cls, ref: str) -> "SeriesRef":
        ref = ref.removeprefix("ds://").strip("/")
        if "/" not in ref:
            raise ValueError(f"Series reference must look like 'dataset/column', got {ref!r}")
        dataset, column = ref.split("/", 1)
        return cls(dataset, column)

    def __str__(self) -> str:
        return f"{self.dataset}/{self.column}"


def _dataset_path(name: str) -> Path:
    for d in data_dirs():
        for suffix in SUFFIXES:
            p = d / f"{name}{suffix}"
            if p.exists():
                return p
    raise FileNotFoundError(f"Dataset {name!r} not found (try list_datasets)")


@lru_cache(maxsize=32)
def _load(path: str, mtime: float) -> pd.DataFrame:  # mtime busts the cache on change
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    tcol = next((c for c in df.columns if str(c).lower() in TIME_COLUMNS), df.columns[0])
    t = df[tcol]
    if not pd.api.types.is_numeric_dtype(t):
        t = pd.to_datetime(t, utc=False)
    df = df.drop(columns=[tcol]).set_index(pd.Index(t, name="time")).sort_index()
    return df.select_dtypes(include="number")


def load_dataset(name: str) -> pd.DataFrame:
    p = _dataset_path(name)
    return _load(str(p), p.stat().st_mtime)


def load_meta(name: str) -> dict[str, Any]:
    for d in data_dirs():
        p = d / f"{name}.meta.json"
        if p.exists():
            return json.loads(p.read_text())
    return {}


def series_meta(ref: SeriesRef) -> dict[str, Any]:
    return load_meta(ref.dataset).get("series", {}).get(ref.column, {})


def list_datasets() -> list[dict[str, Any]]:
    out = []
    seen = set()
    for p in sorted(q for d in data_dirs() if d.exists() for q in d.glob("*")):
        if p.suffix not in SUFFIXES or p.stem in seen:
            continue
        seen.add(p.stem)
        df = load_dataset(p.stem)
        meta = load_meta(p.stem)
        out.append(
            {
                "dataset": p.stem,
                "description": meta.get("description"),
                "n_rows": len(df),
                "start": fmt_time(df.index[0]) if len(df) else None,
                "end": fmt_time(df.index[-1]) if len(df) else None,
                "series": list(df.columns),
            }
        )
    return out


def is_datetime_index(idx: pd.Index) -> bool:
    return isinstance(idx, pd.DatetimeIndex)


def given(*times) -> bool:
    """Is any of these times set? (0 is a time; None and "" are not)"""
    return any(t is not None and t != "" for t in times)


def parse_time(value: str | float | None, idx: pd.Index):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = None
    if is_datetime_index(idx):
        # pd.Timestamp(8.0) would silently mean 1970; only "2020" and "20200309" are dates
        if number is not None and not (isinstance(value, str) and value.isdigit() and len(value) in (4, 8)):
            raise ValueError(f"time {value!r} is a number, but this dataset uses timestamps "
                             f"({idx[0]} to {idx[-1]}); pass e.g. {str(idx[0])!r}")
        return pd.Timestamp(value)
    if number is None:
        raise ValueError(f"time {value!r} is not a number, but this dataset's time axis is numeric "
                         f"({idx[0]:g} to {idx[-1]:g})")
    return number


def fmt_time(t) -> str | float:
    if isinstance(t, pd.Timestamp):
        return t.isoformat()
    return round(float(t), 6)


def get_series(ref: str | SeriesRef, start=None, end=None) -> pd.Series:
    ref = SeriesRef.parse(ref) if isinstance(ref, str) else ref
    df = load_dataset(ref.dataset)
    if ref.column not in df.columns:
        raise KeyError(f"Series {ref.column!r} not in dataset {ref.dataset!r}; available: {list(df.columns)}")
    s = df[ref.column]
    t0, t1 = parse_time(start, s.index), parse_time(end, s.index)
    if t0 is not None or t1 is not None:
        s = s.loc[t0:t1]
    s.name = str(ref)
    return s


def get_frame(refs: list[str], start=None, end=None) -> pd.DataFrame:
    """Several series aligned on the time index (inner join of their rows)."""
    return pd.concat([get_series(r, start, end) for r in refs], axis=1).dropna(how="any")


def median_dt(idx: pd.Index) -> float:
    """Median sampling interval in seconds (datetime index) or index units."""
    if len(idx) < 2:
        return float("nan")
    d = np.diff(idx.values)
    if is_datetime_index(idx):
        return float(np.median(d).astype("timedelta64[ns]").astype(np.int64) / 1e9)
    return float(np.median(d))


def resample(s: pd.Series, every: float | None) -> pd.Series:
    """Average into regular buckets of ``every`` seconds (datetime) or index units."""
    if not every:
        return s
    if is_datetime_index(s.index):
        return s.resample(pd.Timedelta(seconds=float(every))).mean()
    key = np.floor(s.index.values.astype(float) / every) * every
    out = s.groupby(key).mean()
    out.index = pd.Index(out.index.astype(float), name="time")
    out.name = s.name
    return out


def future_index(idx: pd.Index, horizon: int) -> pd.Index:
    dt = median_dt(idx)
    if is_datetime_index(idx):
        return pd.DatetimeIndex([idx[-1] + pd.Timedelta(seconds=dt * (k + 1)) for k in range(horizon)])
    return pd.Index(idx[-1] + dt * np.arange(1, horizon + 1))


def downsample(s: pd.Series, max_points: int = 100) -> pd.DataFrame:
    """Bucket-average a series into at most ``max_points`` rows (mean/min/max per bucket)."""
    s = s.dropna()
    if len(s) <= max_points:
        return pd.DataFrame({"time": [fmt_time(t) for t in s.index], "value": s.values})
    buckets = np.array_split(np.arange(len(s)), max_points)
    rows = []
    for b in buckets:
        chunk = s.iloc[b]
        rows.append(
            {
                "time": fmt_time(chunk.index[len(chunk) // 2]),
                "value": float(chunk.mean()),
                "min": float(chunk.min()),
                "max": float(chunk.max()),
            }
        )
    return pd.DataFrame(rows)


# --- runtime registration -------------------------------------------------------------

MAX_IMPORT_BYTES = int(os.environ.get("MAT_MAX_IMPORT_MB", "200")) * 1024 * 1024
_NAME_RE = __import__("re").compile(r"^[A-Za-z0-9_\-]{1,64}$")


def import_dirs() -> list[Path]:
    """Local folders the server may import from (MAT_IMPORT_DIRS, os.pathsep-separated).
    Default: none, so only URLs work unless an operator opts in."""
    raw = os.environ.get("MAT_IMPORT_DIRS", "")
    return [Path(p).resolve() for p in raw.split(os.pathsep) if p]


def _fetch(source: str) -> tuple[bytes, str]:
    if source.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(source, timeout=60) as r:  # noqa: S310 - scheme checked above
            data = r.read(MAX_IMPORT_BYTES + 1)
        suffix = ".parquet" if source.split("?")[0].endswith(".parquet") else ".csv"
    else:
        p = Path(source).expanduser().resolve()
        allowed = import_dirs()
        if not any(p.is_relative_to(d) for d in allowed):
            raise PermissionError(
                f"{p} is outside the allowed import folders {[str(d) for d in allowed] or '(none set)'}; "
                "set MAT_IMPORT_DIRS on the server, or pass an http(s) URL")
        if p.suffix not in SUFFIXES or not p.is_file():
            raise ValueError(f"{p} must be an existing .csv or .parquet file")
        if p.stat().st_size > MAX_IMPORT_BYTES:
            raise ValueError(f"{p} is larger than {MAX_IMPORT_BYTES >> 20} MB")
        data, suffix = p.read_bytes(), p.suffix
    if len(data) > MAX_IMPORT_BYTES:
        raise ValueError(f"source is larger than {MAX_IMPORT_BYTES >> 20} MB")
    return data, suffix


def register_dataset(source: str, name: str, time_column: str | None = None,
                     description: str | None = None, series_meta: dict[str, Any] | None = None,
                     overwrite: bool = False) -> dict[str, Any]:
    """Copy a CSV/Parquet file (allowed local folder or http(s) URL) into the server's store
    as dataset `name`. Returns a summary; the data itself never enters the agent's context."""
    import io

    if not _NAME_RE.match(name):
        raise ValueError("name may only contain letters, digits, '_' and '-' (max 64)")
    try:
        _dataset_path(name)
        exists = True
    except FileNotFoundError:
        exists = False
    if exists and not overwrite:
        raise FileExistsError(f"Dataset {name!r} already exists; choose another name or overwrite=true")
    raw, suffix = _fetch(source)
    df = pd.read_parquet(io.BytesIO(raw)) if suffix == ".parquet" else pd.read_csv(io.BytesIO(raw))
    if time_column:
        if time_column not in df.columns:
            raise KeyError(f"time_column {time_column!r} not in columns {list(df.columns)}")
        df = df[[time_column, *[c for c in df.columns if c != time_column]]].rename(columns={time_column: "time"})
    if df.select_dtypes(include="number").shape[1] < 1 + (pd.api.types.is_numeric_dtype(df.iloc[:, 0])):
        raise ValueError("no numeric series found besides the time column")
    out_dir = user_data_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{name}.parquet"
    df.to_parquet(target, index=False)
    meta = {"description": description, "source": source,
            "series": series_meta or {}}
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=1))
    loaded = load_dataset(name)
    return {"dataset": name, "n_rows": len(loaded), "series": list(loaded.columns),
            "start": fmt_time(loaded.index[0]) if len(loaded) else None,
            "end": fmt_time(loaded.index[-1]) if len(loaded) else None,
            "time_is_datetime": is_datetime_index(loaded.index),
            "dropped_non_numeric_columns": [c for c in df.columns[1:] if c not in loaded.columns]}


def save_derived(name: str, df: pd.DataFrame, description: str,
                 series_meta: dict[str, Any] | None = None) -> str:
    """Store a tool's output (a filled or estimated series) as a dataset in the writable store, so other
    tools can use it by reference ("name/column"). Overwrites an earlier one of the same name."""
    if not _NAME_RE.match(name):
        raise ValueError("save_as may only contain letters, digits, '_' and '-' (max 64)")
    if any((d / f"{name}{s}").exists() for s in SUFFIXES for d in [data_dir()]):
        raise FileExistsError(f"{name!r} is a source dataset; choose another save_as")
    out_dir = user_data_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    df.rename_axis("time").reset_index().to_parquet(out_dir / f"{name}.parquet", index=False)
    (out_dir / f"{name}.meta.json").write_text(json.dumps(
        {"description": description, "derived": True, "series": series_meta or {}}, indent=1))
    return name
