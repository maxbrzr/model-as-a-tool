"""Result store and output shaping.

Heavy outputs (full forecast arrays, anomaly scores) stay server-side under a
result id; tools return a compact summary plus that id. This keeps the agent's
context small and lets later tools chain on earlier results by reference.
Each result is persisted as JSON with provenance (tool, inputs, model, time).
"""

from __future__ import annotations

import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__

MAX_LIST = 25  # longest list we hand back to the LLM


def results_dir() -> Path:
    p = Path(os.environ.get("MAT_RESULTS_DIR", "results")).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


_memory: dict[str, dict[str, Any]] = {}


def save_result(kind: str, payload: dict[str, Any], provenance: dict[str, Any]) -> str:
    rid = f"{kind}_{uuid.uuid4().hex[:8]}"
    record = {
        "id": rid,
        "kind": kind,
        "created": datetime.now(timezone.utc).isoformat(),
        "tool_version": __version__,
        "provenance": provenance,
        "payload": payload,
    }
    _memory[rid] = record
    (results_dir() / f"{rid}.json").write_text(json.dumps(to_jsonable(record)))
    return rid


def load_result(rid: str) -> dict[str, Any]:
    if rid in _memory:
        return _memory[rid]
    p = results_dir() / f"{rid}.json"
    if not p.exists():
        raise KeyError(f"No result with id {rid!r}")
    record = json.loads(p.read_text())
    _memory[rid] = record
    return record


def _round(x: float, sig: int = 5) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


def to_jsonable(obj: Any, sig: int | None = None) -> Any:
    """Convert numpy/pandas objects to JSON types; optionally round floats."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v, sig) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist(), sig)
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"), sig)
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.tolist(), sig)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return _round(f, sig) if sig else (f if math.isfinite(f) else None)
    return obj


def compact(obj: Any, sig: int = 4) -> Any:
    """Shape a tool output for the LLM: rounded floats, truncated long lists."""
    obj = to_jsonable(obj, sig)

    def trim(o):
        if isinstance(o, dict):
            return {k: trim(v) for k, v in o.items()}
        if isinstance(o, list):
            if len(o) > MAX_LIST:
                return [trim(v) for v in o[:MAX_LIST]] + [f"... {len(o) - MAX_LIST} more (truncated)"]
            return [trim(v) for v in o]
        return o

    return trim(obj)
