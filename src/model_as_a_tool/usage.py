"""One-line usage of a tool from its JSON schema, e.g. compare_windows(series: list, a_start: str|number, ...)."""

from __future__ import annotations

import json
from typing import Any


def _type(spec: dict[str, Any]) -> str:
    opts = [o for o in spec.get("anyOf", [spec]) if o.get("type") != "null"]
    short = {"string": "str", "integer": "int", "array": "list", "object": "dict", "boolean": "bool"}
    return "|".join(dict.fromkeys(short.get(o.get("type", "any"), o.get("type", "any")) for o in opts))


def usage(name: str, schema: dict[str, Any]) -> str:
    """Required arguments first; optional ones show their default."""
    props, required = schema.get("properties", {}), schema.get("required", [])
    args = [f"{k}: {_type(props[k])}" for k in required]
    for k, v in props.items():
        if k not in required:
            default = v.get("default")
            args.append(f"{k}: {_type(v)}" + (f" = {json.dumps(default)}" if default is not None else " (optional)"))
    return f"{name}({', '.join(args)})"
