"""Minimal JSON-schema utilities (no external dependency).

* :func:`validate` - checks the subset of JSON schema used by skill
  ``params_schema``: type (incl. lists of types), enum, const, required,
  properties, additionalProperties false, items, minimum/maximum,
  exclusiveMinimum/Maximum, minLength/maxLength, minItems/maxItems, anyOf.
  Integers given as integral floats (``3.0``) are accepted as integers
  (small open models often emit them); booleans are never numbers.
* :func:`strictify` - produces the schema sent to the API with
  ``strict: true``: every object gets ``additionalProperties: false`` and a
  ``required`` list; constraints the strict grammar does not support
  (numeric / length / complex array constraints) are removed and appended
  to the description instead. The *original* schema is kept for local
  validation (``ActionValidator``), so the constraints are still enforced.
"""
from __future__ import annotations

import copy
from typing import Any

_UNSUPPORTED = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                "minLength", "maxLength", "minItems", "maxItems", "uniqueItems", "pattern")

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool))
    or (isinstance(v, float) and v.is_integer()),
}


def validate(value: Any, schema: dict, path: str = "") -> list[str]:
    """Return a list of human-readable violations (empty == valid)."""
    errs: list[str] = []
    if not isinstance(schema, dict) or not schema:
        return errs
    where = path or "input"
    if "anyOf" in schema:
        if all(validate(value, s, path) for s in schema["anyOf"]):
            errs.append(f"{where}: matches none of anyOf")
        return errs
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_TYPES.get(tt, lambda v: True)(value) for tt in types):
            errs.append(f"{where}: expected {'/'.join(types)}, got {type(value).__name__}")
            return errs
    if "const" in schema and value != schema["const"]:
        errs.append(f"{where}: must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{where}: {value!r} not in {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{where}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{where}: {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errs.append(f"{where}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errs.append(f"{where}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append(f"{where}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errs.append(f"{where}: longer than {schema['maxLength']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append(f"{where}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append(f"{where}: more than {schema['maxItems']} items")
        if isinstance(schema.get("items"), dict):
            for i, v in enumerate(value):
                errs += validate(v, schema["items"], f"{where}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {}) or {}
        for r in schema.get("required", []) or []:
            if r not in value:
                errs.append(f"{where}: missing required '{r}'")
        if schema.get("additionalProperties") is False:
            for k in value:
                if k not in props:
                    errs.append(f"{where}: unexpected property '{k}'")
        for k, v in value.items():
            if k in props:
                errs += validate(v, props[k], f"{where}.{k}" if path else k)
    return errs


def strictify(schema: dict | None) -> dict:
    """Copy of ``schema`` acceptable for ``strict: true`` tool definitions."""
    s = copy.deepcopy(schema) if schema else {}
    if not s:
        s = {"type": "object", "properties": {}}
    _strict_node(s)
    return s


def _strict_node(node: Any) -> None:
    if not isinstance(node, dict):
        return
    notes = []
    for k in _UNSUPPORTED:
        if k in node:
            notes.append(f"{k}={node.pop(k)}")
    if notes:
        d = node.get("description", "")
        node["description"] = (d + " " if d else "") + "(" + ", ".join(notes) + ")"
    t = node.get("type")
    is_obj = t == "object" or (isinstance(t, list) and "object" in t) or "properties" in node
    if is_obj:
        node.setdefault("type", "object")
        node.setdefault("properties", {})
        node["additionalProperties"] = False
        props = node["properties"]
        node["required"] = [r for r in node.get("required", []) if r in props]
        for v in props.values():
            _strict_node(v)
    if isinstance(node.get("items"), dict):
        _strict_node(node["items"])
    for key in ("anyOf", "allOf"):
        for sub in node.get(key, []) or []:
            _strict_node(sub)
    for sub in (node.get("$defs") or {}).values():
        _strict_node(sub)


def coerce_to_schema(value: Any, schema: dict) -> Any:
    """Gentle repair for open-model outputs: integral floats -> int where
    the schema says integer; numeric strings -> numbers. Never invents
    missing fields. Returns a new value."""
    if not isinstance(schema, dict):
        return value
    t = schema.get("type")
    if isinstance(value, dict) and isinstance(schema.get("properties"), dict):
        return {k: coerce_to_schema(v, schema["properties"].get(k, {})) for k, v in value.items()}
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return [coerce_to_schema(v, schema["items"]) for v in value]
    if t == "integer":
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                f = float(value)
                if f.is_integer():
                    return int(f)
            except ValueError:
                pass
    if t == "number" and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    return value
