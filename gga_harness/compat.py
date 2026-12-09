"""Thin compatibility layer over the competition's ``gga.protocol``.

The real ``Action`` class is used when the GGA dataset is importable; otherwise (unit tests, the mock
environment) a minimal stand-in with the same constructor is used.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

try:  # pragma: no cover - exercised only with the competition dataset on the path
    from gga.protocol import Action  # type: ignore
    HAVE_GGA = True
except Exception:  # pragma: no cover - fallback for tests / offline development
    HAVE_GGA = False

    @dataclasses.dataclass
    class Action:  # type: ignore[no-redef]
        tool: str
        params: dict = dataclasses.field(default_factory=dict)

        def __init__(self, tool: str, params: dict | None = None):
            self.tool = tool
            self.params = dict(params or {})

try:  # pragma: no cover
    from gga.protocol import NAMED_KEYS as _NK  # type: ignore
    NAMED_KEYS = {str(k) for k in _NK}
except Exception:  # pragma: no cover
    NAMED_KEYS = set()


def as_dict(obj: Any) -> dict:
    """Best-effort conversion of pydantic models / dataclasses / plain objects to a dict."""
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:
            pass
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    return dict(getattr(obj, "__dict__", {}) or {})


def obs_get(obs: Any, name: str, default: Any = None) -> Any:
    if isinstance(obs, dict):
        return obs.get(name, default)
    return getattr(obs, name, default)


def jpeg_bytes(item: Any) -> bytes | None:
    """Extract JPEG bytes from an element of ``obs.frames`` / ``obs.history`` (bytes, tuple or object)."""
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ("image", "jpeg", "data"):
        v = item.get(name) if isinstance(item, dict) else getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def refusal_text(last: Any) -> str:
    """Error text if the previous reply was refused by the harness, else ''."""
    if last is None:
        return ""
    d = as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r"refus|invalid|error", s, re.I) else ""
    if d.get("ok", True) is False or d.get("error") or d.get("reason"):
        return str(d.get("error") or d.get("reason") or "refused")[:160]
    return ""


def was_restarted(last: Any) -> bool:
    d = as_dict(last)
    for item in d.get("dropped") or []:
        if as_dict(item).get("code") in ("reload", "relaunch"):
            return True
    return False


class ToolTable:
    """The JSON schemas of the tools offered this game, read at runtime so actions respect their bounds."""

    def __init__(self, tools: Any):
        self.schemas: dict[str, dict] = {}
        for t in tools or []:
            d = as_dict(t)
            name = d.get("name") or getattr(t, "name", None)
            schema = (d.get("parameters") or d.get("input_schema") or d.get("schema")
                      or d.get("params") or {})
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        seq = self.schemas.get("sequence", {})
        steps = (seq.get("properties") or {}).get("steps") or {}
        items = steps.get("items") or {}
        self.step_fields = set((items.get("properties") or {}).keys())
        self.max_steps = int(steps.get("maxItems") or 200)
        dur = (items.get("properties") or {}).get("duration_ms") or {}
        self.max_dur = int(dur.get("maximum") or 10000)

    def has(self, name: str) -> bool:
        return (not self.schemas) or name in self.schemas

    def props(self, name: str) -> set:
        return set(((self.schemas.get(name) or {}).get("properties") or {}).keys())

    def required(self, name: str) -> set:
        return set((self.schemas.get(name) or {}).get("required") or ())
