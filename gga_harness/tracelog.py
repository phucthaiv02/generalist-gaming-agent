"""Structured run logs for later analysis.

Layout (when ``log_dir`` is set)::

    <log_dir>/
      run.json                     config of the run (API keys removed), versions, start time
      run_summary.json             one line per game, rewritten after every game
      game_00/
        trace.jsonl                every record of the game, one JSON object per line (see KINDS)
        summary.json               totals for the game (written at game end)
        images/                    screenshots exactly as sent to the model, plus sampled raw frames

Every record has ``kind``, ``t`` (game seconds), ``wall`` (seconds since the game started, wall clock) and
``seq`` (order).  Kinds:

    game_start     brief, controls, viewport, tools offered, config preset
    step           every decision point: change measures, mode chosen, action tool, latency estimate, queues
    input          an input program sent: id, source, command line, tool, compiled size and committed time
    input_result   what that program did once it was replaced: screen change, activity, refused, scene change
    llm            one model call: role, model, latency, tokens, finish reason, full prompt text, image files,
                   full reply and reasoning, error, whether the reply was used or dropped (stale / old game)
    coach_apply    the parsed coach fields and what the harness did with them (notes, mode, controller, query)
    controller     start / stop / reject / resume with source code and reasons; every call (line, ms, error)
    query          a QUERY expression and its result
    frame          a sampled raw frame saved to images/
    event          scene changes, trims, unstick, model errors, anything else notable
    game_end       final counters (also in summary.json)
"""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

KINDS = ("game_start", "step", "input", "input_result", "llm", "coach_apply", "controller", "query", "frame",
         "event", "game_end")


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    if dataclasses.is_dataclass(v):
        return _jsonable(dataclasses.asdict(v))
    return str(v)


def config_dict(cfg: Any) -> dict:
    d = _jsonable(dataclasses.asdict(cfg))
    for role in ("actor", "coach"):
        if isinstance(d.get(role), dict) and d[role].get("api_key"):
            d[role]["api_key"] = "***"
    return d


class RunLog:
    """Run-level files; creates one GameLog per game."""

    def __init__(self, log_dir: str, cfg: Any = None):
        self.root = Path(log_dir) if log_dir else None
        self.games: list[dict] = []
        if self.root is None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        info = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(),
                "host": platform.node(), "config": config_dict(cfg) if cfg is not None else None}
        try:
            from . import __version__
            info["harness_version"] = __version__
        except Exception:
            pass
        (self.root / "run.json").write_text(json.dumps(info, indent=2))

    def game(self, index: int, cfg: Any = None) -> "GameLog":
        if self.root is None:
            return GameLog(None)
        d = self.root / f"game_{index:02d}"
        n = 1
        while (d / "trace.jsonl").exists():   # several runs into one folder: never overwrite
            d = self.root / f"game_{index:02d}_{n}"
            n += 1
        return GameLog(d, cfg)

    def add_summary(self, summary: dict) -> None:
        self.games.append(summary)
        if self.root is not None:
            (self.root / "run_summary.json").write_text(json.dumps(self.games, indent=2, default=str))


class GameLog:
    def __init__(self, folder: Path | None, cfg: Any = None):
        self.dir = folder
        self.lock = threading.Lock()
        self.seq = 0
        self.wall0 = time.time()
        self.counts: Counter = Counter()
        self.images = 0
        self.save_images = getattr(cfg, "log_images", "coach") if cfg is not None else "coach"
        self.frame_every_s = float(getattr(cfg, "log_frame_every_s", 2.0) if cfg is not None else 2.0)
        self.log_steps = bool(getattr(cfg, "log_steps", True) if cfg is not None else True)
        self._last_frame_t = -1e9
        self._fh = None
        if folder is not None:
            (folder / "images").mkdir(parents=True, exist_ok=True)
            self._fh = open(folder / "trace.jsonl", "a", buffering=1, encoding="utf-8")

    @property
    def enabled(self) -> bool:
        return self._fh is not None

    def write(self, kind: str, t: float | None = None, **kw: Any) -> None:
        self.counts[kind] += 1
        if self._fh is None:
            return
        if kind == "step" and not self.log_steps:
            return
        with self.lock:
            self.seq += 1
            rec = {"kind": kind, "seq": self.seq, "t": None if t is None else round(float(t), 3),
                   "wall": round(time.time() - self.wall0, 3)}
            rec.update(_jsonable(kw))
            try:
                self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass

    def image(self, img, name: str, quality: int = 80) -> str | None:
        """Save a PIL image under images/; returns the relative path written in the trace."""
        if self._fh is None or img is None:
            return None
        with self.lock:
            self.images += 1
            rel = f"images/{self.images:05d}_{name}.jpg"
        try:
            img.convert("RGB").save(self.dir / rel, format="JPEG", quality=quality)
        except Exception:
            return None
        return rel

    def want_images(self, role: str) -> bool:
        return self.enabled and (self.save_images == "all" or (self.save_images == "coach" and role == "coach"))

    def maybe_frame(self, t: float, frame) -> None:
        if not self.enabled or self.frame_every_s <= 0 or t - self._last_frame_t < self.frame_every_s:
            return
        self._last_frame_t = t
        im = frame.copy()
        im.thumbnail((640, 640))
        rel = self.image(im, f"frame_t{t:07.1f}", quality=70)
        self.write("frame", t, file=rel)

    def close(self, summary: dict | None = None) -> None:
        if self._fh is None:
            return
        if summary is not None:
            try:
                (self.dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2))
            except Exception:
                pass
        with self.lock:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
