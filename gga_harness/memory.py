"""Programmatic memory (after PRO-LONG, Fox et al. 2026, 1st paper prize of ARC Prize 2026).

Instead of squeezing the history into the prompt, the harness keeps a *complete, structured* log of the
game and lets the coach write a Python expression (``QUERY:``) to search it; the answer comes back in the
next coach message.  Alongside: a journal of the coach's own notes (NVIDIA's level notes / trim summary),
and cross-game lessons (Tufa's end-of-level reflection, made game-agnostic)."""
from __future__ import annotations

import collections
import json
import os
import statistics
import time
from typing import Any

from .sandbox import eval_expression

QUERY_DOC = """QUERY (optional): one Python expression over the full game log; its value is shown in your next message. Use it to look things up instead of guessing:
  log -> list of every input, oldest first: dict(t, cmd, src, change, active, screen, refused, scene)
         (src: actor/coach/ctl/probe/unstick; change = screen change while it ran, 0..1; screen = coarse screen id)
  notes -> your earlier replies: list of dict(t, SCREEN, SCORE, LEARNED, PLAN, MODE, ACT)
  scores -> list of (t, score text) you read; events -> list of (t, text): scene changes, controller stops
  effect(prefix) -> mean change of inputs whose command starts with prefix; tried(screen) -> commands tried on that screen
  since(t) -> log entries after game time t; count(prefix) -> how often a command was used
Example: QUERY: sorted({e['cmd'][:20]: e['change'] for e in log if e['change'] is not None}.items(), key=lambda kv: -kv[1])[:8]"""


class GameMemory:
    def __init__(self, game_index: int = 0, log_dir: str = ""):
        self.game_index = game_index
        self.log: list[dict] = []
        self.notes: list[dict] = []
        self.scores: list[tuple[float, str]] = []
        self.events: list[tuple[float, str]] = []
        self.query: str = ""
        self.query_result: str = ""
        self.started = time.time()
        self._fh = None
        if log_dir:
            try:
                os.makedirs(log_dir, exist_ok=True)
                self._fh = open(os.path.join(log_dir, f"game_{game_index:02d}.jsonl"), "a", buffering=1)
            except OSError:
                self._fh = None

    # -- writing -------------------------------------------------------------------------------
    def trace(self, kind: str, **kw: Any) -> None:
        if self._fh is not None:
            try:
                self._fh.write(json.dumps({"kind": kind, **kw}, default=str) + "\n")
            except Exception:
                pass

    def add_input(self, t: float, cmd: str, src: str, screen: str | None) -> dict:
        e = {"t": round(t, 2), "cmd": cmd, "src": src, "change": None, "active": 0.0, "screen": screen,
             "refused": "", "scene": False}
        self.log.append(e)
        return e

    def add_note(self, t: float, fields: dict) -> None:
        kept = {k: v[:400] for k, v in fields.items() if k in ("SCREEN", "SCORE", "LEARNED", "PLAN", "MODE", "ACT") and v}
        if kept:
            self.notes.append({"t": round(t, 1), **kept})
        sc = fields.get("SCORE", "").strip()
        if sc and sc != "?":
            self.scores.append((round(t, 1), sc[:24]))

    def event(self, t: float, text: str) -> None:
        self.events.append((round(t, 1), text[:160]))
        self.trace("event", t=t, text=text)

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None

    # -- reading -------------------------------------------------------------------------------
    def recent(self, n: int) -> list[dict]:
        return self.log[-n:]

    def dead_inputs(self, screen: str | None, limit: int = 5) -> list[str]:
        """Inputs that changed nothing on this screen (finished entries only)."""
        if not screen:
            return []
        out = []
        for e in reversed(self.log[-200:]):
            if e["screen"] == screen and e["change"] is not None and e["active"] < 0.004 and e["cmd"] not in out:
                out.append(e["cmd"])
            if len(out) >= limit:
                break
        return out

    def progress_age(self, now: float) -> float:
        """Seconds since the score reading last changed (or since start when never read)."""
        last_val, last_t = None, 0.0
        for t, s in self.scores:
            if s != last_val:
                last_val, last_t = s, t
        return now - last_t

    def journal_text(self, now: float, max_chars: int = 4000, n: int = 8) -> str:
        rows = []
        for f in self.notes[-n:]:
            parts = [f"{k}: {f[k]}" for k in ("SCREEN", "SCORE", "LEARNED", "PLAN", "MODE", "ACT") if f.get(k)]
            rows.append(f"[{max(0.0, now - f['t']):.0f} s ago] " + " | ".join(parts))
        while len(rows) > 1 and sum(len(r) + 1 for r in rows) > max_chars:
            rows.pop(0)
        if not rows:
            return ""
        return ("Your replies so far in this game (oldest first; build on what you established, change it "
                "where the screenshots now contradict it):\n" + "\n".join(rows))

    def env(self) -> dict:
        log = [{k: v for k, v in e.items() if not k.startswith("_")} for e in self.log]

        def effect(prefix: str):
            vals = [e["change"] for e in log if e["change"] is not None and e["cmd"].startswith(prefix)]
            return round(statistics.mean(vals), 4) if vals else None

        def tried(screen: str):
            return sorted({e["cmd"] for e in log if e["screen"] == screen})

        def since(t: float):
            return [e for e in log if e["t"] >= t]

        def count(prefix: str):
            return sum(1 for e in log if e["cmd"].startswith(prefix))
        return {"log": log, "notes": [dict(n) for n in self.notes], "scores": list(self.scores),
                "events": list(self.events), "effect": effect, "tried": tried, "since": since, "count": count,
                "Counter": collections.Counter}

    def run_query(self, expr: str) -> str:
        self.query = expr
        self.query_result = eval_expression(expr, self.env())
        self.trace("query", expr=expr, result=self.query_result)
        return self.query_result


class RunMemory:
    """Lessons that carry over from one game to the next in the same run (general, not game-specific)."""

    def __init__(self, max_lessons: int = 8):
        self.max_lessons = max_lessons
        self.lessons: list[str] = []
        self.games = 0

    def add(self, lesson: str) -> None:
        lesson = " ".join(lesson.split())[:240]
        if not lesson or lesson.lower() in ("none", "-", "n/a"):
            return
        if any(lesson.lower() == l.lower() for l in self.lessons):
            return
        self.lessons.append(lesson)
        del self.lessons[:-self.max_lessons]

    def text(self) -> str:
        if not self.lessons:
            return ""
        return ("Lessons from earlier games in this run (general habits; this game is different, so test before "
                "relying on them):\n" + "\n".join(f"- {l}" for l in self.lessons))
