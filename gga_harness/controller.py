"""Closed-loop controllers written by the coach.

The actor replies every ~0.3 s (local) to several seconds (hosted API) - too slow for shooters, dodging,
steering or paddle games.  The coach may write ``def control(s)``: plain Python that runs at every
decision point (every 0.2 s) and returns one command line.  This is the real-time analogue of the
ARC-AGI-3 winners' "write code against the board" REPL: the model writes the policy, the harness runs it.
"""
from __future__ import annotations

import collections
import math
import time

import numpy as np

from . import perception as P
from .commands import parse_program
from .sandbox import compile_function, run_limited

CONTROLLER_DOC = """Fast real-time games (shooters, dodging, racing / steering, paddle and ball, runners, flyers): replies come too slowly to react. There, write CODE: a Python controller that runs every 0.2 s between replies and plays from the pixels. control(s) returns one command line (0-999 grid), '' to keep the current input, or 'DONE' to hand back. Return the whole input state every call (hold ArrowLeft+Space; hold w+Mouse 610 340; wait 100 releases everything).
  s.me() -> the player once its motion has followed your movement keys (COLOURS says so), else None
  s.find((r, g, b), tol=30) -> blobs of that colour, largest first; blob.x, blob.y = centre, blob.w, blob.h, blob.n = pixels, blob.rgb, blob.static (unchanged 5 s: HUD, walls)
  s.moving() -> blobs that changed since the last call; s.nearest(blobs, x, y) -> closest blob or None
  s.lead(blob, 0.2) -> predicted (x, y) of a moving blob; s.dist(a, b); s.pixel(x, y) -> (r, g, b)
  s.controls -> what each input was seen to do (see CONTROLS LEARNED), e.g. s.controls['live']['key:ArrowLeft'] == {'effect': 'camera'|'object'|'at_click'|'mouse'|'screen'|'local'|'none', 'dx': .., 'dy': .., 'at': (x, y), 'n': .., 'share': ..}
  s.mem -> dict kept between calls; s.t -> seconds running; math, random
Skip static blobs when looking for enemies or targets. Take colours from COLOURS (approximate: tol 30-60). No imports, no while loops; keep it short. CONTROLLER shows what each query found in the recent calls: fix a colour that finds nothing.
Example:
def control(s):
    p = s.me() or s.nearest(s.find((240, 240, 240)), 500, 500)
    foes = [f for f in s.find((200, 40, 40), tol=50) if not f.static]
    if not p or not foes:
        return 'hold Mouse 500 500'
    f = s.nearest(foes, p.x, p.y)
    return f"hold {'a' if f.x > p.x else 'd'}+Mouse {f.x} {f.y}"
CODE: keep keeps the running controller (and resumes it after a pause); CODE: none stops it; CODE: revert vN brings back earlier version N (see CONTROLLER VERSIONS). While the running controller plays well, answer CODE: keep; send new code only to fix a problem CONTROLLER shows (s.mem carries over to the new code). Judge a version on ~30 s of play and its score readings before replacing it; if a newer version scores worse than an older one, revert to the older one instead of writing a third. The harness also judges each new version after its trial on its best SCORE reading and goes back to the best earlier version when the new one scored lower, so report SCORE accurately. Menus, puzzles, turn-based games where every move costs (moves, battery, turns), idle / clicker and management games: CODE: none, and make the moves yourself in ACT."""


class CtlState:
    """What a controller call gets as ``s``."""

    def __init__(self, cur, prev, mem, t, n, last, tracker: P.Tracker | None = None):
        self._cur, self._prev, self._cache = cur, prev, {}
        self.mem, self.t, self.n, self.last = mem, t, n, last
        self.W = self.H = 1000
        self.seen: dict = {}
        self.controls: dict = {}     # what each input was seen to do: {ctx: {verb: {effect, dx, dy, at, n, share}}}
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None

    def find(self, rgb, tol=P.CTL_TOL, min_n=1):
        key = ("f", tuple(int(v) for v in list(rgb)[:3]), int(tol), int(min_n))
        if key not in self._cache:
            d = np.abs(self._cur - np.array(key[1], dtype=np.int16)).max(-1)
            self._cache[key] = P.blobs(d <= tol, min_n=min_n, img=self._cur, static=self._static)
            if len(self.seen) < 12:
                self.seen[("find", key[1], key[2])] = self._cache[key]
        return list(self._cache[key])

    def moving(self, tol=P.CTL_TOL, min_n=1):
        key = ("m", int(tol), int(min_n))
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                self._cache[key] = P.blobs(P.motion_mask(self._cur, self._prev, tol), min_n=min_n,
                                           img=self._cur, static=self._static)
            if len(self.seen) < 12:
                self.seen[("moving", key[1])] = self._cache[key]
        return list(self._cache[key])

    def me(self):
        if "me" not in self._cache:
            self._cache["me"] = self._tracker.me() if self._tracker is not None else None
            if len(self.seen) < 12:
                b = self._cache["me"]
                self.seen[("me",)] = [b] if b is not None else []
        return self._cache["me"]

    @staticmethod
    def _xy(a):
        return (a.x, a.y) if isinstance(a, P.Blob) else (float(a[0]), float(a[1]))

    def dist(self, a, b):
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x, y=None):
        p = self._xy(x) if y is None else (float(x), float(y))
        blobs = [b for b in (blobs or []) if isinstance(b, P.Blob)]
        return min(blobs, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if blobs else None

    def lead(self, blob, seconds=0.2):
        x, y = self._xy(blob)
        v = self._tracker.velocity(blob) if self._tracker is not None and isinstance(blob, P.Blob) else None
        if not v:
            return (int(x), int(y))
        dt = min(0.45, max(0.0, float(seconds)))
        return (int(min(999, max(0, x + max(-100, min(100, dt * v[0]))))),
                int(min(999, max(0, y + max(-100, min(100, dt * v[1]))))))

    def pixel(self, x, y):
        h, w, _ = self._cur.shape
        px = int(min(w - 1, max(0, x * w / 1000.0)))
        py = int(min(h - 1, max(0, y * h / 1000.0)))
        return tuple(int(v) for v in self._cur[py, px])


def compile_controller(src: str):
    return compile_function(src, "control", {"Point": P.point, "Blob": P.Blob})


class Controller:
    TRACE = 50

    def __init__(self, fn, src: str, t0: float, slow_s: float = 0.12, max_lines: int = 20000):
        self.fn, self.src = fn, src
        self.t0 = self.renewed = t0
        self.slow_s, self.max_lines = slow_s, max_lines
        self.mem: dict = {}
        self.n = self.errors = self.still = 0
        self.last, self.last_t, self.err, self.on, self.stopped = "", -1e9, "", True, ""
        self.trace: collections.deque = collections.deque(maxlen=self.TRACE)
        self.last_seen: dict = {}
        self.last_ms = 0.0

    def call(self, cur, prev, t: float, tracker=None, controls=None):
        """(command line, '') or (None, failure).  '' means keep the current input."""
        s = CtlState(cur, prev, self.mem, t - self.t0, self.n, self.last, tracker)
        s.controls = controls or {}
        t0 = time.perf_counter()
        why = ""
        out = None
        try:
            out = run_limited(self.fn, (s,), self.max_lines)
        except BaseException as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {str(e)[:100]}"
        dt = time.perf_counter() - t0
        self.last_ms = round(dt * 1000, 2)
        self.n += 1
        if not why and dt > self.slow_s:
            why = f"call took {dt * 1000:.0f} ms"
        if not why and out is not None and not isinstance(out, str):
            why = f"returned {type(out).__name__}, not a command line"
        self.last_seen = s.seen
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(("(error)", {q: len(b) for q, b in s.seen.items()}))
            return None, why
        line = ((out or "").strip().splitlines() or [""])[0].strip()
        if line and not line.upper().startswith("DONE") and not parse_program(line):
            self.errors += 1
            self.err = "unreadable command " + repr(line[:60])
            return None, self.err
        self.errors = 0
        self.trace.append((line, {q: len(b) for q, b in s.seen.items()}))
        return line, ""

    def status(self, t: float) -> str:
        head = (f"running for {t - self.t0:.0f} s ({self.n} calls)" if self.on
                else f"paused ({self.stopped}) after {self.n} calls; CODE: keep resumes it")
        out = [head]
        if self.trace:
            hits, total = collections.Counter(), collections.Counter()
            for _, seen in self.trace:
                for q, k in seen.items():
                    total[q] += 1
                    hits[q] += k > 0
            for q in list(total)[:8]:
                name = (f"s.find({q[1]}, tol={q[2]})" if q[0] == "find" else "s.me()" if q[0] == "me"
                        else f"s.moving(tol={q[1]})")
                last = self.last_seen.get(q)
                shown = " ".join(f"{b!r} rgb({b.r},{b.g},{b.b})" for b in last[:4]) if last else "nothing"
                out.append(f"  {name}: found something in {hits[q]} of the last {total[q]} calls; last: {shown}")
            cmds = collections.Counter(c for c, _ in self.trace)
            out.append("  commands sent: " + ", ".join(f"{(c or '(keep)')[:60]} x{k}" for c, k in cmds.most_common(4)))
        if self.err:
            out.append(f"  last error: {self.err}")
        return "\n".join(out)


class _Replay:
    """Stands in for the tracker on a recorded frame: s.me() and static blobs as they were seen then."""

    def __init__(self, view, me, static):
        self.view, self._me, self._static = view, me, static

    def me(self):
        return self._me

    def static_mask(self):
        return self._static

    def velocity(self, blob):
        return None              # recorded frames carry no tracks: s.lead() gives the blob's position

    def __getattr__(self, name):
        # anything else the live tracker offers answers "nothing known" instead of failing the test
        # (run F: a controller using s.lead() was rejected for a missing Tracker.velocity)
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


class Recorder:
    """Frames the game showed (controller view, the player found then, static mask), kept for testing new
    controller code before it plays: a reservoir over the whole game plus the most recent few."""

    def __init__(self, cap: int = 120, every_s: float = 0.5, recent: int = 3, seed: int = 0):
        self.cap, self.every_s = cap, every_s
        self.pool: list = []
        self.recent: collections.deque = collections.deque(maxlen=recent)
        self.seen = 0
        self.last_t = -1e9
        self.rng = np.random.default_rng(seed)

    def add(self, t: float, view: np.ndarray, me=None, static=None) -> None:
        item = (t, view.astype(np.uint8), me, None if static is None else np.packbits(static), view.shape[:2])
        self.recent.append(item)
        if t - self.last_t < self.every_s:
            return
        self.last_t = t
        self.seen += 1
        if len(self.pool) < self.cap:
            self.pool.append(item)
        else:
            j = int(self.rng.integers(0, self.seen))
            if j < self.cap:
                self.pool[j] = item

    def samples(self, n: int = 60) -> list:
        """Up to n frames in time order, spread over the game, the most recent ones always included."""
        pool = sorted(self.pool, key=lambda x: x[0])
        if len(pool) > n:
            idx = np.linspace(0, len(pool) - 1, n).round().astype(int)
            pool = [pool[i] for i in idx]
        have = {id(x) for x in pool}
        return pool + [x for x in self.recent if id(x) not in have]


def _unpack(item):
    t, view, me, packed, shape = item
    static = None
    if packed is not None:
        static = np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape).astype(bool)
    return t, view.astype(np.int16), me, static


def dry_test(fn, src: str, recorder: "Recorder", n: int = 60, cap_s: float = 1.5) -> tuple[str, str]:
    """Run new controller code on recorded frames before it touches the game.
    Returns (reason to reject or '', report for the coach)."""
    items = recorder.samples(n)
    if not items:
        return "", ""
    shadow = Controller(fn, src, items[0][0])
    outs: collections.Counter = collections.Counter()
    hits: collections.Counter = collections.Counter()
    total: collections.Counter = collections.Counter()
    prev, done, t_start = None, 0, time.perf_counter()
    for item in items:
        t, view, me, static = _unpack(item)
        rep = _Replay(view, me, static)
        text, err = shadow.call(view, prev if prev is not None and prev.shape == view.shape else None, t, rep)
        if err:
            return f"{err} (on a frame recorded at t={t:.0f}s)", ""
        outs[text or "(keep)"] += 1
        for q, k in shadow.last_seen.items():
            total[q] += 1
            hits[q] += len(k) > 0
        if text:
            shadow.last = text
        prev, done = view, done + 1
        if time.perf_counter() - t_start > cap_s:
            break
    looks = [q for q in total if q[0] in ("find", "moving")]
    if looks and done >= 10 and all(hits[q] <= 0.05 * total[q] for q in looks) and len(outs) == 1:
        names = ", ".join(f"s.find({q[1]}, tol={q[2]})" if q[0] == "find" else "s.moving()" for q in looks[:4])
        return (f"on {done} recorded frames {names} found nothing in 95% or more of them and the code always "
                f"answered {next(iter(outs))[:50]!r}: pick colours from COLOURS"), ""
    lines = [f"TEST on {done} recorded frames (t={items[0][0]:.0f}-{items[done - 1][0]:.0f}s): "
             + ", ".join(f"{c[:50]} {100 * k // done}%" for c, k in outs.most_common(4))]
    for q in list(total)[:6]:
        name = (f"s.find({q[1]}, tol={q[2]})" if q[0] == "find" else "s.me()" if q[0] == "me" else "s.moving()")
        lines.append(f"  {name}: found something on {100 * hits[q] // max(1, total[q])}% of the frames")
    return "", "\n".join(lines)


def dry_run(fn, src: str, samples, tracker) -> str:
    """Run a freshly compiled controller on recent views before it touches the game; '' when fine."""
    if not samples:
        return ""
    shadow = Controller(fn, src, samples[0][0])
    prev = None
    for t, view in samples:
        text, err = shadow.call(view, prev, t, tracker)
        if err:
            return err
        if text:
            shadow.last = text
        prev = view
    return ""
