"""What does each control do?  Learned from the screen, for any game, with or without a player character.

Every input the harness sends (probe, actor, coach, controller, escape) is an experiment. Its effect is the
difference between the screen before it and up to ~1 s after it, beyond what the game does by itself (the
natural change measured while no input is in effect). Effects are classified as

  camera   the whole scene shifts while the HUD stays (scrolling, a camera that follows something)
  object   a local patch moves in a consistent direction (a character, a cursor, a paddle...)
  at_click the screen changes where the mouse clicked (dig, build, select, press a button)
  mouse    something sits where the mouse moved to (a crosshair, a hover highlight)
  screen   most of the screen changes (menu -> game, game over, new level)
  local    something changes in one place that did not move (a counter, a message, a toggle)
  none     nothing beyond the game's own motion (a dead key, a wall bump, the wrong screen)

and counted per input ("key:ArrowLeft", "click", "rclick", "mouse", "drag", "scroll") and per context
("still" screen = a menu-like screen with nothing moving, "live" = the game is running), because the same
key may start a game on a menu and fire in play. The table goes to the coach (CONTROLS LEARNED) and to
controllers (s.controls). Nothing here knows any game.
"""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

try:
    import cv2
except Exception:  # noqa: BLE001
    cv2 = None

DIFF = 24            # grey-level change that counts as changed (0-255)
WINDOW_S = 1.0       # effect window after an input
MIN_WINDOW_S = 0.35
MAX_PENDING = 6


def _gray(view: np.ndarray) -> np.ndarray:
    v = np.asarray(view)
    return (v.mean(axis=2) if v.ndim == 3 else v).astype(np.float32)


def _shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Global translation b relative to a (dx, dy in pixels of the view) and the peak response."""
    if cv2 is None or a.shape != b.shape or min(a.shape) < 16:
        return 0.0, 0.0, 0.0
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a.copy(), b.copy(), win)   # cv2 5.x windows its inputs in place
    return float(dx), float(dy), float(resp)


def _regions(mask: np.ndarray, min_px: int = 3, limit: int = 4):
    if cv2 is None or not mask.any():
        return []
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_px:
            out.append({"x0": int(x), "y0": int(y), "x1": int(x + w), "y1": int(y + h), "n": int(area),
                        "cx": float(cent[i][0]), "cy": float(cent[i][1])})
    out.sort(key=lambda r: -r["n"])
    return out[:limit]


def _moved(before: np.ndarray, after: np.ndarray, regs: list[dict]):
    """Did a patch of `before` reappear elsewhere in `after`? -> (x, y, dx, dy) of the move (view pixels)."""
    if cv2 is None:
        return None
    H, W = before.shape
    best = None
    for r in regs:
        pad = 3                             # a little background around it: a flat-coloured sprite has edges
        x0, y0 = max(0, r["x0"] - pad), max(0, r["y0"] - pad)
        x1, y1 = min(W, r["x1"] + pad), min(H, r["y1"] + pad)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        tpl = before[y0:y1, x0:x1]
        if float(tpl.std()) < 4.0:          # the background (where something arrived), not the thing
            continue
        rad = int(0.35 * max(W, H))
        sx0, sy0 = max(0, x0 - rad), max(0, y0 - rad)
        sx1, sy1 = min(W, x1 + rad), min(H, y1 + rad)
        area = after[sy0:sy1, sx0:sx1]
        if area.shape[0] < tpl.shape[0] or area.shape[1] < tpl.shape[1]:
            continue
        res = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        dx, dy = sx0 + loc[0] - x0, sy0 + loc[1] - y0
        if score > 0.7 and (abs(dx) >= 1 or abs(dy) >= 1) and (best is None or score > best[0]):
            best = (score, (x0 + x1) / 2.0, (y0 + y1) / 2.0, float(dx), float(dy))
    return best[1:] if best else None


def verbs_of(ops: list[dict]) -> list[str]:
    """The inputs a command program used, as table keys (mouse-position-only steps excluded)."""
    vs = []
    for o in ops or []:
        op = o.get("op")
        if op == "tap":
            vs.append(f"key:{o.get('key')}")
        elif op == "hold":
            vs += [f"key:{k}" for k in (o.get("keys") or [])]
            vs += [f"{'click' if b == 'left' else 'rclick'}" for b in (o.get("buttons") or [])]
        elif op == "click":
            vs.append("click" if o.get("b", "left") == "left" else "rclick")
        elif op in ("drag", "scroll"):
            vs.append(op)
        elif op == "move":
            vs.append("mouse")
    seen = []
    for v in vs:
        if v not in seen:
            seen.append(v)
    return seen


def point_of(ops: list[dict]):
    """Last mouse position (0-999 grid) the program used, if any."""
    xy = None
    for o in ops or []:
        if o.get("xy") is not None:
            xy = o.get("xy2") or o["xy"]
    return xy


class EffectLearner:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.prev = self.prev2 = None
        self.prev_t = self.prev2_t = None
        self.pending: deque = deque(maxlen=MAX_PENDING)
        self.natural: deque = deque(maxlen=60)       # changed share per second with no input in effect
        self.last_input_t = -1e9
        self.quiet_since = 0.0
        self.table: dict = {}                         # (ctx, verb) -> stats
        self.camera_v = (0.0, 0.0)                    # whole-scene shift on screen, 0-999 grid units / s
        self.log: list = []

    # -------------------------------------------------------------------------------------------
    def observe(self, view: np.ndarray | None, t: float, held: bool = False) -> list[dict]:
        """Feed one decision-point frame; returns the effects that were judged at this frame."""
        if view is None:
            return []
        g = _gray(view)
        if self.prev is not None and self.prev.shape == g.shape:
            frac = float((np.abs(g - self.prev) > DIFF).mean())
            dt = max(1e-3, t - self.prev_t)
            cdx, cdy, cresp = _shift(self.prev, g)
            H, W = g.shape
            v = (cdx * 1000 / W / dt, cdy * 1000 / H / dt) if (cresp > 0.25 and frac >= 0.02) else (0.0, 0.0)
            self.camera_v = tuple(0.5 * a + 0.5 * c for a, c in zip(self.camera_v, v))
            if frac > 0.003:
                self.quiet_since = t
            if not held and t - self.last_input_t > WINDOW_S + 0.4 and frac < 0.5:
                self.natural.append(frac / dt)
        else:
            self.quiet_since = t
        self.prev2, self.prev2_t = self.prev, self.prev_t
        self.prev, self.prev_t = g, t
        done = []
        for ev in list(self.pending):
            ev["frames"].append((t, g))
            if t - ev["t"] >= WINDOW_S:
                self.pending.remove(ev)
                r = self._judge(ev)
                if r:
                    done.append(r)
        return done

    def on_input(self, t: float, cmd: str, ops: list[dict], view_wh: tuple[int, int] | None = None) -> None:
        """An input was sent at game time t (call before the frame that shows its effect)."""
        verbs = verbs_of(ops)
        if self.pending and self.pending[-1]["cmd"] == cmd:
            self.last_input_t = t        # the same command again (a controller repeating itself): one experiment
            return
        # a new input ends the windows of earlier ones: judge them now if long enough, else drop them
        for ev in list(self.pending):
            self.pending.remove(ev)
            if ev["frames"] and ev["frames"][-1][0] - ev["t"] >= MIN_WINDOW_S:
                r = self._judge(ev)
                if r:
                    self.log.append(r)
        self.last_input_t = t
        if not verbs or self.prev is None:
            return
        ctx = "still" if t - self.quiet_since >= 0.6 else "live"
        pre = None
        if self.prev2 is not None and self.prev2.shape == self.prev.shape and self.prev_t > self.prev2_t:
            pdt = self.prev_t - self.prev2_t
            pdx, pdy, presp = _shift(self.prev2, self.prev)
            pre = {"frac_rate": float((np.abs(self.prev - self.prev2) > DIFF).mean()) / pdt,
                   "v": (pdx / pdt, pdy / pdt) if presp > 0.15 else (0.0, 0.0)}
        prepair = (self.prev2, self.prev, self.prev_t - self.prev2_t) if pre is not None else None
        self.pending.append({"t": t, "cmd": cmd, "verbs": verbs, "xy": point_of(ops), "before": self.prev,
                             "ctx": ctx, "frames": [], "pre": pre, "prepair": prepair})

    # -------------------------------------------------------------------------------------------
    def _judge(self, ev: dict):
        if not ev["frames"]:
            return None
        t1, after = ev["frames"][-1]
        before = ev["before"]
        if before.shape != after.shape:
            return None
        H, W = before.shape
        dt = max(1e-3, t1 - ev["t"])
        nat = float(np.median(self.natural)) * dt if len(self.natural) >= 3 else 0.0
        diff = np.abs(after - before) > DIFF
        frac = float(diff.mean())
        res = {"t": round(ev["t"], 2), "cmd": ev["cmd"][:60], "verbs": ev["verbs"], "ctx": ev["ctx"],
               "frac": round(frac, 4), "natural": round(nat, 4)}
        kind, info = "none", {}
        dx, dy, resp = _shift(before, after)
        mag = (dx * dx + dy * dy) ** 0.5
        if True:
            if resp > 0.15 and mag >= 1.5 and frac >= 0.02:
                # most of the frame moved together: does shifting `before` explain the changed pixels?
                valid = np.zeros_like(diff)
                bx, by = int(abs(dx)) + 2, int(abs(dy)) + 2
                valid[by:H - by, bx:W - bx] = True          # the strip the scroll brought in is unknown
                changed = diff & valid
                best = None
                for sx, sy in ((dx, dy), (float(np.rint(dx)), float(np.rint(dy)))):   # sub-pixel and whole-pixel
                    M = np.float32([[1, 0, sx], [0, 1, sy]])
                    moved = cv2.warpAffine(before, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    u = int((changed & (np.abs(after - moved) > DIFF)).sum())
                    best = u if best is None else min(best, u)
                if changed.sum() >= 0.02 * H * W and best < 0.4 * changed.sum():
                    kind = "camera"
                    info = {"dx": round(dx * 1000 / W, 1), "dy": round(dy * 1000 / H, 1)}
            pre_rate = (ev.get("pre") or {}).get("frac_rate", 0.0)
            if kind == "none" and frac >= 0.1 and frac > 4 * nat + 0.02 and frac > 4 * pre_rate * min(dt, 0.4) + 0.02:
                kind = "screen"           # most of what is on screen changed at once (menu -> game, a new level)
            if kind == "none" and frac > max(0.0015, 1.5 * nat):
                regs = _regions(diff, min_px=max(3, int(0.0004 * H * W)))
                xy = ev["xy"]
                if xy is not None and regs and any("click" in v or v in ("drag", "mouse") for v in ev["verbs"]):
                    px, py = xy[0] * W / 1000.0, xy[1] * H / 1000.0
                    near = [r for r in regs if r["x0"] - 0.06 * W <= px <= r["x1"] + 0.06 * W
                            and r["y0"] - 0.06 * H <= py <= r["y1"] + 0.06 * H]
                    if near:
                        kind = "mouse" if ev["verbs"] == ["mouse"] else "at_click"
                        info = {"x": int(xy[0]), "y": int(xy[1])}
                if kind == "none" and regs:
                    r = regs[0]
                    mv = _moved(before, after, regs[:3]) if any(v.startswith("key:") for v in ev["verbs"]) else None
                    cx, cy = int(r["cx"] * 1000 / W), int(r["cy"] * 1000 / H)
                    if mv is not None:
                        kind = "object"
                        info = {"x": int(mv[0] * 1000 / W), "y": int(mv[1] * 1000 / H),
                                "dx": round(mv[2] * 1000 / W, 1), "dy": round(mv[3] * 1000 / H, 1)}
                    else:
                        kind = "local"
                        info = {"x": cx, "y": cy, "w": int((r["x1"] - r["x0"]) * 1000 / W),
                                "h": int((r["y1"] - r["y0"]) * 1000 / H)}
        pp = ev.get("prepair")
        if pp is not None and kind == "object":
            # the same patch was already moving the same way before the input: the game moved it, not the key
            a0, a1, pdt = pp
            mv0 = _moved(a0, a1, [{"x0": int(info["x"] * W / 1000 - 4), "y0": int(info["y"] * H / 1000 - 4),
                                   "x1": int(info["x"] * W / 1000 + 4), "y1": int(info["y"] * H / 1000 + 4)}])
            if mv0 is not None and pdt > 0:
                ex, ey = mv0[2] * dt / pdt * 1000 / W, mv0[3] * dt / pdt * 1000 / H
                m = (info["dx"] ** 2 + info["dy"] ** 2) ** 0.5
                if m > 0 and ((info["dx"] - ex) ** 2 + (info["dy"] - ey) ** 2) ** 0.5 < 0.45 * m:
                    kind, info = "none", {"continued": "object"}
        if pp is not None and kind in ("at_click", "mouse"):
            a0, a1, pdt = pp
            cx, cy = int(info["x"] * W / 1000), int(info["y"] * H / 1000)
            rx, ry = max(3, int(0.06 * W)), max(3, int(0.06 * H))
            sl = (slice(max(0, cy - ry), cy + ry + 1), slice(max(0, cx - rx), cx + rx + 1))
            now = float(diff[sl].mean())
            before_rate = float((np.abs(a1 - a0) > DIFF)[sl].mean()) / max(pdt, 1e-3)
            if now <= 0 or before_rate * min(dt, 0.4) > 0.5 * now:
                kind, info = "none", {"continued": "near the pointer"}
        pre = ev.get("pre")
        if pre is not None and kind != "none":
            # what was already happening just before the input (an earlier hold, a scroll in progress)
            # explains it: the input itself changed nothing
            if kind == "camera":
                ex, ey = pre["v"][0] * dt, pre["v"][1] * dt
                mx, my = info["dx"] * W / 1000.0, info["dy"] * H / 1000.0
                if (ex * ex + ey * ey) ** 0.5 > 1.0 and ((mx - ex) ** 2 + (my - ey) ** 2) ** 0.5 < 0.35 * (mx * mx + my * my) ** 0.5:
                    kind, info = "none", {"continued": "camera"}
            elif kind in ("screen", "local") and pre["frac_rate"] * min(dt, 0.4) > 0.7 * frac:
                kind, info = "none", {"continued": kind}
        res["kind"] = kind
        res.update(info)
        # one input -> its own row; several in one program -> a row for the combination
        self._count(ev["ctx"], "+".join(ev["verbs"][:3]), kind, info)
        self.log.append(res)
        del self.log[:-200]
        return res

    def _count(self, ctx: str, verb: str, kind: str, info: dict) -> None:
        st = self.table.setdefault((ctx, verb), {"n": 0, "kinds": Counter(), "d": [], "at": []})
        st["n"] += 1
        st["kinds"][kind] += 1
        if "dx" in info:
            st["d"].append((info["dx"], info["dy"]))
            del st["d"][:-12]
        if "x" in info:
            st["at"].append((info["x"], info["y"]))
            del st["at"][:-12]

    # -------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        """{ctx: {verb: {"effect": kind, "share": .., "n": .., "dx":.., "dy":.., "at": (x, y)}}}"""
        out: dict = {}
        for (ctx, verb), st in self.table.items():
            kind, c = st["kinds"].most_common(1)[0]
            e = {"effect": kind, "share": round(c / st["n"], 2), "n": st["n"]}
            if st["d"]:
                e["dx"] = round(float(np.median([d[0] for d in st["d"]])), 1)
                e["dy"] = round(float(np.median([d[1] for d in st["d"]])), 1)
            if st["at"]:
                e["at"] = (int(np.median([a[0] for a in st["at"]])), int(np.median([a[1] for a in st["at"]])))
            out.setdefault(ctx, {})[verb] = e
        for ctx, rows in out.items():
            moved = {v: e for v, e in rows.items() if e["effect"] == "object" and "dx" in e and v.startswith("key:")}
            if len(moved) >= 3:
                ds = np.array([[e["dx"], e["dy"]] for e in moved.values()])
                med = np.median(ds, axis=0)
                spread = np.linalg.norm(ds - med, axis=1)
                if np.all(spread < 0.3 * max(1.0, float(np.linalg.norm(med)))):
                    for v in moved:            # different keys, same motion: something the game moves on its own
                        rows[v] = dict(rows[v], effect="none", note="same motion for every key (game's own drift)")
        return out

    def describe(self, limit: int = 14) -> str:
        s = self.summary()
        if not s:
            return ""
        words = {"camera": "moves the whole scene (camera/scroll)", "object": "moves an object",
                 "at_click": "changes the screen where clicked", "mouse": "something follows the mouse",
                 "screen": "changes the whole screen", "local": "changes something in one place",
                 "none": "no visible effect"}
        lines = []
        for ctx in ("live", "still"):
            for verb, e in sorted(s.get(ctx, {}).items(), key=lambda kv: -kv[1]["n"]):
                d = ""
                if "dx" in e:
                    d = f" by ({e['dx']:+.0f},{e['dy']:+.0f})"
                if "at" in e and e["effect"] in ("object", "local"):
                    d += f" at ({e['at'][0]},{e['at'][1]})"
                lines.append(f"  [{ctx}] {verb.replace('key:', '')}: {words[e['effect']]}{d} "
                             f"({int(round(e['share'] * e['n']))}/{e['n']})")
        lines = lines[:limit]
        return ("CONTROLS LEARNED (effect of each input vs the game's own motion; still = nothing was moving, "
                "live = game running; per 0-999 grid):\n" + "\n".join(lines))
