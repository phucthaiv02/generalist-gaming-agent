"""A compact command language for the model (one line, ~15-25 tokens) and its compiler to GGA actions.

Coordinates are on a 0-999 grid over the screenshot the model saw (the game area when cropped).
Example: ``hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight``
"""
from __future__ import annotations

import re

from .compat import NAMED_KEYS, Action, ToolTable

NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}

COMMANDS_DOC = """Commands (coordinates on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; faint magenta lines mark every 100 units; MS = milliseconds):
  click X Y            left click
  rclick X Y           right click
  clicks X Y N         N fast left clicks on one spot (N up to 40)
  move X Y [MS]        move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2     press at X1 Y1, drag to X2 Y2, release
  scroll X Y DY        mouse wheel at X Y (DY>0 down, DY<0 up)
  tap KEY [N]          press KEY once (or N times)
  hold KEYS [MS]       hold keys together for MS, join keys with + (hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS              do nothing
  clear                clear pre-filled text in a focused input field
  type TEXT            type letters
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.
Chain commands with ";" into a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
A program's timed part runs to its end before you are asked again; a final hold without MS keeps going until your next reply.
In fast action games write short programs (0.3-0.8 s) that end with an open hold; never pad with long waits.
In grid, puzzle and turn-based games one tap is one move and holding a key usually moves once: use tap KEY N."""

_ALIAS = {
    "space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter", "esc": "Escape",
    "escape": "Escape", "tab": "Tab", "shift": "Shift", "shiftleft": "Shift", "lshift": "Shift",
    "ctrl": "Control", "control": "Control", "alt": "Alt", "backspace": "Backspace", "delete": "Delete",
    "del": "Delete", "up": "ArrowUp", "arrowup": "ArrowUp", "uparrow": "ArrowUp", "down": "ArrowDown",
    "arrowdown": "ArrowDown", "downarrow": "ArrowDown", "left": "ArrowLeft", "arrowleft": "ArrowLeft",
    "leftarrow": "ArrowLeft", "right": "ArrowRight", "arrowright": "ArrowRight", "rightarrow": "ArrowRight",
    "pageup": "PageUp", "pagedown": "PageDown", "home": "Home", "end": "End",
    "↑": "ArrowUp", "↓": "ArrowDown", "←": "ArrowLeft", "→": "ArrowRight",
}
_LMB = {"mouse", "lmb", "mouseleft", "leftmouse", "leftclick", "mouse1", "leftbutton", "lclick"}
_RMB = {"rmb", "mouseright", "rightmouse", "rightclick", "mouse2", "rightbutton"}
_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
VERBS = {"click", "lclick", "rclick", "rightclick", "dblclick", "doubleclick", "clicks", "move", "hover", "aim",
         "drag", "swipe", "scroll", "wheel", "tap", "press", "key", "hold", "keys", "wait", "sleep", "idle",
         "clear", "type", "skip", "noop"}


def norm_key(tok: str):
    t = tok.strip().strip("\"'`.,:[]{}()")
    if not t:
        return None
    low = t.lower()
    if low in _ALIAS:
        k = _ALIAS[low]
    elif len(t) == 1:
        k = low if t.isalpha() else t
    elif low in NAMED_LOWER:
        k = NAMED_LOWER[low]
    elif re.fullmatch(r"f\d{1,2}", low):
        k = low.upper()
    elif re.fullmatch(r"key[a-z]", low):
        k = low[3]
    elif re.fullmatch(r"digit\d", low):
        k = low[5]
    else:
        return None
    if NAMED_KEYS and len(k) > 1 and k not in NAMED_KEYS:
        return NAMED_LOWER.get(k.lower())
    return k


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def pick_line(text: str) -> str:
    text = (text or "").replace("`", " ").replace("*", " ")
    m = re.search(r"ACT\s*:\s*([^\n]*)", text)
    if m and m.group(1).strip():
        return m.group(1)
    for line in text.splitlines():
        words = line.replace(";", " ").split()
        if words and words[0].lower().rstrip(":") in VERBS:
            return line
    return text.splitlines()[0] if text.strip() else ""


def parse_program(text: str, max_ops: int = 12) -> list[dict]:
    ops: list[dict] = []
    for part in re.split(r"[;|]", pick_line(text)):
        toks = re.sub(r"[,()=]", " ", part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(":")
        args = toks[1:]
        nums = [float(a) for a in args if _NUM.match(a)]
        words = [a for a in args if not _NUM.match(a)]

        def xy(i=0):
            return (clamp(int(nums[i]), 0, 999), clamp(int(nums[i + 1]), 0, 999))
        try:
            if verb in ("click", "lclick") and len(nums) >= 2:
                ops.append({"op": "click", "xy": xy(), "b": "left"})
            elif verb in ("rclick", "rightclick") and len(nums) >= 2:
                ops.append({"op": "click", "xy": xy(), "b": "right"})
            elif verb in ("dblclick", "doubleclick") and len(nums) >= 2:
                ops.append({"op": "clicks", "xy": xy(), "n": 2})
            elif verb == "clicks" and len(nums) >= 2:
                n = int(nums[2]) if len(nums) >= 3 else 10
                ops.append({"op": "clicks", "xy": xy(), "n": clamp(n, 1, 40)})
            elif verb in ("move", "hover", "aim") and len(nums) >= 2:
                ms = int(nums[2]) if len(nums) >= 3 else 0
                ops.append({"op": "move", "xy": xy(), "ms": clamp(ms, 0, 3000)})
            elif verb in ("drag", "swipe") and len(nums) >= 4:
                ops.append({"op": "drag", "xy": xy(0), "xy2": xy(2)})
            elif verb in ("scroll", "wheel") and len(nums) >= 3:
                dy = int(clamp(int(nums[2]), -2000, 2000))
                if dy:
                    ops.append({"op": "scroll", "xy": xy(0), "dy": dy})
            elif verb in ("tap", "press", "key") and words:
                keys = [k for k in (norm_key(k) for w in words for k in w.split("+")) if k]
                n = clamp(int(nums[0]), 1, 20) if nums else 1
                if len(keys) == 1:
                    ops.append({"op": "tap", "key": keys[0], "n": n})
                elif keys:
                    ops.append({"op": "hold", "keys": keys, "buttons": [], "xy": None, "ms": 120})
            elif verb in ("hold", "keys") or (verb not in VERBS and norm_key(toks[0]) and len(toks[0]) > 1):
                if verb not in ("hold", "keys"):
                    words = [toks[0]] + words
                keys, buttons = [], []
                for w in words:
                    for k in w.split("+"):
                        lk = k.lower().strip()
                        if lk in _LMB:
                            buttons.append("left")
                        elif lk in _RMB:
                            buttons.append("right")
                        else:
                            nk = norm_key(k)
                            if nk and nk not in keys:
                                keys.append(nk)
                pos, ms = None, None
                if len(nums) >= 3:
                    pos, ms = xy(), int(nums[2])
                elif len(nums) == 2:
                    pos = xy()
                elif len(nums) == 1:
                    ms = int(nums[0])
                if keys or buttons:
                    ops.append({"op": "hold", "keys": keys, "buttons": sorted(set(buttons)), "xy": pos,
                                "ms": None if ms is None else clamp(ms, 0, 3000)})
            elif verb in ("wait", "sleep", "idle"):
                ops.append({"op": "wait", "ms": clamp(int(nums[0]) if nums else 300, 0, 3000)})
            elif verb == "clear":
                ops.append({"op": "clear"})
            elif verb == "type":
                sp = part.split(None, 1)
                txt = sp[1].strip().strip("\"'") if len(sp) > 1 else ""
                if txt:
                    ops.append({"op": "type", "text": txt[:30]})
            elif verb in ("skip", "noop"):
                ops.append({"op": "wait", "ms": 300})
        except (ValueError, IndexError):
            continue
        if len(ops) >= max_ops:
            break
    return ops


def fmt_program(ops: list[dict]) -> str:
    out = []
    for o in ops:
        k = o["op"]
        if k == "click":
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == "clicks":
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == "move":
            out.append(f"move {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o["ms"] else ""))
        elif k == "drag":
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
        elif k == "scroll":
            out.append(f"scroll {o['xy'][0]} {o['xy'][1]} {o['dy']}")
        elif k == "clear":
            out.append("clear")
        elif k == "tap":
            out.append(f"tap {o['key']}" + (f" {o['n']}" if o["n"] > 1 else ""))
        elif k == "hold":
            ks = "+".join(o["keys"] + (["Mouse"] if "left" in o["buttons"] else []))
            s = f"hold {ks}"
            if o["xy"]:
                s += f" {o['xy'][0]} {o['xy'][1]}"
            if o["ms"] is not None:
                s += f" {o['ms']}"
            out.append(s)
        elif k == "wait":
            out.append(f"wait {o['ms']}")
        elif k == "type":
            out.append(f"type {o['text']}")
    return "; ".join(out)


def uses_mouse(ops: list[dict]) -> bool:
    return any(o["op"] in ("click", "clicks", "drag") or (o["op"] == "hold" and o.get("buttons")) for o in ops)


class Compiler:
    """ops -> one GGA Action.  Single ops become plain tools; programs become a timed ``sequence``."""

    def __init__(self, W: int, H: int, table: ToolTable, pointer=None, box=None,
                 trail_hold_ms: int = 1600, max_program_ms: int = 5000):
        self.W, self.H, self.t = W, H, table
        self.box = box or (0, 0, W, H)
        px, py = pointer if pointer else (W // 2, H // 2)
        self.px, self.py = int(clamp(px, 0, max(0, W - 1))), int(clamp(py, 0, max(0, H - 1)))
        self.trail_hold_ms, self.max_program_ms = trail_hold_ms, max_program_ms
        self.committed_ms = 0

    def pix(self, xy):
        x0, y0, x1, y1 = self.box
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        rx = int(round(x0 + xy[0] * (bw - 1) / 999))
        ry = int(round(y0 + xy[1] * (bh - 1) / 999))
        return (int(clamp(rx, 0, max(0, self.W - 1))), int(clamp(ry, 0, max(0, self.H - 1))))

    def single(self, o: dict):
        t = self.t
        if o["op"] == "click" and t.has("click"):
            x, y = self.pix(o["xy"])
            p = {"x": x, "y": y}
            if o["b"] != "left":
                if "button" not in t.props("click"):
                    return None
                p["button"] = o["b"]
            self.px, self.py = x, y
            return Action("click", p)
        if o["op"] == "tap" and o["n"] == 1 and t.has("press_key"):
            return Action("press_key", {"key": o["key"]})
        if o["op"] == "move" and not o["ms"] and t.has("move"):
            x, y = self.pix(o["xy"])
            self.px, self.py = x, y
            return Action("move", {"x": x, "y": y})
        if o["op"] == "drag" and t.has("drag"):
            props = t.props("drag")
            (x1, y1), (x2, y2) = self.pix(o["xy"]), self.pix(o["xy2"])
            if not props or {"x1", "y1", "x2", "y2"} <= props:
                self.px, self.py = x2, y2
                return Action("drag", {"x1": x1, "y1": y1, "x2": x2, "y2": y2})
        if o["op"] == "scroll" and t.has("scroll"):
            props, req = t.props("scroll"), t.required("scroll")
            x, y = self.pix(o["xy"])
            p: dict = {}
            if not props or "x" in props:
                p["x"], p["y"] = x, y
            if not props or "delta_y" in props:
                p["delta_y"] = int(o["dy"])
            elif "dy" in props:
                p["dy"] = int(o["dy"])
            if "delta_x" in req:
                p["delta_x"] = 0
            elif "dx" in req:
                p["dx"] = 0
            self.px, self.py = x, y
            return Action("scroll", p)
        return None

    def sequence(self, ops: list[dict]):
        steps: list[dict] = []
        total, open_ms = 0, 0
        cap = max(4, self.t.max_steps) - 1

        def add(keys, buttons, ms, pos=None):
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(clamp(ms, 0, self.t.max_dur))
            steps.append({"keys": list(keys), "buttons": list(buttons), "x": self.px, "y": self.py,
                          "duration_ms": ms})
            total += ms

        for i, o in enumerate(ops):
            if total >= self.max_program_ms or len(steps) >= cap:
                break
            last = i == len(ops) - 1
            k = o["op"]
            if k == "click":
                add([], [], 20, self.pix(o["xy"])); add([], [o["b"]], 50); add([], [], 40)
            elif k == "clicks":
                add([], [], 20, self.pix(o["xy"]))
                for _ in range(o["n"]):
                    add([], ["left"], 30); add([], [], 30)
            elif k == "move":
                add([], [], max(40, o["ms"]), self.pix(o["xy"]))
            elif k == "drag":
                (x1, y1), (x2, y2) = self.pix(o["xy"]), self.pix(o["xy2"])
                add([], [], 30, (x1, y1)); add([], ["left"], 60, (x1, y1))
                for j in range(1, 7):
                    add([], ["left"], 30, (x1 + (x2 - x1) * j // 6, y1 + (y2 - y1) * j // 6))
                add([], ["left"], 60, (x2, y2)); add([], [], 30)
            elif k == "tap":
                for _ in range(o["n"]):
                    add([o["key"]], [], 70); add([], [], 40)
            elif k == "hold":
                ms = o["ms"] if o["ms"] is not None else (self.trail_hold_ms if last else 300)
                if last and o["ms"] is None:
                    open_ms = ms
                add(o["keys"], o["buttons"], ms, self.pix(o["xy"]) if o["xy"] else None)
            elif k == "wait":
                add([], [], o["ms"])
            elif k == "scroll":
                add([], [], 30, self.pix(o["xy"]))
                skey = "PageDown" if o["dy"] >= 0 else "PageUp"
                if not NAMED_KEYS or skey in NAMED_KEYS:
                    add([skey], [], 60); add([], [], 30)
            elif k == "clear":
                add(["Control", "a"], [], 45); add([], [], 20)
                for _ in range(8):
                    add(["Backspace"], [], 25); add([], [], 15)
            elif k == "type":
                for ch in o["text"]:
                    add(["Space" if ch == " " else (ch.lower() if ch.isalpha() else ch)], [], 50); add([], [], 30)
        steps.append({"keys": [], "buttons": [], "x": self.px, "y": self.py, "duration_ms": 0})
        self.committed_ms = max(0, total - open_ms)
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return Action("sequence", {"steps": steps})

    def fallback(self, o: dict):
        a = self.single(o)
        if a is not None:
            return a
        t = self.t
        if o["op"] in ("click", "clicks") and t.has("click"):
            x, y = self.pix(o["xy"])
            self.px, self.py = x, y
            return Action("click", {"x": x, "y": y})
        if o["op"] == "tap" and t.has("press_key"):
            return Action("press_key", {"key": o["key"]})
        if o["op"] == "hold" and o["keys"]:
            props = t.props("hold_keys")
            if "hold_keys" in t.schemas and "keys" in props:
                p = {"keys": o["keys"]}
                for name in ("duration_ms", "ms", "duration"):
                    if name in props:
                        p[name] = o["ms"] if o["ms"] is not None else self.trail_hold_ms
                return Action("hold_keys", p)
            if t.has("press_key"):
                return Action("press_key", {"key": o["keys"][0]})
        if o["op"] == "wait" and t.has("wait"):
            return Action("wait", {"duration_ms": o["ms"]})
        return Action("skip")

    def compile(self, ops: list[dict], use_sequence: bool = True):
        self.committed_ms = 0
        if not ops:
            return Action("skip")
        if len(ops) == 1 or any(o["op"] == "scroll" for o in ops):
            target = next((o for o in ops if o["op"] == "scroll"), ops[0])
            a = self.single(target)
            if a is not None:
                return a
        if use_sequence and self.t.has("sequence"):
            return self.sequence(ops)
        return self.fallback(ops[0])
