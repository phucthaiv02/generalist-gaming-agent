"""A tiny real-time stand-in for the GGA harness, for offline testing of the agent's plumbing.

It mimics the documented protocol (JPEG frames, 20 fps, a decision point every 4 frames, replies taking
effect at the next decision point, ``sequence`` programs running while the agent thinks, ``skip`` letting
them play on).  The game itself is a throwaway test fixture: a title screen, then a square moved by the
arrow keys that collects coins.  It is NOT one of the competition games and the agent has no code for it.
"""
from __future__ import annotations

import io
import random
import time
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

FPS = 20
DECISION_FRAMES = 4

TOOLS = [
    {"name": "click", "parameters": {"type": "object", "properties": {"x": {}, "y": {}, "button": {}}}},
    {"name": "move", "parameters": {"type": "object", "properties": {"x": {}, "y": {}}}},
    {"name": "press_key", "parameters": {"type": "object", "properties": {"key": {}}}},
    {"name": "hold_keys", "parameters": {"type": "object", "properties": {"keys": {}, "duration_ms": {}}}},
    {"name": "skip", "parameters": {"type": "object", "properties": {}}},
    {"name": "wait", "parameters": {"type": "object", "properties": {"duration_ms": {}}}},
    {"name": "sequence", "parameters": {"type": "object", "properties": {"steps": {
        "type": "array", "maxItems": 200, "items": {"type": "object", "properties": {
            "keys": {}, "buttons": {}, "x": {}, "y": {}, "duration_ms": {"maximum": 10000}}}}}}},
]


@dataclass
class Obs:
    image: bytes
    elapsed_s: float
    info: dict
    frames: list = field(default_factory=list)
    history: list = field(default_factory=list)
    last_action: dict = field(default_factory=dict)


class CoinGame:
    W, H = 800, 600
    BOX = (80, 100, 720, 500)   # game canvas inside a flat page

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.started = False
        self.px, self.py = 400.0, 300.0
        self.score = 0
        self.coin = self._coin()

    def _coin(self):
        x0, y0, x1, y1 = self.BOX
        return (self.rng.randint(x0 + 20, x1 - 20), self.rng.randint(y0 + 20, y1 - 20))

    def tick(self, keys: set, clicks: list):
        if not self.started:
            if "Enter" in keys or "Space" in keys or clicks:
                self.started = True
            return
        sp = 9.0
        self.px += sp * (("ArrowRight" in keys or "d" in keys) - ("ArrowLeft" in keys or "a" in keys))
        self.py += sp * (("ArrowDown" in keys or "s" in keys) - ("ArrowUp" in keys or "w" in keys))
        x0, y0, x1, y1 = self.BOX
        self.px = min(x1 - 12, max(x0 + 12, self.px))
        self.py = min(y1 - 12, max(y0 + 12, self.py))
        if abs(self.px - self.coin[0]) < 22 and abs(self.py - self.coin[1]) < 22:
            self.score += 1
            self.coin = self._coin()

    def render(self) -> bytes:
        im = Image.new("RGB", (self.W, self.H), (30, 30, 36))
        d = ImageDraw.Draw(im)
        d.rectangle(self.BOX, fill=(20, 70, 40))
        if not self.started:
            d.text((330, 280), "PRESS ENTER TO START", fill=(255, 255, 255))
        else:
            cx, cy = self.coin
            d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=(250, 210, 40))
            d.rectangle([self.px - 12, self.py - 12, self.px + 12, self.py + 12], fill=(80, 160, 255))
            d.text((90, 105), f"SCORE {self.score}", fill=(255, 255, 255))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        return buf.getvalue()


class Runner:
    """Runs one agent on one game in (scaled) real time."""

    def __init__(self, agent, game: CoinGame, seconds: float = 20.0, realtime: bool = True):
        self.agent, self.game, self.seconds, self.realtime = agent, game, seconds, realtime
        self.program: list[dict] = []   # remaining steps: {keys, buttons, x, y, left_ms}
        self.frame_i = 0
        self.actions: list[str] = []
        self.refused = 0

    def _apply(self, action) -> dict:
        tool, p = action.tool, dict(action.params or {})
        if tool == "skip":
            return {"ok": True}
        if tool == "sequence":
            steps = p.get("steps") or []
            if not isinstance(steps, list) or len(steps) > 200:
                self.refused += 1
                return {"ok": False, "error": "bad sequence"}
            self.program = [dict(keys=set(s.get("keys") or []), buttons=list(s.get("buttons") or []),
                                 left_ms=int(s.get("duration_ms") or 0)) for s in steps]
        elif tool == "press_key":
            self.program = [dict(keys={p.get("key")}, buttons=[], left_ms=100)]
        elif tool == "hold_keys":
            self.program = [dict(keys=set(p.get("keys") or []), buttons=[], left_ms=int(p.get("duration_ms") or 500))]
        elif tool == "click":
            self.program = [dict(keys=set(), buttons=["left"], left_ms=60)]
        elif tool in ("move", "wait"):
            self.program = [dict(keys=set(), buttons=[], left_ms=int(p.get("duration_ms") or 0))]
        else:
            self.refused += 1
            return {"ok": False, "error": f"unknown tool {tool}"}
        self.actions.append(tool)
        return {"ok": True}

    def _frame(self):
        keys, clicks = set(), []
        while self.program and self.program[0]["left_ms"] <= 0 and len(self.program) > 1:
            self.program.pop(0)
        if self.program:
            st = self.program[0]
            keys = st["keys"]
            clicks = st["buttons"]
            st["left_ms"] -= 1000 // FPS
            if st["left_ms"] <= 0 and len(self.program) == 1 and not st["keys"] and not st["buttons"]:
                self.program = []
        self.game.tick(keys, clicks)
        self.frame_i += 1

    def run(self) -> int:
        info = {"description": "Collect the yellow coins with the blue square.",
                "controls": "Arrow keys move. Enter starts.", "width": CoinGame.W, "height": CoinGame.H}
        receipt: dict = {}
        wall0 = time.time()
        total_frames = int(self.seconds * FPS)
        while self.frame_i < total_frames:
            el = self.frame_i / FPS
            obs = Obs(image=self.game.render(), elapsed_s=el,
                      info=dict(info, remaining_s=self.seconds - el), last_action=receipt)
            t0 = time.time()
            action = self.agent.step(obs, TOOLS)
            dt = time.time() - t0
            # the reply lands at the first decision point after it arrives
            n_dec = max(1, int(dt * FPS / DECISION_FRAMES) + 1)
            for _ in range(n_dec * DECISION_FRAMES - 1):
                self._frame()
            receipt = self._apply(action)
            self._frame()
            if self.realtime:
                lag = self.frame_i / FPS - (time.time() - wall0)
                if lag > 0:
                    time.sleep(lag)
        return self.game.score


class ScrollGame(CoinGame):
    """No player sprite moves: the arrow keys scroll a textured world under a fixed marker, with a static HUD."""

    def __init__(self, seed=0):
        super().__init__(seed)
        rng = random.Random(seed)
        self.tiles = [[(rng.randrange(40, 220), rng.randrange(40, 220), rng.randrange(40, 220)) for _ in range(60)]
                      for _ in range(40)]
        self.cam = [0.0, 0.0]
        self.started = True

    def tick(self, keys, clicks):
        v = 6.0
        if "ArrowLeft" in keys:
            self.cam[0] -= v
        if "ArrowRight" in keys:
            self.cam[0] += v
        if "ArrowUp" in keys:
            self.cam[1] -= v
        if "ArrowDown" in keys:
            self.cam[1] += v

    def render(self):
        im = Image.new("RGB", (self.W, self.H), (0, 0, 0))
        d = ImageDraw.Draw(im)
        s = 40
        ox, oy = int(self.cam[0]) % s, int(self.cam[1]) % s
        bx, by = int(self.cam[0]) // s, int(self.cam[1]) // s
        for j in range(self.H // s + 2):
            for i in range(self.W // s + 2):
                c = self.tiles[(by + j) % 40][(bx + i) % 60]
                d.rectangle((i * s - ox, j * s - oy, i * s - ox + s - 1, j * s - oy + s - 1), fill=c)
        d.rectangle((self.W // 2 - 10, self.H // 2 - 10, self.W // 2 + 10, self.H // 2 + 10), outline=(255, 255, 255), width=3)
        d.rectangle((0, 0, 220, 40), fill=(20, 20, 20))
        d.text((10, 10), "HUD 123", fill=(255, 255, 255))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
