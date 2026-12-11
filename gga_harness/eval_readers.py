"""Score readers for the four sample games -- MEASUREMENT ONLY (local_eval), never imported by the agent.

The public `gga` package ships `gga/readers/__init__.py` with `READERS = {}` (the organisers' readers are
withheld), so a local game reports no score. This module puts readers back for the sample games, so that
local_eval's numbers mean the same thing as the leaderboard's: the game's own value, the best over the
episode (gga's OBSERVER_JS keeps it), normalised with games.json by gga itself.

* JavaScript games get a real `gga.state.Reader`: a JS reader appended to the game's own file (the same
  mechanism the organisers use). Its sha256 is taken from the file on disk, because these readers are
  ours and only run locally.
* Cavebots is Go compiled to WebAssembly, so its variables cannot be read from JS. It is measured from
  pixels instead: its battle screen (cave and grass, HUD bar) and its menu / defeat screens (a black
  background) are easy to tell apart. The score is the longest battle in game seconds, which is what
  the game's "Game duration" on the defeat screen shows (run 3: measured 446 s vs shown 7:23 = 443 s,
  with frames 2 s apart).

Nothing here knows how to PLAY a game; it only reads how well it was played.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------------------------------------
# JavaScript readers: game id -> (path under assets/, reader body). The body runs as a function
# returning {state, value}; states: loading, menu, setup, playing, terminal.
# ------------------------------------------------------------------------------------------------
JS_READERS: dict[str, tuple] = {   # game id -> (path, reader body[, ((anchor, replacement), ...)])
    # script.js: global `var score` counts ticks on the line; the game shows Math.floor(score / 10)
    # (games.json reference 781 is in those shown units). g.state is play while a run is on, end after
    # dying (the start screen comes back), undefined before the first Space.
    "off_line": (
        "Racing/off-line/web_build/src/js/script.js",
        "if (typeof g === 'undefined' || !g || typeof player === 'undefined' || !player)"
        " return {state:'loading', value:0};"
        "var st = g.state === play ? 'playing' : (g.state === end ? 'terminal' : 'menu');"
        "return {state:st, value:Math.floor(score / 10)};",
    ),
    # app.js (Phaser, webpack): the dollars are `x.score` of a module-scoped store `var x={score:0};`
    # (HUD: "$ " + mt(x.score); SCOREAWARDED adds the bounty). x.world is set while a game is on and
    # cleared on GAME.ENDED (the menu comes back). The anchor hands the store to the reader.
    "asteroid_capitalist": (
        "Action/asteroid-capitalist/web_build/dist/app.js",
        "var x = globalThis.__ggaAsteroidStore;"
        "if (!x) return {state:'loading', value:0};"
        "return {state: x.world ? 'playing' : 'menu', value: Number(x.score) || 0};",
        (("var x={score:0};", "var x={score:0};globalThis.__ggaAsteroidStore=x;"),),
    ),
    # Blarglike.js (GameMaker HTML5): global.gmlplayer_score = floor * nutrients
    # (gml_Script_scr_update_player_score); the run ends when global.gmlplayer_health reaches 0
    # ("MISSION SUCCESS ... Press 'R'"), and R sets the score back to 0.
    "blarglike": (
        "Adventure/blarglike/web_build/html5game/Blarglike.js",
        "var G = globalThis.global;"
        "if (!G || typeof G !== 'object' || G.gmlplayer_score === undefined) return {state:'loading', value:0};"
        "var v = Number(G.gmlplayer_score); if (!isFinite(v)) v = 0;"
        "return {state: Number(G.gmlplayer_health) === 0 ? 'terminal' : 'playing', value:v};",
    ),
}


def _stub_pause_module() -> None:
    """gga/browser.py imports ``gga.readers.pause`` (the organisers' in-game pause policy) for any game that
    has a reader, and the public dataset does not ship it (Kaggle run 8: ModuleNotFoundError, the game did
    not start). The stub keeps the reader as it is and adds no pause script, so an agent that pauses a game
    here is not stopped the way the official run may stop it -- a small difference, noted in the results."""
    import sys
    import types
    name = "gga.readers.pause"
    try:
        __import__(name)
        return
    except ImportError:
        pass
    mod = types.ModuleType(name)
    mod.without_pause = lambda reader: reader
    mod.pause_input_script = lambda game_id: None
    mod.__doc__ = "stub installed by gga_harness.eval_readers (the real module is not public)"
    sys.modules[name] = mod
    import gga.readers as pkg
    pkg.pause = mod


def install(root: Path) -> list[str]:
    """Register our readers in gga.readers.READERS (game.py looks them up when a Game is created)."""
    from gga import readers as gga_readers
    from gga.state import Hook, Reader, reader_js
    _stub_pause_module()
    done = []
    for gid, spec in JS_READERS.items():
        rel, body = spec[0], spec[1]
        replace = tuple(spec[2]) if len(spec) > 2 else ()
        path = Path(root) / "assets" / rel
        if not path.is_file():
            print(f"[eval-readers] {gid}: {rel} not found, no reader")
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        text = path.read_text(encoding="utf-8", errors="replace")
        missing = [anc for anc, _ in replace if text.count(anc) != 1]
        if missing:
            print(f"[eval-readers] {gid}: anchor not found once in {rel}: {missing}; no reader")
            continue
        gga_readers.READERS[gid] = Reader(game=gid, hooks=(Hook(path=rel, sha256=sha, replace=replace,
                                                                append=reader_js(body)),),
                                          note="local measurement reader (gga_harness.eval_readers)")
        done.append(gid)
    print(f"[eval-readers] JS readers installed: {done}; pixel meters: {sorted(PIXEL_METERS)}")
    return done


# ------------------------------------------------------------------------------------------------
# Pixel meters (games whose state JS cannot read)
# ------------------------------------------------------------------------------------------------
class CavebotsMeter:
    """Longest battle in game seconds. A battle frame has less than half of its pixels black."""
    DARK = 20          # grey level below which a pixel counts as black
    BATTLE_MAX_DARK = 0.5

    def __init__(self):
        self.start: float | None = None
        self.best = 0.0
        self.battles: list[tuple[float, float]] = []
        self.last_t = 0.0

    def update(self, image_bytes: bytes | None, t: float) -> None:
        if not image_bytes:
            return
        import numpy as np
        from PIL import Image
        a = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("L").resize((160, 90)), dtype=np.uint8)
        battle = float((a < self.DARK).mean()) < self.BATTLE_MAX_DARK
        self.last_t = t
        if battle and self.start is None:
            self.start = t
        elif not battle and self.start is not None:
            self._close(t)

    def _close(self, t: float) -> None:
        self.battles.append((round(self.start, 1), round(t, 1)))
        self.best = max(self.best, t - self.start)
        self.start = None

    def value(self) -> float:
        if self.start is not None:          # the episode ended mid-battle: it counts up to the end
            self._close(self.last_t)
        return float(min(600, int(self.best)))

    def details(self) -> dict[str, Any]:
        return {"battles": self.battles[:20], "method": "pixels: battle screen vs black menu/defeat screens"}


PIXEL_METERS = {"cavebots": CavebotsMeter}


def normalize(value: float | None, scoring: dict | None) -> float | None:
    if value is None or not scoring:
        return None
    ref, floor = float(scoring["reference"]), float(scoring.get("floor") or 0.0)
    if ref == floor:
        return None
    lower = str(scoring.get("direction", "maximize")).startswith("min")
    x = (floor - value) / (floor - ref) if lower else (value - floor) / (ref - floor)
    return round(min(1.0, max(0.0, x)), 4)
