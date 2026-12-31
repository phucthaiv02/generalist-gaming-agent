"""Local evaluation on the mounted games with the GGA harness itself (``gga.game.Game``), no Kaggle scoring
server (no ``kaggle_evaluation`` import, no inference server, no gateway).

Conditions follow the published rules and the gateway's documented behaviour:
* every game for its own episode length (10 min), one after another, with ONE agent instance;
* the game runs in real time; ``handle_tool`` returns once the reply has taken effect at its grid point;
* a decision slower than 90 s ends that game (it keeps its best score so far);
* each game gets its own seed (``GGA_SEED``) and a wall-clock slice of episode length + 240 s;
* score = ``game.get_score()`` after ``game.stop()``, clamped to [0, 1] -- BUT the participant harness reports no
  score locally ("Local runs report no score": the score readers live only in Kaggle's scoring container), so it
  is normally None here and is reported as unavailable, never as 0.  As a rough proxy the summary also keeps the
  score the agent's coach read off the screen (``coach_score_readings``); only Submit gives the real score.

Proxy score (``proxy_score``): the best number the coach read, normalised with the reference / floor that
``games.json`` publishes for the game -- the same formula as the competition's, but fed by the coach's reading
instead of the game's own state, so it is only an estimate (the coach may misread, or read another number).
It is a MEASUREMENT for this script only: the agent never sees games.json, and the four sample games are a
check that the general loop works, not a target to tune for (the hidden games are different).
``repeats`` plays every game several times with different seeds, because one run per game is very noisy.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import traceback
import zlib
from pathlib import Path
from typing import Any

DECISION_LIMIT_S = 90
SLACK_S = 240
SEED_SALT = "gga-local-eval"


def find_root() -> Path:
    env = os.environ.get("GGA_ROOT")
    if env and (Path(env) / "gga" / "protocol.py").is_file():
        return Path(env)
    for base in (Path("/kaggle/input"), Path.cwd()):
        if base.is_dir():
            roots = sorted({p.parent for p in base.rglob("games.json") if (p.parent / "gga" / "protocol.py").is_file()})
            if roots:
                return roots[0]
    raise FileNotFoundError("GGA harness not found: set GGA_ROOT to the folder holding gga/ and games.json")


def _import_gga(root: Path):
    s = str(root)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    from gga.game import Game
    from gga.spec import load_games
    return Game, load_games


def _order(ids) -> list[str]:
    return sorted(ids, key=lambda g: hashlib.sha256(f"order:{g}".encode()).hexdigest())


def _seed(gid: str, rep: int = 0) -> int:
    tag = f"{SEED_SALT}:{gid}" + (f":{rep}" if rep else "")
    return zlib.crc32(tag.encode()) & 0xFFFFFFFF


def _clamp(raw):
    """Score clamped to [0, 1]; None when the harness reported none (local runs)."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    return min(1.0, max(0.0, float(raw)))


def _find_key(d: Any, key: str):
    if isinstance(d, dict):
        if key in d and not isinstance(d[key], (dict, list)):
            return d[key]
        for v in d.values():
            got = _find_key(v, key)
            if got is not None:
                return got
    elif isinstance(d, list):
        for v in d:
            got = _find_key(v, key)
            if got is not None:
                return got
    return None


# Published references of the four sample games (games.json, read on Kaggle), used only when the file's
# fields cannot be found under any of the names tried below. Measurement only: the agent never sees these.
SAMPLE_REFERENCES = {
    "asteroid_capitalist": {"reference": 5760.0, "floor": 0.0, "direction": "maximize", "metric": "dollars"},
    "blarglike": {"reference": 902.0, "floor": 1.0, "direction": "maximize", "metric": "score"},
    "cavebots": {"reference": 600.0, "floor": 0.0, "direction": "maximize", "metric": "survival_seconds"},
    "off_line": {"reference": 781.0, "floor": 0.0, "direction": "maximize", "metric": "score"},
}


def _flat(d: Any, prefix: str = "") -> dict:
    out: dict = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}{k}.".lower()))
    elif not isinstance(d, list):
        out[prefix[:-1]] = d
    return out


def _entry_of(raw: Any, gid: str):
    if isinstance(raw, dict):
        if isinstance(raw.get(gid), dict):
            return raw[gid]
        for v in raw.values():
            got = _entry_of(v, gid)
            if got is not None:
                return got
    elif isinstance(raw, list):
        for x in raw:
            if isinstance(x, dict) and gid in (x.get("id"), x.get("game_id"), x.get("slug"), x.get("name")):
                return x
            got = _entry_of(x, gid)
            if got is not None:
                return got
    return None


def scoring_of(raw: Any, gid: str) -> dict | None:
    """reference / floor / direction of a game from games.json, whatever names and nesting it uses."""
    entry = _entry_of(raw, gid)
    flat = _flat(entry) if entry is not None else {}
    num = {k: float(v) for k, v in flat.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    leaf = lambda k: k.rsplit(".", 1)[-1]
    ref = next((v for k, v in num.items() if "ref" in leaf(k) or "human" in leaf(k) or "target" in leaf(k)), None)
    if ref is not None:
        floors = [v for k, v in num.items() if any(w in leaf(k) for w in ("floor", "idle", "baseline", "random"))]
        dirs = [str(v).lower() for k, v in flat.items() if any(w in leaf(k) for w in ("direction", "goal", "order"))]
        lower = any(d.startswith("min") or "lower" in d for d in dirs) or any(
            leaf(k) in ("higher_is_better", "maximize") and v is False for k, v in flat.items())
        return {"reference": ref, "floor": max(floors) if floors else 0.0,
                "direction": "minimize" if lower else "maximize",
                "metric": next((v for k, v in flat.items() if leaf(k) in ("metric", "field", "key", "unit")), None),
                "source": "games.json"}
    if gid in SAMPLE_REFERENCES:
        return dict(SAMPLE_REFERENCES[gid], source="built-in sample table")
    return None


def proxy_score(readings: list, scoring: dict | None) -> tuple[float | None, float | None]:
    """(best value read, normalised estimate) from the coach's SCORE readings."""
    try:
        from .strategy import score_value
    except ImportError:                     # an older harness without strategy.py
        import re
        def score_value(text):
            m = re.search(r"\d[\d,]*(?:\.\d+)?", str(text or ""))
            return float(m.group(0).replace(",", "")) if m and not str(text).strip().startswith("?") else None
    vals = [v for v in (score_value(s) for _, s in readings or []) if v is not None]
    if not vals:
        return None, None
    lower = bool(scoring) and scoring["direction"].startswith("min")
    best = min(vals) if lower else max(vals)
    if not scoring or scoring["reference"] == scoring["floor"]:
        return best, None
    norm = (best - scoring["floor"]) / (scoring["reference"] - scoring["floor"])
    return best, round(min(1.0, max(0.0, norm)), 4)


def _jsonable(params: Any) -> dict:
    """The params the harness will accept: a JSON object with string keys (else skip)."""
    if not isinstance(params, dict):
        raise TypeError("Action.params must be a dict")
    return json.loads(json.dumps(params))


def _play_episode(agent: Any, Game, gid: str, mins: float, slice_s: float, r: dict, meter=None) -> None:
    """One episode with the gga harness exactly as the evaluation runs it; fills r in place."""
    os.environ["GGA_SEED"] = str(r["seed"])
    os.environ.pop("GGA_BASELINE_SEED", None)
    game = Game(gid)
    t0 = time.monotonic()
    try:
        game.initialize({"minutes": mins, "wall_s": slice_s})
        tools = game.tools()
        while not game.is_terminal():
            if time.monotonic() - t0 >= slice_s:
                print(f"[local-eval][{gid}] wall-clock slice reached")
                break
            try:
                obs = game.get_observation()
            except RuntimeError:
                if game.is_terminal():
                    break
                raise
            if game.is_terminal():
                break
            if meter is not None:
                try:
                    from .compat import jpeg_bytes, obs_get
                    meter.update(jpeg_bytes(obs_get(obs, "image", None)), float(obs_get(obs, "elapsed_s", 0.0) or 0.0))
                except Exception as exc:  # noqa: BLE001
                    if r["steps"] < 3:
                        print(f"[local-eval][{gid}] meter error: {exc!r}")
            d0 = time.monotonic()
            try:
                action = agent.step(obs, tools)
                tool, params = str(action.tool), _jsonable(action.params)
            except Exception as exc:  # an agent exception plays skip
                r["agent_exceptions"] += 1
                print(f"[local-eval][{gid}] agent error: {exc!r}")
                tool, params = "skip", {}
            dt = time.monotonic() - d0
            r["decision_s_max"] = max(r["decision_s_max"], dt)
            r["decision_s_sum"] += dt
            if dt > DECISION_LIMIT_S:
                r["agent_error"] = f"decision took {dt:.0f}s > {DECISION_LIMIT_S}s"
                print(f"[local-eval][{gid}] {r['agent_error']}: the game ends here")
                break
            res = game.handle_tool(tool, params) or {}
            r["steps"] += 1
            if not res.get("ok", False):
                err = res.get("error")
                if err != "episode is stopped" and not str(err).startswith("the episode deadline ("):
                    r["action_errors"] += 1
                    if r["action_errors"] <= 3:
                        print(f"[local-eval][{gid}] action refused at step {r['steps']}: {err}")
            if res.get("dropped"):
                r["dropped"] += 1
        if getattr(game, "driver_error", None):
            raise RuntimeError(f"the game failed: {game.driver_error}")
        r["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        r["status"] = f"error: {exc}"
        print(f"[local-eval][{gid}] episode error:\n{traceback.format_exc()}")
    finally:
        try:
            r["game_elapsed_s"] = getattr(game, "elapsed_s", None)
        except Exception:
            pass
        try:
            game.stop()
        except Exception as exc:  # noqa: BLE001
            print(f"[local-eval][{gid}] stop() failed: {exc!r}")
        try:
            r["score"] = game.get_score()
        except Exception as exc:  # noqa: BLE001
            print(f"[local-eval][{gid}] score read failed: {exc!r}")
        reading = getattr(game, "reading", None)
        if isinstance(reading, dict):
            r["state"] = reading.get("state")
            r["reader_value"] = reading.get("value")
            r["reader_best"] = reading.get("best_value")


def evaluate(agent: Any, game_ids: list[str] | None = None, minutes: float | None = None,
             out_path: str | Path = "/kaggle/working/local_eval.json", repeats: int = 1) -> dict:
    root = find_root()
    Game, load_games = _import_gga(root)
    games = load_games()
    meters: dict = {}
    if os.environ.get("GGA_EVAL_READERS", "1") != "0":
        try:
            from .eval_readers import PIXEL_METERS, install
            install(root)
            meters = PIXEL_METERS
        except Exception as exc:  # noqa: BLE001
            print(f"[local-eval] score readers not installed: {exc!r}")
    try:
        raw = json.loads((root / "games.json").read_text())
    except Exception:  # noqa: BLE001
        raw = {}
    ids = game_ids or _order(games)
    plan = [(gid, rep) for rep in range(max(1, int(repeats))) for gid in ids]
    print(f"[local-eval] {len(ids)} games x {max(1, int(repeats))} from {root}: {ids}")
    results: list[dict] = []
    for idx, (gid, rep) in enumerate(plan):
        spec = games[gid]
        mins = float(minutes) if minutes else float(getattr(spec, "minutes", 10.0))
        slice_s = mins * 60.0 + SLACK_S
        r: dict[str, Any] = {"game_id": gid, "title": getattr(spec, "title", None), "genre": getattr(spec, "genre", None),
                             "minutes": mins, "seed": _seed(gid, rep), "repeat": rep, "score": None, "steps": 0, "status": "error",
                             "action_errors": 0, "dropped": 0, "agent_exceptions": 0,
                             "decision_s_max": 0.0, "decision_s_sum": 0.0}
        print(f"\n[local-eval] game {idx + 1}/{len(plan)}: {gid} ({r['title']}, {r['genre']}) {mins:.0f} min")
        meter = meters[gid]() if gid in meters else None
        t0 = time.monotonic()
        _play_episode(agent, Game, gid, mins, slice_s, r, meter)
        r["normalized_score"] = _clamp(r["score"])
        r["true_source"] = None
        if r["normalized_score"] is not None:
            r["true_score"], r["true_source"] = r["normalized_score"], "gga reader"
            r["true_value"] = r.get("reader_best", r.get("reader_value"))
        elif meter is not None:
            from .eval_readers import normalize
            r["true_value"] = meter.value()
            r["true_score"] = normalize(r["true_value"], scoring_of(raw, gid))
            r["true_source"], r["meter"] = "pixel meter", meter.details()
        else:
            r["true_value"] = r["true_score"] = None
        mem = getattr(agent, "mem", None)   # the agent still holds this game's memory until its next step
        readings = list(getattr(mem, "scores", None) or [])
        if readings:
            r["coach_score_readings"] = readings[-8:]
        r["scoring"] = scoring_of(raw, gid)
        entry = _entry_of(raw, gid)
        if entry is not None:
            r["games_json_entry"] = json.dumps(entry, default=str)[:2000]    # to check the parse later
        r["proxy_best_value"], r["proxy_score"] = proxy_score(readings, r["scoring"])
        gstats = getattr(agent, "gstats", None)
        if isinstance(gstats, dict):
            r["inputs_by_source"] = dict(gstats.get("inputs") or {})
            r["decisions_by_mode"] = dict(gstats.get("modes") or {})
        r["wall_s"] = round(time.monotonic() - t0, 1)
        r["decision_s_mean"] = round(r["decision_s_sum"] / max(1, r["steps"]), 3)
        results.append(r)
        print(f"[local-eval][{gid}] status {r['status']} | steps {r['steps']} | refused {r['action_errors']} "
              f"| TRUE {_fmt(r['true_score'])} (value {r['true_value']}, {r['true_source']}) "
              f"| proxy {_fmt(r['proxy_score'])} (best read {r['proxy_best_value']})")
        _write(out_path, results)
    summary = _write(out_path, results)
    print("\n[local-eval] per-game results (score n/a = the local harness reports none; proxy = coach reading "
          "normalised with games.json, an estimate):")
    for r in results:
        print(f"  {r['game_id']:<24} #{r['repeat']} TRUE {_fmt(r['true_score'])} (value {r['true_value']}) "
              f"proxy {_fmt(r['proxy_score'])} "
              f"(best read {r['proxy_best_value']}; {r['status']}, {r['steps']} steps, "
              f"mean decision {r['decision_s_mean']}s, max {r['decision_s_max']:.2f}s)")
    print(f"[local-eval] mean over games with a score: {_fmt(summary['mean_score'])} "
          f"({summary['games_with_score']}/{len(results)})")
    print(f"[local-eval] TRUE mean (per game averaged over repeats, then over games with a reader): "
          f"{_fmt(summary['true_mean'])} {summary['true_per_game']}")
    print(f"[local-eval] proxy mean (per game averaged over repeats, then over games): {_fmt(summary['proxy_mean'])} "
          f"{summary['proxy_per_game']}  -> {out_path}")
    return summary


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _write(out_path, results: list[dict]) -> dict:
    scores = [r["normalized_score"] for r in results if r.get("normalized_score") is not None]
    per: dict[str, list] = {}
    for r in results:
        if r.get("proxy_score") is not None:
            per.setdefault(r["game_id"], []).append(r["proxy_score"])
        elif r.get("scoring") is not None:
            per.setdefault(r["game_id"], []).append(0.0)    # nothing read counts as no score
    proxy = {g: round(sum(v) / len(v), 4) for g, v in per.items()}
    tper: dict[str, list] = {}
    for r in results:
        if r.get("true_score") is not None:
            tper.setdefault(r["game_id"], []).append(r["true_score"])
    true = {g: round(sum(v) / len(v), 4) for g, v in tper.items()}
    summary = {"mean_score": sum(scores) / len(scores) if scores else None,
               "games_with_score": len(scores),
               "true_mean": round(sum(true.values()) / len(true), 4) if true else None,
               "true_per_game": true,
               "true_runs": {g: v for g, v in tper.items()},
               "proxy_mean": round(sum(proxy.values()) / len(proxy), 4) if proxy else None,
               "proxy_per_game": proxy,
               "note": "score None = the local gga harness reports no score; only Submit scores",
               "per_game_scores": {r["game_id"]: r.get("normalized_score") for r in results},
               "per_game_results": results}
    try:
        Path(out_path).write_text(json.dumps(summary, indent=2, default=str))
    except OSError:
        pass
    return summary


def check_readers(seconds: float = 40.0, game_ids: list[str] | None = None) -> dict:
    """Play each sample game for ``seconds`` with fixed generic inputs (no model) and print what the score
    readers see, so a broken reader shows up before the long evaluation (runs while the model loads)."""
    root = find_root()
    Game, load_games = _import_gga(root)
    games = load_games()
    from .compat import jpeg_bytes, obs_get
    from .eval_readers import PIXEL_METERS, install
    install(root)
    out: dict = {}
    for gid in game_ids or _order(games):
        W, H = 1600, 1000
        cycle = []
        game = Game(gid)
        meter = PIXEL_METERS[gid]() if gid in PIXEL_METERS else None
        seen: list = []
        try:
            game.initialize({"minutes": max(0.5, seconds / 60.0), "wall_s": seconds + 120})
            step = 0
            while not game.is_terminal() and step < seconds * 5 + 50:
                obs = game.get_observation()
                info = obs_get(obs, "info", {}) or {}
                W = int(obs_get(info, "width", W) or W)
                H = int(obs_get(info, "height", H) or H)
                if not cycle:
                    cycle = [("press_key", {"key": "Space"}), ("press_key", {"key": "Enter"}),
                             ("click", {"x": W // 2, "y": int(H * 0.37)}), ("click", {"x": W // 2, "y": int(H * 0.78)}),
                             ("click", {"x": W // 2, "y": H // 2}), ("press_key", {"key": "ArrowUp"}),
                             ("press_key", {"key": "ArrowLeft"}), ("press_key", {"key": "ArrowRight"}),
                             ("press_key", {"key": "ArrowDown"})]
                if meter is not None:
                    meter.update(jpeg_bytes(obs_get(obs, "image", None)), float(obs_get(obs, "elapsed_s", 0.0) or 0.0))
                tool, params = cycle[(step // 4) % len(cycle)] if step % 4 == 0 else ("skip", {})
                game.handle_tool(tool, params)
                if step % 25 == 0:
                    sc = game.get_score()
                    rd = getattr(game, "reading", None) or {}
                    seen.append({"t": round(float(obs_get(obs, "elapsed_s", 0.0) or 0.0), 1), "score": sc,
                                 "state": rd.get("state"), "value": rd.get("value"), "best": rd.get("best_value"),
                                 "reason": rd.get("reason")})
                step += 1
        except Exception as exc:  # noqa: BLE001
            seen.append({"error": repr(exc)[:300]})
        finally:
            try:
                game.stop()
            except Exception:  # noqa: BLE001
                pass
        res = {"readings": seen, "reader": getattr(game, "reader", None) is not None}
        if meter is not None:
            res["meter_value"], res["meter"] = meter.value(), meter.details()
        out[gid] = res
        last = [s for s in seen if "state" in s][-1:] or seen[-1:]
        print(f"[reader-check] {gid}: reader={res['reader']} states={sorted({s.get('state') for s in seen if s.get('state')})} "
              f"last={last} meter={res.get('meter_value')}")
    return out


def check_controls(seconds: float = 45.0, game_ids: list[str] | None = None) -> dict:
    """Play each sample game for ``seconds`` with one-input-at-a-time probes (no model) and print what the
    control-effect learner concluded. The probes come from the brief, as the agent's own start-of-game probes
    do, plus clicks and mouse moves; nothing here is specific to a game."""
    root = find_root()
    Game, load_games = _import_gga(root)
    games = load_games()
    from io import BytesIO

    from PIL import Image

    from . import perception as P
    from .agent import HarnessAgent
    from .commands import Compiler, parse_program
    from .compat import ToolTable, jpeg_bytes, obs_get
    from .effects import EffectLearner
    out: dict = {}
    for gid in game_ids or _order(games):
        game = Game(gid)
        learner = EffectLearner()
        try:
            game.initialize({"minutes": max(0.5, seconds / 60.0), "wall_s": seconds + 120})
            table = ToolTable(game.tools())
            step, plan, i, nxt = 0, None, 0, 0.0
            while not game.is_terminal() and step < seconds * 5 + 50:
                obs = game.get_observation()
                info = obs_get(obs, "info", {}) or {}
                W = int(obs_get(info, "width", 1600) or 1600)
                H = int(obs_get(info, "height", 1000) or 1000)
                t = float(obs_get(obs, "elapsed_s", step * 0.2) or step * 0.2)
                if plan is None:
                    keys = [p for p in HarnessAgent._probe_plan(info) if not p.startswith("click")]
                    clicks = [f"click 500 {y}" for y in (500, 370, 620, 680, 780)]   # buttons sit at many heights
                    plan = clicks + keys + ["move 300 300", "move 700 650", "click 300 600", "rclick 650 400"]
                    first_key = len(clicks)
                img = jpeg_bytes(obs_get(obs, "image", None))
                if img:
                    for r in learner.observe(P.effect_view(Image.open(BytesIO(img)).convert("RGB")), t):
                        if r.get("kind") == "screen":
                            i = first_key          # a new screen (game started, game over): probe the keys again there
                if t >= nxt:
                    text = plan[i % len(plan)]
                    i += 1
                    nxt = t + 1.2
                    ops = parse_program(text)
                    learner.on_input(t, text, ops)
                    act = Compiler(W, H, table, None, None, 250, 2000).compile(ops, False)
                    game.handle_tool(act.tool, act.params)
                else:
                    game.handle_tool("skip", {})
                step += 1
        except Exception as exc:  # noqa: BLE001
            out[gid] = {"error": repr(exc)[:300]}
        finally:
            try:
                game.stop()
            except Exception:  # noqa: BLE001
                pass
        if gid not in out:
            out[gid] = {"controls": learner.summary(), "log": learner.log[-40:]}
        print(f"[controls-check] {gid}:\n{learner.describe(limit=20) or '  (nothing learned)'}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Open Jam test set (Kaggle dataset alexchilton/gga-open-jam-games-test-set): 54 js13k games in the host's
# games.json format with score readers of the dataset author's. MEASUREMENT ONLY: the agent sees nothing of it
# beyond what any game gives (description, controls, frames). off_line is left out: it is one of the 4 sample games.
JAM_SKIP = ("off_line",)


def find_jam_root() -> Path | None:
    env = os.environ.get("GGA_JAM_ROOT")
    if env and (Path(env) / "tools" / "extra_games.py").is_file():
        return Path(env)
    base = Path("/kaggle/input")
    if base.is_dir():
        for p in base.rglob("extra_games.py"):
            if p.parent.name == "tools" and (p.parents[1] / "data" / "extra_games" / "games_extra.json").is_file():
                return p.parents[1]
    return None


def jam_games(jam_root: Path, include_unscored: bool = False, include_trivial: bool = False) -> list[str]:
    games = json.loads((jam_root / "data" / "extra_games" / "games_extra.json").read_text())["games"]
    out = []
    for gid, e in games.items():
        if gid in JAM_SKIP:
            continue
        if e.get("scoring") is None and not include_unscored:
            continue
        if e.get("trivial") and not include_trivial:
            continue
        out.append(gid)
    return sorted(out)


def jam_normalise(entry: dict, raw) -> tuple[float | None, bool | None]:
    """(normalised score as the dataset defines it, started = raw above the idle agent's reading)."""
    if raw is None:
        return None, None
    sc = entry.get("scoring") or {}
    cal = entry.get("calibration") or {}
    idle = sc.get("idle", cal.get("idle"))
    ref = sc.get("reference")
    started = None if idle is None else float(raw) > float(idle)
    if idle is None or ref is None or float(ref) <= float(idle):
        return None, started
    return min(1.0, max(0.0, (float(raw) - float(idle)) / (float(ref) - float(idle)))), started


def jam_raw(r: dict, entry: dict):
    """The episode's raw value.  The reading left after stop() starts over when a game reloads its page (falling_down
    read 0 after an episode scored 0.87), while get_score() keeps the best: take the higher of the two."""
    raw = r.get("reader_best", r.get("reader_value"))
    sc = entry.get("scoring") or {}
    idle, ref, score = sc.get("idle"), sc.get("reference"), r.get("score")
    if score is None or idle is None or ref is None:
        return raw
    kept = float(idle) + float(score) * (float(ref) - float(idle))
    return kept if raw is None else max(float(raw), round(kept, 4))


def _load_jam(root: Path, jam_root: Path):
    """Import the dataset's tools/extra_games.py: it points the gga harness at its games and registers its readers."""
    import importlib.util
    _import_gga(root)
    spec = importlib.util.spec_from_file_location("gga_jam_extra_games", str(jam_root / "tools" / "extra_games.py"))
    mod = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    try:
        os.chdir(str(root))          # the module puts cwd on sys.path to import gga
        spec.loader.exec_module(mod)
    finally:
        os.chdir(cwd)
    from gga.game import Game
    return mod, Game


def evaluate_jam(agent: Any, game_ids: list[str] | None = None, minutes: float = 2.0,
                 out_path: str | Path = "/kaggle/working/jam_eval.json", repeats: int = 1,
                 include_unscored: bool = False) -> dict:
    """Play the jam games one after another with ONE agent, as evaluate() does, and score them with the dataset's
    readers. Run it in a process that plays nothing else: the dataset module repoints the gga harness."""
    root = find_root()
    jam_root = find_jam_root()
    if jam_root is None:
        raise FileNotFoundError("jam test set not found: attach alexchilton/gga-open-jam-games-test-set")
    mod, Game = _load_jam(root, jam_root)
    entries = json.loads((jam_root / "data" / "extra_games" / "games_extra.json").read_text())["games"]
    ids = game_ids or jam_games(jam_root, include_unscored=include_unscored)
    plan = [(gid, rep) for rep in range(max(1, int(repeats))) for gid in _order(ids)]
    print(f"[jam-eval] {len(ids)} games x {max(1, int(repeats))}, {minutes} min each, from {jam_root}")
    results: list[dict] = []
    for idx, (gid, rep) in enumerate(plan):
        e = entries[gid]
        r: dict[str, Any] = {"game_id": gid, "title": e.get("title"), "genre": e.get("genre"), "minutes": minutes,
                             "seed": _seed(gid, rep), "repeat": rep, "score": None, "steps": 0, "status": "error",
                             "action_errors": 0, "dropped": 0, "agent_exceptions": 0,
                             "decision_s_max": 0.0, "decision_s_sum": 0.0}
        print(f"\n[jam-eval] game {idx + 1}/{len(plan)}: {gid} ({r['title']}, {r['genre']})")
        t0 = time.monotonic()
        _play_episode(agent, Game, gid, float(minutes), float(minutes) * 60.0 + SLACK_S, r)
        raw = jam_raw(r, e)
        r["raw"] = None if raw is None else float(raw)
        r["norm"], r["started"] = jam_normalise(e, r["raw"])
        r["idle"] = (e.get("scoring") or e.get("calibration") or {}).get("idle")
        r["reference"] = (e.get("scoring") or {}).get("reference")
        gstats = getattr(agent, "gstats", None)
        if isinstance(gstats, dict):
            r["inputs_by_source"] = dict(gstats.get("inputs") or {})
            r["decisions_by_mode"] = dict(gstats.get("modes") or {})
        lib = getattr(agent, "ctl_lib", None)
        r["controller_versions"] = len(getattr(lib, "versions", []) or [])
        r["wall_s"] = round(time.monotonic() - t0, 1)
        results.append(r)
        print(f"[jam-eval][{gid}] {r['status']} | raw {r['raw']} (idle {r['idle']}, ref {r['reference']}) "
              f"| norm {_fmt(r['norm'])} | started {r['started']} | ctl versions {r['controller_versions']}")
        _write_jam(out_path, results)
    summary = _write_jam(out_path, results)
    print(f"\n[jam-eval] mean norm {_fmt(summary['norm_mean'])} over {summary['n_norm']} games; "
          f"started {summary['n_started']}/{summary['n_known']} -> {out_path}")
    return summary


def _write_jam(out_path, results: list[dict]) -> dict:
    per: dict[str, list] = {}
    raw: dict[str, list] = {}
    for r in results:
        raw.setdefault(r["game_id"], []).append(r.get("raw"))
        if r.get("norm") is not None:
            per.setdefault(r["game_id"], []).append(r["norm"])
    norm = {g: round(sum(v) / len(v), 4) for g, v in per.items()}
    known = [r for r in results if r.get("started") is not None]
    summary = {"norm_mean": round(sum(norm.values()) / len(norm), 4) if norm else None, "n_norm": len(norm),
               "norm_per_game": norm, "raw_per_game": raw,
               "n_started": sum(1 for r in known if r["started"]), "n_known": len(known),
               "per_game_results": results}
    try:
        Path(out_path).write_text(json.dumps(summary, indent=2, default=str))
    except OSError:
        pass
    return summary


def compare_jam(a: dict, b: dict) -> dict:
    """Paired comparison of two jam_eval summaries on raw values per game (higher is better): wins, losses, ties
    and the sign-test p-value, plus the mean difference of normalised scores on the games both normalise."""
    ra, rb = a.get("raw_per_game", {}), b.get("raw_per_game", {})
    wins = losses = ties = 0
    rows = []
    for g in sorted(set(ra) & set(rb)):
        va = [x for x in ra[g] if x is not None]
        vb = [x for x in rb[g] if x is not None]
        if not va or not vb:
            continue
        ma, mb = sum(va) / len(va), sum(vb) / len(vb)
        if mb > ma:
            wins += 1
        elif mb < ma:
            losses += 1
        else:
            ties += 1
        rows.append((g, ma, mb))
    n = wins + losses
    p = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) * 2 / (2 ** n) if n else 1.0
    na, nb = a.get("norm_per_game", {}), b.get("norm_per_game", {})
    both = sorted(set(na) & set(nb))
    diff = sum(nb[g] - na[g] for g in both) / len(both) if both else None
    return {"b_better": wins, "b_worse": losses, "ties": ties, "sign_p": round(min(1.0, p), 4),
            "norm_diff_mean": None if diff is None else round(diff, 4), "n_norm": len(both), "rows": rows}


# ---------------------------------------------------------------------------------------------------------------
# Paired arms: two or more configurations of the agent play the same games with the same seeds in ONE session,
# game by game in alternating order, so server speed, machine and game set are the same for both.
def make_arm(name: str, overrides: dict, log_root: str | Path | None = None):
    from .agent import HarnessAgent
    from .config import HarnessConfig
    if log_root is not None:
        os.environ["GGA_LOG_DIR"] = str(Path(log_root) / name)
    cfg = HarnessConfig.from_env("kaggle")
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise AttributeError(f"unknown config field {k!r} in arm {name}")
        setattr(cfg, k, v)
    return HarnessAgent(cfg)


def evaluate_jam_arms(arms: dict[str, dict], minutes: float = 5.0, repeats: int = 1, game_ids: list[str] | None = None,
                      out_path: str | Path = "/kaggle/working/jam_arms.json", log_root: str | Path | None = None,
                      max_wall_s: float | None = None) -> dict:
    root, jam_root = find_root(), find_jam_root()
    if jam_root is None:
        raise FileNotFoundError("jam test set not found: attach alexchilton/gga-open-jam-games-test-set")
    _, Game = _load_jam(root, jam_root)
    entries = json.loads((jam_root / "data" / "extra_games" / "games_extra.json").read_text())["games"]
    ids = _order(game_ids or jam_games(jam_root))
    agents = {n: make_arm(n, o, log_root) for n, o in arms.items()}
    names = list(agents)
    results: list[dict] = []
    t_all, longest = time.monotonic(), 0.0
    summary: dict = {}
    for rep in range(max(1, int(repeats))):
        for gi, gid in enumerate(ids):
            if max_wall_s and time.monotonic() - t_all + longest > max_wall_s:
                print("[arms] wall-clock budget reached")     # whole games only: every game has all arms
                break
            t_game = time.monotonic()
            k = (gi + rep) % len(names)
            for n in names[k:] + names[:k]:
                agent, e = agents[n], entries[gid]
                r: dict[str, Any] = {"arm": n, "game_id": gid, "genre": e.get("genre"), "minutes": minutes,
                                     "seed": _seed(gid, rep), "repeat": rep, "score": None, "steps": 0,
                                     "status": "error", "action_errors": 0, "dropped": 0, "agent_exceptions": 0,
                                     "decision_s_max": 0.0, "decision_s_sum": 0.0}
                _play_episode(agent, Game, gid, float(minutes), float(minutes) * 60.0 + SLACK_S, r)
                raw = jam_raw(r, e)
                r["raw"] = None if raw is None else float(raw)
                r["norm"], r["started"] = jam_normalise(e, r["raw"])
                r["coach_scores"] = list(getattr(getattr(agent, "mem", None), "scores", None) or [])[-60:]
                gs = getattr(agent, "gstats", None) or {}
                r["inputs"], r["scouts"] = dict(gs.get("inputs") or {}), dict(gs.get("scouts") or {})
                lat = sorted((gs.get("lat") or {}).get("coach") or [])
                r["coach_n"], r["coach_p50"] = len(lat), (lat[len(lat) // 2] if lat else None)
                alat = sorted((gs.get("lat") or {}).get("actor") or [])
                r["actor_p50"] = alat[len(alat) // 2] if alat else None
                r["versions"] = [{"v": v["v"], "idea": v.get("idea"), "s": round(v["active_s"], 1),
                                  "best": max([x for _, x in v["readings"]], default=None)}
                                 for v in getattr(getattr(agent, "ctl_lib", None), "versions", [])]
                results.append(r)
                print(f"[arms] {gid} #{rep} {n}: {r['status']} raw {r['raw']} norm {_fmt(r['norm'])} coach {r['coach_n']}x "
                      f"{r['coach_p50']}s actor {r['actor_p50']}s versions {len(r['versions'])} scouts {r['scouts']}")
            longest = max(longest, time.monotonic() - t_game)
            summary = _write_arms(out_path, results, names)
    for a in agents.values():
        a.close()
    print("[arms]", json.dumps({k: v for k, v in summary.items() if k != "results"}, default=str)[:3000])
    return summary


def paired_ci(base: dict, new: dict, n_boot: int = 4000, seed: int = 0) -> dict:
    """raw values per game (lists over repeats) of two arms: sign test and a bootstrap over games of the mean
    symmetric relative difference (new - base) / max(|new|, |base|), which is in [-1, 1] and needs no reference."""
    import random
    rows = []
    for g in sorted(set(base) & set(new)):
        a, b = [x for x in base[g] if x is not None], [x for x in new[g] if x is not None]
        if a and b:
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            top = max(abs(ma), abs(mb))
            rows.append((g, ma, mb, 0.0 if top == 0 else max(-1.0, min(1.0, (mb - ma) / top))))
    if not rows:
        return {"n": 0}
    d = [r[3] for r in rows]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    w, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n = w + l
    p = min(1.0, sum(math.comb(n, k) for k in range(0, min(w, l) + 1)) * 2 / 2 ** n) if n else 1.0
    return {"n": len(d), "better": w, "worse": l, "equal": len(d) - n, "sign_p": round(p, 4),
            "rel_diff": round(sum(d) / len(d), 4), "ci90": [round(boots[int(0.05 * n_boot)], 4), round(boots[int(0.95 * n_boot)], 4)],
            "rows": rows}


def _write_arms(out_path, results: list[dict], names: list[str]) -> dict:
    raw = {n: {} for n in names}
    norm = {n: {} for n in names}
    for r in results:
        raw[r["arm"]].setdefault(r["game_id"], []).append(r["raw"])
        if r["norm"] is not None:
            norm[r["arm"]].setdefault(r["game_id"], []).append(r["norm"])
    summary = {"raw": raw, "norm_mean": {n: (round(sum(sum(v) / len(v) for v in norm[n].values()) / len(norm[n]), 4)
                                             if norm[n] else None) for n in names},
               "paired_vs_" + names[0]: {n: paired_ci(raw[names[0]], raw[n]) for n in names[1:]}, "results": results}
    try:
        Path(out_path).write_text(json.dumps(summary, indent=1, default=str))
    except OSError:
        pass
    return summary
