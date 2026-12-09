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


def _seed(gid: str) -> int:
    return zlib.crc32(f"{SEED_SALT}:{gid}".encode()) & 0xFFFFFFFF


def _clamp(raw):
    """Score clamped to [0, 1]; None when the harness reported none (local runs)."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    return min(1.0, max(0.0, float(raw)))


def _jsonable(params: Any) -> dict:
    """The params the harness will accept: a JSON object with string keys (else skip)."""
    if not isinstance(params, dict):
        raise TypeError("Action.params must be a dict")
    return json.loads(json.dumps(params))


def evaluate(agent: Any, game_ids: list[str] | None = None, minutes: float | None = None,
             out_path: str | Path = "/kaggle/working/local_eval.json") -> dict:
    root = find_root()
    Game, load_games = _import_gga(root)
    games = load_games()
    ids = game_ids or _order(games)
    print(f"[local-eval] {len(ids)} games from {root}: {ids}")
    results: list[dict] = []
    for idx, gid in enumerate(ids):
        spec = games[gid]
        mins = float(minutes) if minutes else float(getattr(spec, "minutes", 10.0))
        slice_s = mins * 60.0 + SLACK_S
        r: dict[str, Any] = {"game_id": gid, "title": getattr(spec, "title", None), "genre": getattr(spec, "genre", None),
                             "minutes": mins, "seed": _seed(gid), "score": None, "steps": 0, "status": "error",
                             "action_errors": 0, "dropped": 0, "agent_exceptions": 0,
                             "decision_s_max": 0.0, "decision_s_sum": 0.0}
        print(f"\n[local-eval] game {idx + 1}/{len(ids)}: {gid} ({r['title']}, {r['genre']}) {mins:.0f} min")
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
        r["normalized_score"] = _clamp(r["score"])
        mem = getattr(agent, "mem", None)   # the agent still holds this game's memory until its next step
        if mem is not None and getattr(mem, "scores", None):
            r["coach_score_readings"] = list(mem.scores[-8:])
        r["wall_s"] = round(time.monotonic() - t0, 1)
        r["decision_s_mean"] = round(r["decision_s_sum"] / max(1, r["steps"]), 3)
        results.append(r)
        print(f"[local-eval][{gid}] status {r['status']} | steps {r['steps']} | refused {r['action_errors']} "
              f"| score {_fmt(r['normalized_score'])} | coach read {r.get('coach_score_readings', [])[-3:]}")
        _write(out_path, results)
    summary = _write(out_path, results)
    print("\n[local-eval] per-game results (score n/a = the local harness reports none; see coach readings):")
    for r in results:
        print(f"  {r['game_id']:<24} score {_fmt(r['normalized_score'])}  ({r['status']}, {r['steps']} steps, "
              f"mean decision {r['decision_s_mean']}s, max {r['decision_s_max']:.2f}s) "
              f"coach read: {r.get('coach_score_readings', [])[-2:]}")
    print(f"[local-eval] mean over games with a score: {_fmt(summary['mean_score'])} "
          f"({summary['games_with_score']}/{len(results)})  -> {out_path}")
    return summary


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _write(out_path, results: list[dict]) -> dict:
    scores = [r["normalized_score"] for r in results if r.get("normalized_score") is not None]
    summary = {"mean_score": sum(scores) / len(scores) if scores else None,
               "games_with_score": len(scores),
               "note": "score None = the local gga harness reports no score; only Submit scores",
               "per_game_scores": {r["game_id"]: r.get("normalized_score") for r in results},
               "per_game_results": results}
    try:
        Path(out_path).write_text(json.dumps(summary, indent=2, default=str))
    except OSError:
        pass
    return summary
