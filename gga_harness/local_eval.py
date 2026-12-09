"""Play the mounted games the way the competition scores them, inside a notebook commit run.

``GGAInferenceServer.run_local_gateway()`` only writes a placeholder submission off a rerun, so this module
replays the scoring loop of ``kaggle_evaluation/gga/gga_gateway.py`` (``GGAGateway``) in-process, reusing the
gateway's own functions wherever they exist:

* game order: ``_evaluation_order``; per-game seed: ``_game_seed`` exported as ``GGA_SEED`` before ``Game()``
* per-game wall-clock slice: the game's own minutes + ``PER_GAME_SLACK_S``, passed as ``wall_s``
* each turn: ``_serialize_observation`` (strips identifying info for unpublished games) ->
  the inference server's ``_reconstruct_observation`` / ``_reconstruct_tools`` -> ``agent.step`` ->
  ``_action_reply`` -> ``_parse_action`` -> ``game.handle_tool`` (blocks until the reply's grid point)
* a decision slower than ``DECISION_LIMIT_S`` ends the game, as the relay would
* scoring: ``_stop_and_score`` then ``_leaderboard_score`` (already-normalised score clamped to [0, 1])
* ONE agent instance plays every game back to back, as in the rerun

What differs from the rerun: no gRPC relay between the processes (slightly less latency), and the
participant dataset mounts only the 4 published sample games.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path
from typing import Any


def evaluate(agent: Any, game_ids: list[str] | None = None, minutes: float | None = None,
             out_path: str | Path = "/kaggle/working/local_eval.json") -> dict:
    from kaggle_evaluation.gga import gga_gateway as gw
    from kaggle_evaluation.gga import gga_inference_server as srv

    root = gw._find_gga_root()
    Game, load_games = gw._import_gga(root)
    games = load_games()
    ids = game_ids or gw._evaluation_order(games)
    print(f"[local-eval] {len(ids)} games from {root}: {ids}")
    results: list[dict] = []
    for idx, gid in enumerate(ids):
        spec = games[gid]
        mins = float(minutes) if minutes else float(spec.minutes)
        slice_s = mins * 60.0 + gw.PER_GAME_SLACK_S
        seed = gw._game_seed(gid)
        result: dict[str, Any] = {"game_id": gid, "title": getattr(spec, "title", None), "genre": getattr(spec, "genre", None),
                                  "split": getattr(spec, "split", None), "minutes": mins, "seed": seed, "score": None,
                                  "steps": 0, "status": "error", "action_errors": 0, "dropped": 0,
                                  "decision_s_max": 0.0, "decision_s_sum": 0.0, "agent_exceptions": 0}
        print(f"\n[local-eval] game {idx + 1}/{len(ids)}: {gid} ({result['title']}, {result['genre']}) {mins:.0f} min")
        os.environ["GGA_SEED"] = str(seed)
        os.environ.pop("GGA_BASELINE_SEED", None)
        game = Game(gid)
        t0 = time.monotonic()
        try:
            game.initialize({"minutes": mins, "wall_s": slice_s})
            tools = gw._serialize_tools(game.tools())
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
                obs_dict = gw._serialize_observation(obs, game_id=gid, published=spec.published)
                d0 = time.monotonic()
                try:
                    reply = srv._action_reply(agent.step(srv._reconstruct_observation(obs_dict),
                                                         srv._reconstruct_tools(tools)))
                except Exception as exc:  # the inference server answers an agent exception with skip
                    result["agent_exceptions"] += 1
                    print(f"[local-eval][{gid}] agent error: {exc!r}")
                    reply = {"tool": "skip", "params": {}}
                dt = time.monotonic() - d0
                result["decision_s_max"] = max(result["decision_s_max"], dt)
                result["decision_s_sum"] += dt
                if dt > gw.DECISION_LIMIT_S:
                    result["agent_error"] = f"decision took {dt:.0f}s > {gw.DECISION_LIMIT_S}s"
                    print(f"[local-eval][{gid}] {result['agent_error']}: the game ends here, as in scoring")
                    break
                tool, params = gw._parse_action(reply)
                res = game.handle_tool(tool, params)
                result["steps"] += 1
                if not res.get("ok", False):
                    err = res.get("error")
                    if err != "episode is stopped" and not str(err).startswith("the episode deadline ("):
                        result["action_errors"] += 1
                        if result["action_errors"] <= 3:
                            print(f"[local-eval][{gid}] action refused at step {result['steps']}: {err}")
                if res.get("dropped"):
                    result["dropped"] += 1
            driver_error = getattr(game, "driver_error", None)
            if driver_error:
                raise RuntimeError(f"the game failed: {driver_error}")
            result["status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            result["status"] = f"error: {exc}"
            print(f"[local-eval][{gid}] episode error:\n{traceback.format_exc()}")
        finally:
            gw.GGAGateway._stop_and_score(game, gid, result)
        result["normalized_score"] = gw._leaderboard_score(result["score"])
        result["wall_s"] = round(time.monotonic() - t0, 1)
        result["decision_s_mean"] = round(result["decision_s_sum"] / max(1, result["steps"]), 3)
        results.append(result)
        print(f"[local-eval][{gid}] status {result['status']} | steps {result['steps']} | refused {result['action_errors']} "
              f"| raw {result['score']} | normalized {result['normalized_score']:.4f} | state {result.get('state')}")
        _write(out_path, results)
    summary = _write(out_path, results)
    print("\n[local-eval] per-game normalized scores:")
    for r in results:
        print(f"  {r['game_id']:<24} {r['normalized_score']:.4f}  ({r['status']}, {r['steps']} steps, "
              f"mean decision {r['decision_s_mean']}s, max {r['decision_s_max']:.2f}s)")
    print(f"[local-eval] mean over {len(results)} games: {summary['mean_score']:.4f}  -> {out_path}")
    return summary


def _write(out_path, results: list[dict]) -> dict:
    scores = [r["normalized_score"] for r in results if "normalized_score" in r]
    summary = {"mean_score": sum(scores) / len(scores) if scores else 0.0,
               "per_game_scores": {r["game_id"]: r.get("normalized_score") for r in results},
               "per_game_results": results}
    try:
        Path(out_path).write_text(json.dumps(summary, indent=2, default=str))
    except OSError:
        pass
    return summary
