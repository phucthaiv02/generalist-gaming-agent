"""Plumbing test for local_eval with stand-ins for the competition modules (the real ones ship only
with the Kaggle dataset).  The stand-ins copy the signatures local_eval relies on."""
import io
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mock_env import TOOLS, CoinGame  # noqa: E402


class FakeObs:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeGame:
    def __init__(self, gid):
        self.g, self.t, self.n, self.reading = CoinGame(seed=1), 0.0, 0, {"state": {"coins": 0}}
        self.driver_error = None

    def initialize(self, cfg):
        self.minutes = cfg["minutes"]

    def tools(self):
        return [types.SimpleNamespace(name=t["name"], description="", parameters=t["parameters"]) for t in TOOLS]

    def is_terminal(self):
        return self.t >= self.minutes * 60

    def get_observation(self):
        return FakeObs(image=self.g.render(), elapsed_s=self.t, info={"description": "coins", "controls": "arrows",
                       "width": 800, "height": 600, "remaining_s": self.minutes * 60 - self.t}, frames=[], history=[],
                       last_action={}, held={}, program_left_s=0.0, frame=int(self.t * 20), program=[])

    def handle_tool(self, tool, params):
        self.t += 0.2
        self.n += 1
        self.g.tick({"Enter"} if tool != "skip" else set(), [])
        return {"ok": tool in {t["name"] for t in TOOLS}}

    def stop(self):
        pass

    def get_score(self):
        return 0.5

    elapsed_s = 0.0


def _install_fakes():
    gw = types.ModuleType("kaggle_evaluation.gga.gga_gateway")
    gw.PER_GAME_SLACK_S, gw.DECISION_LIMIT_S = 240, 90
    gw._find_gga_root = lambda: "/fake"
    gw._import_gga = lambda root: (FakeGame, lambda: {"g1": types.SimpleNamespace(minutes=0.05, published=True, title="T", genre="G", split="public")})
    gw._evaluation_order = lambda games: sorted(games)
    gw._game_seed = lambda gid: 7
    gw._serialize_tools = lambda tools: [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools]
    gw._serialize_observation = lambda obs, game_id=None, published=False: dict(obs.__dict__)
    gw._parse_action = lambda r: (r.get("tool", "skip"), r.get("params") or {})
    gw._leaderboard_score = lambda raw: 0.0 if raw is None else min(1.0, max(0.0, raw))

    class GGAGateway:
        @staticmethod
        def _stop_and_score(game, gid, result):
            game.stop()
            result["score"] = game.get_score()
            result["state"] = game.reading.get("state")
    gw.GGAGateway = GGAGateway
    srv = types.ModuleType("kaggle_evaluation.gga.gga_inference_server")
    srv._reconstruct_observation = lambda d: FakeObs(**d)
    srv._reconstruct_tools = lambda ts: ts
    srv._action_reply = lambda a: {"tool": a.tool, "params": a.params}
    pkg, sub = types.ModuleType("kaggle_evaluation"), types.ModuleType("kaggle_evaluation.gga")
    sub.gga_gateway, sub.gga_inference_server = gw, srv
    pkg.gga = sub
    sys.modules.update({"kaggle_evaluation": pkg, "kaggle_evaluation.gga": sub,
                        "kaggle_evaluation.gga.gga_gateway": gw, "kaggle_evaluation.gga.gga_inference_server": srv})


def test_local_eval_plumbing(tmp_path):
    _install_fakes()
    from gga_harness import HarnessAgent, HarnessConfig
    from gga_harness.local_eval import evaluate
    from mock_llm import start_server
    srv, url = start_server()
    try:
        agent = HarnessAgent(HarnessConfig.preset_kaggle(base_url=url, model="mock"))
        out = evaluate(agent, out_path=tmp_path / "eval.json")
    finally:
        srv.shutdown()
    r = out["per_game_results"][0]
    assert r["status"] == "ok" and r["steps"] >= 10 and r["normalized_score"] == 0.5 and r["action_errors"] == 0
    assert (tmp_path / "eval.json").exists()
