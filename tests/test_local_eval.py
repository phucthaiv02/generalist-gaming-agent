"""Plumbing test for local_eval with a stand-in for the gga harness (the real one ships only with the
Kaggle dataset)."""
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


def _install_fakes(tmp_path):
    (tmp_path / "gga").mkdir()
    (tmp_path / "gga" / "protocol.py").write_text("")
    (tmp_path / "games.json").write_text("{}")
    os.environ["GGA_ROOT"] = str(tmp_path)
    pkg = types.ModuleType("gga")
    game_mod, spec_mod = types.ModuleType("gga.game"), types.ModuleType("gga.spec")
    game_mod.Game = FakeGame
    spec_mod.load_games = lambda: {"g1": types.SimpleNamespace(minutes=0.05, published=True, title="T", genre="G")}
    pkg.game, pkg.spec = game_mod, spec_mod
    sys.modules.update({"gga": pkg, "gga.game": game_mod, "gga.spec": spec_mod})


def test_local_eval_plumbing(tmp_path):
    _install_fakes(tmp_path)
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
    FakeGame.get_score = lambda self: None          # what the participant harness returns locally
    srv, url = start_server()
    try:
        out = evaluate(HarnessAgent(HarnessConfig.preset_kaggle(base_url=url, model="mock")), out_path=tmp_path / "e2.json")
    finally:
        srv.shutdown()
    r = out["per_game_results"][0]
    assert r["normalized_score"] is None and out["mean_score"] is None and out["games_with_score"] == 0
    assert r.get("coach_score_readings"), "the coach's on-screen score readings are the local proxy"
    assert (tmp_path / "eval.json").exists()


class KeyGame(FakeGame):
    """Routes key tools to the mock coin game, so the control probe has something to learn."""

    def handle_tool(self, tool, params):
        keys, ticks = set(), 4
        if tool == "press_key":
            keys = {params.get("key")}
        elif tool == "hold_keys":
            keys = set(params.get("keys") or [])
        elif tool == "sequence":
            steps = params.get("steps") or []
            keys = set((steps[0].get("keys") or [])) if steps else set()
        self.g.started = True
        for _ in range(ticks):
            self.g.tick(keys, [])
        self.t += 0.2
        return {"ok": True}


def test_check_controls_learns_a_moving_object(tmp_path):
    _install_fakes(tmp_path)
    sys.modules["gga.game"].Game = KeyGame
    try:
        from gga_harness.local_eval import check_controls
        out = check_controls(seconds=40, game_ids=["g1"])
    finally:
        sys.modules["gga.game"].Game = FakeGame
    ctl = out["g1"]["controls"]
    rows = {v: e for ctx in ctl.values() for v, e in ctx.items()}
    assert rows.get("key:ArrowLeft", {}).get("effect") == "object", rows


def test_jam_eval_plumbing(tmp_path):
    """A stand-in jam dataset: its tools/extra_games.py patches the (fake) harness, readers give a best value."""
    import json
    _install_fakes(tmp_path)
    jam = tmp_path / "jam"
    (jam / "tools").mkdir(parents=True)
    (jam / "data" / "extra_games").mkdir(parents=True)
    (jam / "data" / "extra_games" / "games_extra.json").write_text(json.dumps({"games": {
        "j1": {"title": "J1", "genre": "Arcade", "scoring": {"idle": 0, "reference": 10}, "trivial": False},
        "j2": {"title": "J2", "genre": "Puzzle", "scoring": None, "calibration": {"idle": 3}},
        "off_line": {"title": "O", "genre": "Arcade", "scoring": {"idle": 0, "reference": 5}}}}))
    (jam / "tools" / "extra_games.py").write_text(
        "import gga.game as game\n"
        "class G(game.Game):\n"
        "    def stop(self):\n"
        "        self.reading = {'state': 'playing', 'value': 4, 'best_value': 7}\n"
        "game.Game = G\n")
    os.environ["GGA_JAM_ROOT"] = str(jam)
    from gga_harness import HarnessAgent, HarnessConfig
    from gga_harness.local_eval import compare_jam, evaluate_jam, jam_games, jam_normalise
    assert jam_games(jam) == ["j1"] and jam_games(jam, include_unscored=True) == ["j1", "j2"]
    assert jam_normalise({"scoring": {"idle": 0, "reference": 10}}, 7) == (0.7, True)
    assert jam_normalise({"scoring": None, "calibration": {"idle": 3}}, 2) == (None, False)
    from mock_llm import start_server
    srv, url = start_server()
    try:
        agent = HarnessAgent(HarnessConfig.preset_kaggle(base_url=url, model="mock"))
        out = evaluate_jam(agent, minutes=0.05, out_path=tmp_path / "jam.json", include_unscored=True)
    finally:
        srv.shutdown()
        os.environ.pop("GGA_JAM_ROOT", None)
    assert out["norm_per_game"] == {"j1": 0.7} and out["n_started"] == 2 and out["n_known"] == 2
    cmp = compare_jam(out, out)
    assert cmp["ties"] == 2 and cmp["b_better"] == 0 and cmp["sign_p"] == 1.0


def test_paired_ci():
    from gga_harness.local_eval import paired_ci
    base = {f"g{i}": [10.0] for i in range(10)}
    better = {f"g{i}": [20.0] for i in range(10)}
    r = paired_ci(base, better)
    assert r["better"] == 10 and r["ci90"][0] > 0 and r["sign_p"] < 0.01
    same = paired_ci(base, base)
    assert same["equal"] == 10 and same["rel_diff"] == 0


def test_jam_arms_plumbing(tmp_path):
    import json
    _install_fakes(tmp_path)
    jam = tmp_path / "jam"
    (jam / "tools").mkdir(parents=True)
    (jam / "data" / "extra_games").mkdir(parents=True)
    (jam / "data" / "extra_games" / "games_extra.json").write_text(json.dumps({"games": {
        g: {"title": g, "genre": "Arcade", "scoring": {"idle": 0, "reference": 10}, "trivial": False} for g in ("j1", "j2")}}))
    (jam / "tools" / "extra_games.py").write_text(
        "import gga.game as game\n"
        "class G(game.Game):\n"
        "    def stop(self):\n"
        "        self.reading = {'state': 'playing', 'value': 4, 'best_value': 7}\n"
        "game.Game = G\n")
    from gga_harness.local_eval import evaluate_jam_arms
    from mock_llm import start_server
    srv, url = start_server()
    keep = {k: os.environ.get(k) for k in ("GGA_JAM_ROOT", "GGA_BASE_URL", "GGA_MODEL", "GGA_LOG_DIR", "GGA_PRESET")}
    os.environ.update(GGA_JAM_ROOT=str(jam), GGA_BASE_URL=url, GGA_MODEL="mock")
    try:
        out = evaluate_jam_arms({"base": {"scouts": 0}, "H": {}}, minutes=0.05, out_path=tmp_path / "arms.json",
                                log_root=tmp_path / "logs")
    finally:
        srv.shutdown()
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    assert [r["arm"] for r in out["results"]] == ["base", "H", "H", "base"]
    assert all(r["status"] == "ok" and r["raw"] == 7 for r in out["results"])
    assert out["paired_vs_base"]["H"]["equal"] == 2
    assert (tmp_path / "logs" / "H").is_dir() and (tmp_path / "logs" / "base").is_dir()
    json.loads((tmp_path / "arms.json").read_text())


def test_jam_raw_keeps_the_best_over_a_page_reload():
    from gga_harness.local_eval import jam_raw
    e = {"scoring": {"idle": 0, "reference": 102}}
    assert round(jam_raw({"reader_best": 0, "score": 0.8725490196078431}, e)) == 89
    assert jam_raw({"reader_best": 500, "score": 1.0}, e) == 500
    assert jam_raw({"reader_best": 3, "score": None}, {"scoring": None}) == 3
