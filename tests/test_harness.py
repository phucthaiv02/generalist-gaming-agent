import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gga_harness import HarnessAgent, HarnessConfig  # noqa: E402
from gga_harness import perception as P  # noqa: E402
from gga_harness.coach import parse_fields  # noqa: E402
from gga_harness.commands import Compiler, fmt_program, parse_program  # noqa: E402
from gga_harness.compat import ToolTable  # noqa: E402
from gga_harness.controller import compile_controller  # noqa: E402
from gga_harness.memory import GameMemory  # noqa: E402
from gga_harness.sandbox import eval_expression, extract_code  # noqa: E402
from mock_env import TOOLS, CoinGame, Runner  # noqa: E402
from mock_llm import COACH_REPLY, Handler, start_server  # noqa: E402


def test_parse_and_format_roundtrip():
    ops = parse_program("hold ArrowRight 500; hold right+up 300; clicks 480 520 15; tap space 3; hold w+Mouse 610 340")
    assert [o["op"] for o in ops] == ["hold", "hold", "clicks", "tap", "hold"]
    assert ops[1]["keys"] == ["ArrowRight", "ArrowUp"]
    assert ops[4]["buttons"] == ["left"] and ops[4]["xy"] == (610, 340)
    assert parse_program(fmt_program(ops)) == ops


def test_parse_picks_act_line():
    assert parse_program("SCREEN: x\nACT: click 10 20")[0] == {"op": "click", "xy": (10, 20), "b": "left"}
    assert parse_program("garbage words") == []


def test_compiler_sequence_and_crop_mapping():
    table = ToolTable(TOOLS)
    comp = Compiler(800, 600, table, box=(80, 100, 720, 500), trail_hold_ms=1600)
    a = comp.compile(parse_program("tap Enter; hold ArrowRight"))
    assert a.tool == "sequence"
    steps = a.params["steps"]
    assert steps[-1]["duration_ms"] == 0 and steps[-2]["keys"] == ["ArrowRight"]
    assert comp.committed_ms == 110            # the open hold is not committed
    c = Compiler(800, 600, table, box=(80, 100, 720, 500)).compile(parse_program("click 0 999"))
    assert c.tool == "click" and c.params == {"x": 80, "y": 499}


def test_controller_sandbox_rejects_unsafe_code():
    assert compile_controller("import math\ndef control(s):\n    return ''")[0] is not None  # allowed import dropped
    assert compile_controller("import os\ndef control(s):\n    return ''")[0] is None
    assert compile_controller("def control(s):\n    while True:\n        pass")[0] is None
    assert compile_controller("def control(s):\n    return open('x').read()")[0] is None
    assert compile_controller("def control(s):\n    return s.__class__")[0] is None
    fn, err = compile_controller(extract_code(COACH_REPLY.split("CODE:", 1)[1], "control"))
    assert fn is not None, err


def test_query_sandbox():
    mem = GameMemory()
    for i in range(5):
        e = mem.add_input(i, f"tap {'Enter' if i % 2 else 'Space'}", "actor", "abc")
        e["change"] = 0.1 * i
    assert eval_expression("count('tap Enter')", mem.env()) == "2"
    assert eval_expression("effect('tap Space')", mem.env()) == "0.2"
    assert "not allowed" in eval_expression("__import__('os')", mem.env())


def test_fields_and_crop():
    f = parse_fields(COACH_REPLY)
    assert f["MODE"] == "live" and f["ACT"].startswith("hold") and "QUERY" in f
    g = CoinGame()
    im = Image.open(__import__("io").BytesIO(g.render())).convert("RGB")
    box = P.content_box(im)
    assert box is not None and 70 <= box[0] <= 90 and 490 <= box[3] <= 510


def test_tracker_finds_player():
    tr = P.Tracker()
    x = 100
    for i in range(30):
        view = np.zeros((128, 256, 3), np.int16) + 20
        d = 1 if (i // 4) % 2 == 0 else -1
        x += 6 * d
        view[60:70, x:x + 10] = (80, 160, 255)
        view[10:14, 200:204] = (250, 250, 250)          # a static HUD dot
        tr.update(view, i * 0.2, "hold ArrowRight" if d > 0 else "hold ArrowLeft")
    me = tr.me()
    assert me is not None and abs(me.y - 507) < 40


def test_agent_end_to_end_with_mock_server():
    srv, url = start_server()
    Handler.calls.clear()
    cfg = HarnessConfig.preset_kaggle(base_url=url, model="mock")
    cfg.coach_every_s = 4.0
    cfg.explore_min_s = 5.0         # a short explore phase: code waits, passes its test, then plays
    agent = HarnessAgent(cfg)
    try:
        score = Runner(agent, CoinGame(seed=1), seconds=20.0).run()
    finally:
        srv.shutdown()
    coach_calls = [c for c in Handler.calls if "You are the coach" in c["messages"][0]["content"]]
    assert coach_calls, "the coach was never asked"
    assert agent.mem.log, "no inputs were logged"
    srcs = {e["src"] for e in agent.mem.log}
    assert "probe" in srcs and "ctl" in srcs, srcs
    assert agent.mem.query_result, "the coach's QUERY was not answered"
    assert score >= 1, f"the controller should collect at least one coin, got {score}"


def test_actor_path_and_probe_plan():
    srv, url = start_server()
    Handler.calls.clear()
    cfg = HarnessConfig.preset_kaggle(base_url=url, model="mock")
    cfg.controller_enabled = False
    agent = HarnessAgent(cfg)
    try:
        Runner(agent, CoinGame(seed=2), seconds=12.0).run()
    finally:
        srv.shutdown()
    srcs = [e["src"] for e in agent.mem.log]
    probes = [e["cmd"] for e in agent.mem.log if e["src"] == "probe"]
    assert any("ArrowLeft" in p for p in probes) and any("Enter" in p for p in probes), probes
    assert "actor" in srcs, srcs
    actor_calls = [c for c in Handler.calls if "You are the coach" not in c["messages"][0]["content"]]
    assert actor_calls and actor_calls[0]["max_tokens"] == 56 and actor_calls[0]["stop"] == ["\n"]


def test_openai_body_drops_unsupported_params():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from gga_harness.config import LLMEndpoint
    from gga_harness.llm import ChatClient
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            if "reasoning_effort" in body:
                data = b'{"error": {"message": "Unsupported parameter: reasoning_effort"}}'
                self.send_response(400)
            else:
                data = json.dumps({"choices": [{"message": {"content": "tap Enter"}, "finish_reason": "stop"}]}).encode()
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = ChatClient(LLMEndpoint(base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", api_key="k",
                                   model="m", provider="openai", reasoning_effort="minimal"))
        r = c.chat([{"role": "user", "content": "hi"}])
    finally:
        srv.shutdown()
    assert r.text == "tap Enter"
    assert "max_completion_tokens" in seen[0] and "reasoning_effort" not in seen[-1]


def test_unstick_escapes_a_screen_that_ignores_the_model():
    class ClickToStart(CoinGame):
        def tick(self, keys, clicks):
            if not self.started:
                if clicks:
                    self.started = True
                return
            super().tick(keys, clicks)

    srv, url = start_server()
    Handler.calls.clear()
    cfg = HarnessConfig.preset_kaggle(base_url=url, model="mock")
    cfg.controller_enabled = False
    cfg.probe_enabled = False
    agent = HarnessAgent(cfg)
    game = ClickToStart(seed=4)
    try:
        Runner(agent, game, seconds=15.0).run()
    finally:
        srv.shutdown()
    assert any(e["src"] == "unstick" for e in agent.mem.log)
    assert game.started


def test_trace_report(tmp_path):
    import json

    from gga_harness.report import load, summarize
    srv, url = start_server()
    cfg = HarnessConfig.preset_kaggle(base_url=url, model="mock")
    cfg.log_dir = str(tmp_path)
    agent = HarnessAgent(cfg)
    try:
        Runner(agent, CoinGame(seed=6), seconds=8.0).run()
    finally:
        agent.close()
        srv.shutdown()
    game = tmp_path / "game_00"
    recs = load(game / "trace.jsonl")
    kinds = {r["kind"] for r in recs}
    assert {"game_start", "step", "input", "input_result", "llm", "coach_apply", "controller", "query",
            "frame", "game_end"} <= kinds, kinds
    coach = next(r for r in recs if r["kind"] == "llm" and r["role"] == "coach")
    assert coach["prompt"] and coach["reply"] and coach["images"] and (game / coach["images"][0]).exists()
    assert all("seq" in r and "wall" in r for r in recs)
    summary = json.loads((game / "summary.json").read_text())
    assert summary["coach_replies"] >= 1 and summary["inputs_by_source"]
    assert json.loads((tmp_path / "run.json").read_text())["config"]["actor"]["model"] == "mock"
    assert len(json.loads((tmp_path / "run_summary.json").read_text())) == 1
    s = summarize(game / "trace.jsonl")
    assert s["inputs_by_source"].get("probe") and s["score_readings"] and s["llm_latency_s"]["coach"]["n"] >= 1


def test_unlabeled_controller_block_is_used_and_restart_guard():
    cfg = HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="mock")
    agent = HarnessAgent(cfg)
    reply = ("SCREEN: x\nSCORE: 1\nLEARNED: y\nPLAN: z\nMODE: live\nACT: wait 100\n"
             "```python\ndef control(s):\n    return 'hold ArrowLeft' if type(s.t) is float else ''\n```")
    agent._apply_advice(reply, 5.0, allow_actions=True)
    assert agent.ctl is not None and agent.ctl.on, "a bare python block after ACT must start the controller"
    agent.restart_keys = {"r"}
    ops = parse_program("tap r; hold ArrowUp 200")
    assert [o["op"] for o in agent._guard_restart(ops, 10.0, "ctl")] == ["tap", "hold"]   # first one passes
    assert [o["op"] for o in agent._guard_restart(ops, 12.0, "ctl")] == ["hold"]          # held back
    assert agent.restart_blocked == 1
    assert [o["op"] for o in agent._guard_restart(ops, 12.0, "coach")] == ["tap", "hold"]  # the coach may restart
    assert len(agent._guard_restart(ops, 31.0, "ctl")) == 2


def test_keyboard_turns_mode_and_controller_memory_carry_over():
    agent = HarnessAgent(HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="mock"))
    agent._apply_advice("SCREEN: grid\nMODE: turns\nACT: tap ArrowDown; tap ArrowRight\nCODE: none", 3.0, True)
    assert agent.turn_hold and [o["op"] for o in agent.turn_ops] == ["tap", "tap"]
    agent._apply_advice("SCREEN: grid\nMODE: turns\nACT: hold ArrowRight 800\nCODE: none", 4.0, True)
    assert not agent.turn_hold                      # holds still play live
    agent._apply_advice("MODE: live\nACT: wait 100\nCODE:\n```python\ndef control(s):\n    s.mem['n'] = s.mem.get('n', 0) + 1\n    return ''\n```", 5.0, True)
    agent.ctl.mem["seen"] = 7
    agent._apply_advice("MODE: live\nACT: wait 100\nCODE:\n```python\ndef control(s):\n    return 'hold ArrowLeft'\n```", 6.0, True)
    agent._ctl_dequeue(40.0)                        # the new code waits for the first version's trial
    assert agent.ctl.mem.get("seen") == 7 and "ArrowLeft" in agent.ctl.src


def test_score_value_parsing():
    from gga_harness.strategy import score_value
    assert score_value("1,250") == 1250
    assert score_value("$3,550 (best $4,000)") == 3550
    assert score_value("Score: 46, best 93") == 46
    assert score_value("4:05 survived") == 245
    assert score_value("?") is None and score_value("") is None and score_value("no number") is None
    assert score_value("12.5 m") == 12.5


def test_known_screen_is_left_at_once():
    _known_screen_case(overlay=False)


def test_known_screen_drawn_over_the_same_background():
    """Run 2: Off Line's title is text on the game's own background (mean change 0.03, under the scene
    threshold); the changed-pixel share still marks it as a transition."""
    _known_screen_case(overlay=True)


def _known_screen_case(overlay: bool):
    """A title screen that comes back after every death: once an input has left it, the harness replays that
    input itself instead of waiting for a model (here there is no model at all)."""
    import io
    from PIL import Image, ImageDraw
    from mock_env import CoinGame, Runner

    class DyingGame(CoinGame):
        def __init__(self):
            super().__init__(seed=3)
            self.play_frames, self.deaths, self.restarts = 0, [], []

        def tick(self, keys, clicks):
            was = self.started
            if not self.started:
                self.started = "Space" in keys            # only Space leaves the title screen
            else:
                super().tick(keys, clicks)
            if self.started and not was:
                self.restarts.append(self.frame)
            if self.started:
                self.play_frames += 1
                if self.play_frames >= 80:            # dies after 4 s of play
                    self.started, self.play_frames = False, 0
                    self.deaths.append(self.frame)
            self.frame = getattr(self, "frame", 0) + 1

        def render(self):
            if self.started:
                return super().render()
            if overlay:                                               # big letters on the game background
                im = Image.new("RGB", (self.W, self.H), (30, 30, 36))
                d = ImageDraw.Draw(im)
                for i in range(7):
                    d.rectangle((90 + i * 90, 200, 150 + i * 90, 330), fill=(60, 140, 230))
            else:
                im = Image.new("RGB", (self.W, self.H), (230, 230, 240))   # a title screen unlike the game
            ImageDraw.Draw(im).text((330, 380), "PRESS SPACE", fill=(0, 0, 0))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=80)
            return buf.getvalue()

    cfg = HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="none")
    agent = HarnessAgent(cfg)
    game = DyingGame()
    game.frame = 0
    Runner(agent, game, seconds=40.0, realtime=False).run()
    esc = [e for e in agent.mem.log if e["src"] == "escape"]
    assert esc, "the known title screen was never replayed"
    assert agent.escapes.items and agent.escapes.items[0]["ok"] >= 1
    # after the escape is known, each death is followed by a restart within ~1.5 s (30 frames)
    late = [d for d in game.deaths if d > game.deaths[1]] if len(game.deaths) > 2 else []
    assert late
    for d in late:
        nxt = [r for r in game.restarts if r > d]
        assert nxt and nxt[0] - d <= 30, (d, nxt[:1])


def test_controller_versions_revert_and_fallback():
    from gga_harness.strategy import ControllerLibrary
    cfg = HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="none")
    agent = HarnessAgent(cfg)
    good = "CODE:\n```python\ndef control(s):\n    return 'hold ArrowRight'\n```"
    bad = "CODE:\n```python\ndef control(s):\n    return 'hold ArrowLeft' if s.t < 1 else 1/0\n```"
    agent._ctl_advice(good, 10.0)
    assert agent.ctl.version == 1
    agent.ctl_lib.get(1)["readings"] += [(12.0, 5.0), (40.0, 30.0)]
    agent._ctl_advice(bad, 45.0)
    assert agent.ctl.version == 2 and agent.ctl_lib.seconds(agent.ctl_lib.get(1), 45.0) == 35.0
    agent._ctl_stop("error: ZeroDivisionError", 47.0)       # v2 broke after 2 s -> back to v1
    assert agent.ctl is not None and agent.ctl.version == 1 and agent.ctl.on
    assert agent.ctl_lib.get(2).get("broken")
    agent._ctl_advice("CODE: revert v2", 50.0)
    assert agent.ctl.version == 2
    table = agent.ctl_lib.table(60.0)
    assert "v1:" in table and "best 30" in table and "v2 (running)" in table
    assert isinstance(ControllerLibrary().table(0.0), str)


def test_new_controller_code_waits_for_the_running_trial():
    cfg = HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="none")
    agent = HarnessAgent(cfg)
    a = "CODE:\n```python\ndef control(s):\n    return 'hold ArrowRight'\n```"
    b = "CODE:\n```python\ndef control(s):\n    return 'hold ArrowLeft'\n```"
    agent._ctl_advice(a, 10.0)
    agent._ctl_advice(b, 15.0)                 # v1 has played 5 s: b is queued
    assert agent.ctl.version == 1 and agent.ctl_queued is not None
    agent._ctl_dequeue(25.0)
    assert agent.ctl.version == 1
    agent._ctl_dequeue(10.0 + cfg.ctl_min_trial_s + 1)   # v1 has played its trial: b starts
    assert agent.ctl.version == 2 and agent.ctl_queued is None
    agent._ctl_advice(a, 43.0)                 # a is v1 again, queued behind v2's trial
    agent._ctl_advice("CODE: keep", 44.0)      # the coach's latest word wins
    assert agent.ctl_queued is None and agent.ctl.version == 2


def test_restart_is_never_learned_as_a_screen_escape():
    """Run 3: Blarglike's R restarted the level, which looked like 'leaving' a screen; replaying it threw runs away."""
    import numpy as np
    agent = HarnessAgent(HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="none"))
    agent.restart_keys = {"r"}
    assert agent._has_restart(parse_program("tap r; wait 1500"))
    assert agent._has_restart(parse_program("hold R 100"))
    assert not agent._has_restart(parse_program("tap Space; click 500 500"))
    sig = np.zeros((54, 96), dtype=np.float32)
    agent.entry_small, agent.quiet_t = sig, 0.0
    agent.run_entry = {"src": "actor", "cmd": "tap r; wait 1500", "t": 9.8, "_esc": sig}
    agent._escape(10.0, np.ones_like(sig), 1.0, True, 1600, 1000, "k")
    assert agent.escapes.items == []
    agent.run_entry = {"src": "actor", "cmd": "tap Space", "t": 19.8, "_esc": sig}
    agent._escape(20.0, np.ones_like(sig), 1.0, True, 1600, 1000, "k")
    assert [it["cmd"] for it in agent.escapes.items] == ["tap Space"]


def test_controller_resumes_after_a_flash_and_coach_prompt_stays_lean():
    import numpy as np
    agent = HarnessAgent(HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="mock"))
    assert agent.cfg.coach.thinking_budget == 2400 and agent.cfg.coach_live_budget == 1200
    agent._apply_advice("MODE: live\nACT: wait 100\nCODE:\n```python\ndef control(s):\n    return 'hold ArrowLeft'\n```",
                        5.0, True)
    before = np.full((48, 64), 40, np.uint8)
    flash = np.full((48, 64), 250, np.uint8)
    agent.prev_small_before = before
    agent._ctl_stop("scene change", 10.0)
    assert not agent.ctl.on and agent.ctl_pause is not None
    agent._ctl_flash_resume(10.2, flash)               # still white: stays stopped
    assert not agent.ctl.on
    agent._ctl_flash_resume(11.0, before.copy())       # the old screen is back: plays on
    assert agent.ctl.on and agent.ctl_pause is None
    # a real new screen that stays for longer than ctl_flash_s does not resume
    agent._ctl_stop("scene change", 20.0)
    agent._ctl_flash_resume(31.0, before.copy())
    assert not agent.ctl.on
    # bulky sections are repeated only when they change
    assert agent._changed("controls", "a") and not agent._changed("controls", "a") and agent._changed("controls", "b")


def test_explore_phase_holds_code_until_it_ends_and_tests_it_on_recorded_frames():
    import numpy as np
    cfg = HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="mock")
    cfg.explore_frac = 0.2
    agent = HarnessAgent(cfg)
    agent._explore_gate({"remaining_s": 600}, 0.2)
    assert abs(agent.explore_end - 120.2) < 0.5           # 20% of a 10-minute episode
    rng = np.random.default_rng(0)
    for i in range(80):                                   # a dark field with a red square moving right
        v = np.full((64, 64, 3), 20, np.int16)
        v[30:34, i % 60:i % 60 + 4] = (220, 30, 30)
        agent.rec.add(0.5 * i, v)
    good = "MODE: live\nACT: wait 100\nCODE:\n```python\ndef control(s):\n    r = s.find((220, 30, 30))\n    return 'hold ArrowLeft' if r and r[0].x > 500 else 'hold ArrowRight'\n```"
    agent._apply_advice(good, 50.0, True)
    assert agent.ctl is None and agent.ctl_pending is not None, "code must wait for the explore phase"
    assert "TEST on" in agent.ctl_note and "found something on 100%" in agent.ctl_note
    bad = "MODE: live\nACT: wait 100\nCODE:\n```python\ndef control(s):\n    r = s.find((10, 200, 10))\n    return 'hold ArrowLeft' if r else 'hold ArrowRight'\n```"
    agent._apply_advice(bad, 60.0, True)
    assert "rejected" in agent.ctl_note and "found nothing" in agent.ctl_note
    assert "ArrowLeft' if r and" in agent.ctl_pending[0], "a rejected version leaves the pending one alone"
    crash = "MODE: live\nACT: wait 100\nCODE:\n```python\ndef control(s):\n    return s.find((250, 250, 0))[0].x\n```"
    agent._apply_advice(crash, 70.0, True)
    assert "rejected" in agent.ctl_note and "IndexError" in agent.ctl_note
    agent._explore_gate({"remaining_s": 470}, 121.0)
    assert agent.ctl is not None and agent.ctl.on and agent.ctl_pending is None


def test_dry_test_accepts_code_that_uses_lead():
    import numpy as np
    from gga_harness.controller import Recorder, compile_controller, dry_test
    rec = Recorder()
    for i in range(30):
        v = np.full((64, 64, 3), 20, np.int16)
        v[30:34, i:i + 4] = (220, 30, 30)
        rec.add(0.5 * i, v)
    src = ("def control(s):\n    r = s.find((220, 30, 30))\n    if not r:\n        return ''\n"
           "    x, y = s.lead(r[0], 0.3)\n    return f'hold Mouse {x} {y}'\n")
    fn, err = compile_controller(src)
    assert fn is not None, err
    err, report = dry_test(fn, src, rec)
    assert err == "" and "TEST on" in report


def test_challenger_that_scores_below_the_champion_goes_back_to_it():
    cfg = HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="none")
    cfg.explore_frac = 0.0
    agent = HarnessAgent(cfg)
    a = "CODE:\n```python\ndef control(s):\n    return 'hold ArrowRight'\n```"
    b = "CODE:\n```python\ndef control(s):\n    return 'hold ArrowLeft'\n```"
    c = "CODE:\n```python\ndef control(s):\n    return 'hold ArrowUp'\n```"
    agent._ctl_advice(a, 10.0)
    for t, x in ((15, 10), (25, 60), (35, 90)):
        agent.ctl_lib.reading(t, x)
    agent._ctl_judge(41.0)                     # v1 judged: nobody to compare with, it stays
    agent._ctl_advice(b, 42.0)
    assert agent.ctl.version == 2
    for t, x in ((50, 5), (60, 30), (70, 40)):
        agent.ctl_lib.reading(t, x)
    agent._ctl_judge(73.0)                     # v2's best 40 < v1's 90: back to v1, held
    assert agent.ctl.version == 1 and agent.ctl_hold_until > 73.0 and "went back to v1" in agent.ctl_note
    agent._ctl_advice(c, 80.0)                 # new code during the hold waits
    assert agent.ctl.version == 1 and agent.ctl_queued is not None
    agent._ctl_dequeue(90.0)
    assert agent.ctl.version == 1
    agent._ctl_dequeue(agent.ctl_hold_until + 0.1)
    assert agent.ctl.version == 3


def test_replays_that_only_toggle_a_pause_overlay_are_forgotten():
    """Jam run: on a sliding puzzle Escape toggled a pause overlay; both still screens were "known", each replay
    "left" one for the other, and the harness pressed Escape for the rest of the game."""
    import io
    from PIL import Image, ImageDraw
    from gga_harness.commands import parse_program
    from mock_env import CoinGame, Runner

    class Board(CoinGame):
        def __init__(self):
            super().__init__(seed=3)
            self.paused, self.was, self.toggles = False, False, 0

        def tick(self, keys, clicks):
            down = "Escape" in keys
            if down and not self.was:
                self.paused, self.toggles = not self.paused, self.toggles + 1
            self.was = down

        def render(self, paused=None):
            paused = self.paused if paused is None else paused
            im = Image.new("RGB", (self.W, self.H), (30, 30, 36) if paused else (200, 190, 160))
            ImageDraw.Draw(im).rectangle((200, 150, 600, 450), fill=(90, 90, 90) if paused else (240, 240, 240))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=80)
            return buf.getvalue()

    cfg = HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="none")
    cfg.probe_enabled = False
    agent, g = HarnessAgent(cfg), Board()
    seeded = []

    def seed(sig):                               # both screens get Escape as their known way out
        if not seeded:
            seeded.append(1)
            for paused in (False, True):
                from gga_harness import perception as P
                im = Image.open(io.BytesIO(g.render(paused))).convert("RGB")
                agent.escapes.learn(P.small_gray(im), parse_program("tap Escape"), "tap Escape", 0.0)

    orig = agent.escapes.match
    step0 = agent.step

    def step(obs, tools):
        if getattr(agent, "game_started_for_test", False) is False and agent.mem is not None and len(agent.frames) > 3:
            agent.game_started_for_test = True
            seed(None)
        return step0(obs, tools)

    agent.step = step
    Runner(agent, g, seconds=40.0, realtime=False).run()
    assert seeded and g.toggles >= 1
    assert g.toggles <= 6, f"kept toggling: {g.toggles}"


def test_scouts_propose_other_controllers_that_wait_for_their_turn():
    import time
    import types
    import numpy as np
    cfg = HarnessConfig.preset_kaggle(base_url="http://127.0.0.1:9/v1", model="none")
    cfg.scouts, cfg.explore_frac = 2, 0.0
    agent = HarnessAgent(cfg)
    for i in range(30):
        v = np.full((64, 64, 3), 20, np.int16)
        v[30:34, i:i + 4] = (220, 30, 30)
        agent.rec.add(0.5 * i, v)
    seen = []

    def chat(messages, **kw):
        text = messages[-1]["content"][-1]["text"]
        seen.append(text)
        if "ROBUST" in text:
            code = "def control(s):\n    return s.find((1, 2, 3))[0].x"          # crashes on recorded frames
        else:
            code = "def control(s):\n    return 'hold ArrowUp' if int(s.t) % 2 else 'hold ArrowDown'"
        return types.SimpleNamespace(text=f"IDEA: go up\nCODE:\n```python\n{code}\n```", seconds=1.0, usage={},
                                     finish="stop", reasoning="", size=10)

    agent.coach_client = types.SimpleNamespace(chat=chat, ep=cfg.coach)
    assert not agent._scout_due({"remaining_s": 500}, 20.0), "no scouts before the coach wrote a controller"
    agent._ctl_advice("CODE:\n```python\ndef control(s):\n    return 'hold ArrowRight'\n```", 20.0)
    assert not agent._scout_due({"remaining_s": 500}, 21.0) and agent._scout_due({"remaining_s": 500}, 40.0)
    from gga_harness.coach import scout_call
    from gga_harness.prompts import SCOUTS
    user = {"role": "user", "content": [{"type": "text", "text": "now"}]}
    for w, task in zip(agent.scout_workers, SCOUTS):
        w.submit(scout_call, agent.coach_client, "sys", [], user, task, agent.rec, 60, 1.5, tag=agent.epoch, started=40.0)
    t0 = time.time()
    while any(w.busy() for w in agent.scout_workers) and time.time() - t0 < 20:
        time.sleep(0.05)
    agent._poll_scouts(46.0)
    assert user["content"][0]["text"] == "now", "the coach's own message must not change"
    assert len(agent.scout_pool) == 1 and agent.gstats["scouts"]["rejected"] == 1
    lib = agent.ctl_lib
    lib.reading(45.0, 10.0), lib.reading(50.0, 60.0)
    agent._scout_turn(60.0)
    assert agent.ctl.version == 1, "a version that is improving keeps playing"
    lib.reading(78.0, 60.0)
    agent._scout_turn(80.0)
    assert agent.ctl.version == 1, "flat, but in the middle of a run: wait for the run to end"
    agent.scout_last_scene = 81.0
    agent._scout_turn(82.0)
    assert agent.ctl.version == 2 and "different idea" in agent.ctl_note and not agent.scout_pool
    assert "other idea: go up" in lib.table(90.0)
    lib.reading(95.0, 5.0), lib.reading(105.0, 20.0)
    agent._ctl_judge(113.0)
    assert agent.ctl.version == 1, "a worse idea goes back to the best version"
