"""HarnessAgent: the GGA ``Agent`` built from ARC-AGI-3 harness ideas, adapted to real time.

``step()`` is called at every decision point (every 200 ms of game time) and never waits for a model:
the actor and the coach run on background threads, and while they think the running input program
keeps playing (``skip``).  No game-specific code: every game, including the four sample games, is
played by the same general loop.
"""
from __future__ import annotations

import io
import logging
import re
import statistics
import time
from collections import Counter, deque

import numpy as np
from PIL import Image

from . import perception as P
from .coach import Conversation, coach_call, parse_fields, scout_call
from .commands import Compiler, fmt_program, norm_key, parse_program, uses_mouse
from .compat import Action, ToolTable, jpeg_bytes, obs_get, refusal_text, was_restarted
from .config import HarnessConfig
from .controller import Controller, Recorder, compile_controller, dry_run, dry_test
from .llm import ChatClient, Worker, user_message
from .memory import GameMemory, RunMemory
from .prompts import RECONSIDER, REFLECT, SCOUTS, SYSTEM_ACT, SYSTEM_COACH
from .sandbox import extract_code
from .effects import EffectLearner
from .strategy import ControllerLibrary, EscapeMemory, score_value
from .tracelog import RunLog

log = logging.getLogger("gga")

# generic probes for a screen that ignores the model's inputs (menus, focus, game over) - not game specific
UNSTICK = ["click 500 500", "tap Enter", "tap Space", "click 500 620", "click 500 760", "tap ArrowDown; tap Enter",
           "click 500 380", "hold ArrowRight 600; tap ArrowUp", "click 500 880", "click 320 500"]
MENU_RE = re.compile(r"title|menu|start screen|splash|press (any key|a key|space|enter|start)|"
                     r"click (to |on )?(start|play|begin|continue)|tap to (start|play)|play button|start button|"
                     r"game ?over|you (died|lose|lost)|try again|retry|continue\?|paused|level (complete|cleared|select)|"
                     r"stage clear|victory|you win|dialog|pop-?up|modal|enter (your )?name|loading", re.I)
ESCAPE_VERDICT_S = 2.5   # a replayed escape that changes no scene within this long counts as failed
EXPLORE_NOTE = ("EXPLORE phase until t={end:.0f}s: no controller plays yet; you and the actor play. Use it to learn "
                "the game with short experiments in ACT: each input alone, approaching or touching each kind of "
                "object, what ends a run and what gives score; write what each one did in LEARNED. You may send "
                "CODE already: it is tested on recorded frames of this game and starts when the phase ends.")
ESCAPE_LEARN_S = 3.0     # a scene change this soon after an input sent from a still, fresh screen credits it
ESCAPE_LOOP_N, ESCAPE_LOOP_S, ESCAPE_OFF_S = 4, 20.0, 60.0   # this many replays within LOOP_S, nothing else happening = a loop
RESTART_EVERY_S = 20.0   # a key the brief names as restart/reset is let through at most this often (ctl/actor)
_K = r"['\"‘’“”]?([A-Za-z0-9]|Space|Enter|Esc(?:ape)?|Backspace|Tab)['\"‘’“”]?"
RESTART_RES = [re.compile(r"(?:press|hit|tap|push)\s+(?:the\s+)?" + _K + r"(?:\s+key)?\s+(?:to|=|:)\s*(?:re-?start|reset|retry|try again|play again|new game)", re.I),
               re.compile(r"(?:re-?start|reset|retry)\w*\s*(?:with|by pressing|using|via|key)?\s*[:=]?\s*" + _K + r"(?:\s+key)?\b", re.I)]


def restart_keys_from(info) -> set:
    """Keys the brief says restart / reset the game (general text parsing, no game knowledge)."""
    from .commands import norm_key
    text = f"{info.get('controls', '')} {info.get('description', '')}"
    keys = set()
    for rx in RESTART_RES:
        for m in rx.finditer(text):
            k = norm_key(m.group(1))
            if k:
                keys.add(k.lower())
    return keys


TURN_SETTLE_S = 0.8
TURN_SETTLE_MAX_S = 3.0


class HarnessAgent:
    def __init__(self, config: HarnessConfig | None = None):
        self.cfg = config or HarnessConfig.from_env()
        if self.cfg.verbose and not log.handlers:
            h = logging.StreamHandler()
            h.setFormatter(logging.Formatter("[gga %(asctime)s] %(message)s", "%H:%M:%S"))
            log.addHandler(h)
            log.setLevel(logging.INFO)
            log.propagate = False
        self.runlog = RunLog(self.cfg.log_dir, self.cfg)
        self.actor_client = ChatClient(self.cfg.actor)
        self.coach_client = ChatClient(self.cfg.coach)
        self.actor_worker = Worker()
        self.coach_worker = Worker()
        self.scout_workers = [Worker() for _ in range(max(0, self.cfg.scouts))]
        self.run = RunMemory(self.cfg.lessons_max)
        self.table, self._tools_id = ToolTable([]), None
        self.game_index = 0
        self.epoch = 0
        self.last_el = float("inf")
        self.desc = None
        self.model_ready = False
        self.errors_in_row = 0
        self._health_t = 0.0
        self._new_game(first=True)

    # =========================================================================================
    # per-game state
    # =========================================================================================
    def _new_game(self, first: bool = False) -> None:
        if not first:
            self._end_game()
            self.game_index += 1
            self.run.games += 1
        self.epoch += 1
        self.glog = self.runlog.game(self.game_index, self.cfg)
        self.mem = GameMemory(self.game_index, self.glog)
        self.gstats = {"modes": Counter(), "inputs": Counter(), "tools": Counter(), "lat": {"actor": [], "coach": []},
                       "llm_errors": Counter(), "stale": Counter(), "ctl_calls": 0, "ctl_errors": 0,
                       "scouts": Counter(), "step_ms": [], "started_wall": time.time()}
        self._logged_start = False
        self.crop = P.Cropper(self.cfg.crop)
        self.tracker = P.Tracker()
        self.convo = Conversation()
        self.notes = ""
        self.frames: deque = deque(maxlen=48)          # (t, jpeg bytes)
        self.ctl_samples: deque = deque(maxlen=3)
        self.rec = Recorder(self.cfg.rec_cap, self.cfg.rec_every_s)
        self.explore_end = None       # game time when controllers may start (set from the episode length)
        self.ctl_pending = None       # (src, fn, t, report): code that passed its test during the explore phase
        self.ctl_hold_until = -1.0    # G: the best version plays untouched until then (new code waits)
        self.ctl_view_now = None
        self.prev_small = None
        self.prev_small_before = None
        self.big_before = None
        self.run_entry = None
        self.next_entry = None
        self.commit_until = -1.0
        self.lat_est = 0.4
        self.win_active = 0.0
        self.frozen = 0
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.last_tool = None
        self.mode = ""
        self.unstick_i = 0
        self.coach_t = None                            # game time of the last coach request
        self.coach_fresh = False                       # no scene change since that request
        self.coach_replies = 0
        self.reflected = False
        self.reconsider_t = -1e9
        self.ctl: Controller | None = None
        self.ctl_note = ""
        self.ctl_prev = self.ctl_cur = None
        self.turn_hold, self.turn_ops, self.turn_until, self.turn_still = False, None, None, 0
        self.probe_queue = None
        self.probe_t0 = None
        self.last_good = None
        self.last_prog_s = 0.0
        self._warm_t = -1e9
        self.restart_keys = None
        self.restart_last_t = -1e9
        self.restart_blocked = 0
        self.escapes = EscapeMemory()
        self.entry_small = None       # the screen as it looked right after the last scene change
        self.quiet_t = 0.0            # last game time the screen moved noticeably
        self.esc_pending = None       # (item, sent at) of a replay waiting for its verdict
        self.esc_recent = []          # (t, id, input) of the latest replays, to notice loops
        self.esc_off_until = -1.0
        self.esc_last_t = -1e9
        self.ctl_lib = ControllerLibrary()
        self.scout_t = -1e9           # game time of the last scout round
        self.scout_pool: list = []    # tested candidates: dict(src, fn, idea, report, t)
        self.scout_last_scene = -1e9
        self.effects = EffectLearner()
        self.ctl_queued = None        # (src, fn, t): new code waiting for the running version's trial to end
        self.ctl_pause = None         # (t, screen before) when a scene change stopped the controller
        self.sent = {}                # what the coach was last shown of each bulky context section
        self.frac_hist = deque(maxlen=50)

    # =========================================================================================
    # public interface
    # =========================================================================================
    def step(self, obs, tools):
        t0 = time.perf_counter()
        self._si = {}
        try:
            action = self._step(obs, tools)
        except Exception as e:  # never crash the game loop
            import traceback
            log.error("agent error: %r", e)
            self.mem.event(self.last_el if self.last_el != float("inf") else 0.0, "agent error",
                           error=repr(e)[:300], traceback=traceback.format_exc()[-2000:])
            action = Action("skip")
        ms = round(1000 * (time.perf_counter() - t0), 2)
        self.gstats["step_ms"].append(ms)
        self.gstats["modes"][self.mode] += 1
        self.glog.write("step", self.last_el, mode=self.mode, tool=action.tool, compute_ms=ms, lat_est=round(self.lat_est, 3),
                        commit_until=round(self.commit_until, 2), frozen=self.frozen, ctl_on=bool(self.ctl and self.ctl.on),
                        turn_hold=self.turn_hold, actor_busy=self.actor_worker.busy(), coach_busy=self.coach_worker.busy(),
                        **self._si)
        return action

    def close(self) -> None:
        self._end_game()

    # =========================================================================================
    # logs
    # =========================================================================================
    def _game_summary(self) -> dict:
        g = self.gstats

        def pct(xs, q):
            xs = sorted(xs)
            return round(xs[min(len(xs) - 1, int(q * len(xs)))], 3) if xs else None
        lat = {r: {"n": len(v), "p50": pct(v, 0.5), "p90": pct(v, 0.9), "max": pct(v, 1.0)} for r, v in g["lat"].items()}
        return {
            "game_index": self.game_index, "brief": self.desc, "game_seconds": None if self.last_el == float("inf") else round(self.last_el, 1),
            "wall_seconds": round(time.time() - g["started_wall"], 1),
            "inputs_by_source": dict(g["inputs"]), "tools": dict(g["tools"]), "modes": dict(g["modes"]),
            "llm_latency_s": lat, "llm_errors": dict(g["llm_errors"]), "stale_or_dropped_replies": dict(g["stale"]),
            "coach_replies": self.coach_replies, "coach_conversation_trims": self.convo.trims,
            "controller_calls": g["ctl_calls"], "controller_errors": g["ctl_errors"],
            "step_compute_ms_p50": pct(g["step_ms"], 0.5), "step_compute_ms_p90": pct(g["step_ms"], 0.9),
            "score_readings": self.mem.scores[-20:], "last_notes": self.notes, "events": self.mem.events[-40:],
            "crop_box": self.crop.box, "lessons_after_game": list(self.run.lessons),
            "controls_learned": self.effects.summary(),
            "scouts": dict(g["scouts"]),
            "known_screens": [{k: it[k] for k in ("id", "cmd", "uses", "ok", "fails", "learned")} for it in self.escapes.items],
            "controller_versions": [{"v": v["v"], "played_s": round(self.ctl_lib.seconds(v, self.last_el if self.last_el != float("inf") else 0.0), 1),
                                     **self.ctl_lib.stats(v), "stops": v["stops"], "broken": bool(v.get("broken"))}
                                    for v in self.ctl_lib.versions],
            "actor_tokens": self.actor_client.stats.summary(), "coach_tokens": self.coach_client.stats.summary(),
        }

    def _end_game(self) -> None:
        if getattr(self, "glog", None) is None or not self._logged_start:
            if getattr(self, "glog", None) is not None:
                self.glog.close()
            return
        t = None if self.last_el == float("inf") else self.last_el
        if self.run_entry is not None:
            self._log_result(self.run_entry, t)
        summary = self._game_summary()
        self.glog.write("game_end", t, **summary)
        self.glog.close(summary)
        self.runlog.add_summary(summary)
        log.info("game %d ended: %ss | inputs %s | coach %d replies | scores %s", self.game_index,
                 summary["game_seconds"], summary["inputs_by_source"], self.coach_replies, summary["score_readings"][-3:])

    def _log_result(self, e: dict, t) -> None:
        self.glog.write("input_result", t, id=e.get("id"), src=e["src"], cmd=e["cmd"], started=e["t"],
                        change=e["change"], active=e["active"], refused=e["refused"], scene=e["scene"],
                        ran_s=None if t is None else round(t - e["t"], 2))

    def _log_llm(self, role: str, got, el: float, req: dict | None, used: str = "") -> None:
        res, err, tag, started = got
        chat = res[1] if role == "coach" and res is not None else res
        if err is not None:
            used = "error"
        elif tag != self.epoch:
            used = "dropped: previous game"
            self.gstats["stale"][role] += 1
        if chat is not None:
            self.gstats["lat"][role].append(chat.seconds)
        req = req or {}
        self.glog.write("llm", el, role=role, model=(self.cfg.actor if role == "actor" else self.cfg.coach).model,
                        requested_t=started, game_delay_s=round(el - started, 2),
                        latency_s=None if chat is None else round(chat.seconds, 3),
                        finish=None if chat is None else chat.finish, usage=None if chat is None else chat.usage,
                        used=used or "yes", error=None if err is None else repr(err)[:500],
                        prompt=req.get("prompt"), images=req.get("images"), n_images=req.get("n_images"),
                        history_messages=req.get("history"), reply=None if chat is None else chat.text,
                        reasoning=None if chat is None else chat.reasoning)

    def _model_error(self, who: str, err: Exception) -> None:
        """After repeated failures, go back to polling the server's health (it may be restarting)."""
        self.errors_in_row += 1
        self.gstats["llm_errors"][who] += 1
        log.warning("%s error (%d in a row): %r", who, self.errors_in_row, err)
        self.mem.event(self.last_el, f"{who} model error", error=repr(err)[:300], in_a_row=self.errors_in_row)
        if self.errors_in_row >= 3 and not (self.actor_client.health() and self.coach_client.health()):
            self.model_ready = False
            self.errors_in_row = 0

    # =========================================================================================
    # core loop
    # =========================================================================================
    def _step(self, obs, tools):
        el = float(obs_get(obs, "elapsed_s", 0.0) or 0.0)
        info = obs_get(obs, "info", None) or {}
        desc = str(info.get("description", ""))
        receipt = obs_get(obs, "last_action", None)
        if was_restarted(receipt) or el < self.last_el - 0.5 or (self.desc is not None and desc != self.desc):
            if self.desc is not None:
                self._new_game()
        self.desc = desc
        self.last_el = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        jpeg = obs_get(obs, "image")
        frame = Image.open(io.BytesIO(jpeg)).convert("RGB")
        W = int(info.get("width") or frame.size[0])
        H = int(info.get("height") or frame.size[1])
        if self.restart_keys is None:
            self.restart_keys = restart_keys_from(info)
        if not self._logged_start:
            self._logged_start = True
            self.glog.write("game_start", el, game_index=self.game_index, info=info, frame_size=frame.size,
                            viewport=(W, H), tools=sorted(self.table.schemas), preset=self.cfg.preset,
                            actor_model=self.cfg.actor.model, coach_model=self.cfg.coach.model,
                            lessons=list(self.run.lessons))
            self.glog.image(frame, "start", quality=85)
            log.info("game %d starts: %s | controls: %s", self.game_index, desc[:120], str(info.get("controls", ""))[:120])
        self.glog.maybe_frame(el, frame)

        # --- change in the interval that just ended, credited to the program that ran in it -------
        small = P.small_gray(frame)
        self.prev_small_before = self.prev_small
        delta = P.mean_change(self.prev_small, small)
        motion = 0.0
        recent = list(obs_get(obs, "frames", None) or [])
        if len(recent) >= 2:
            a, b = jpeg_bytes(recent[0]), jpeg_bytes(recent[-1])
            if a and b:
                motion = P.mean_change(P.small_gray(Image.open(io.BytesIO(a))), P.small_gray(Image.open(io.BytesIO(b))))
        active = max(delta, motion) if self.prev_small is not None else 1.0
        if self.run_entry is not None and self.prev_small is not None:
            e = self.run_entry
            e["change"] = round(max(e["change"] or 0.0, delta), 4)
            e["active"] = round(max(e["active"], active), 4)
        held = self.run_entry["cmd"] if self.run_entry is not None and el - self.run_entry["t"] < 2.0 else None
        if self.next_entry is not None:   # a reply takes effect at the next observation's decision point
            if self.run_entry is not None:
                self._log_result(self.run_entry, el)
            self.run_entry, self.next_entry = self.next_entry, None
            self.lat_est = min(5.0, max(0.2, 0.7 * self.lat_est + 0.3 * (el - self.run_entry["t"])))
            self.commit_until = el + self.run_entry.pop("_commit", 0.0)
        self.win_active = max(self.win_active, active)
        self.turn_still = self.turn_still + 1 if active < self.cfg.frozen_eps else 0
        self.prev_small = small
        skey = P.screen_key(small)

        refused = refusal_text(receipt)
        if refused:
            if self.run_entry is not None:
                self.run_entry["refused"] = refused
            if self.last_tool == "sequence":
                self.seq_refusals += 1
                if self.seq_refusals >= 3:
                    self.use_sequence = False
        elif self.last_tool == "sequence":
            self.seq_refusals = 0

        self.crop.update(frame, W, H)
        scene = self.prev_small_before is not None and delta > self.cfg.big_change
        frac = P.changed_frac(self.prev_small_before, small) if self.prev_small_before is not None else 0.0
        usual = float(np.median(self.frac_hist)) if len(self.frac_hist) >= 5 else 0.0
        trans = self.prev_small_before is not None and (
            scene or frac >= self.cfg.trans_sure
            or (frac >= self.cfg.trans_frac and frac >= self.cfg.trans_ratio * usual + 0.02))
        self.frac_hist.append(frac)
        self._si.update(delta=round(delta, 4), motion=round(motion, 4), active=round(active, 4), scene=scene,
                        frac=round(frac, 4), trans=trans or None, refused=refused or None, screen=skey,
                        crop=self.crop.box)
        if scene:
            self.coach_fresh = False
            if self.run_entry is not None:
                self.run_entry["scene"] = True
            if self.frames and len(self.mem.log) > 2:
                self.big_before = (self.frames[-1][0], self.frames[-1][1], el)
            self.mem.event(el, f"screen changed completely ({100 * delta:.0f}%)")
        self.frames.append((el, jpeg))
        try:
            self.ctl_view_now = P.ctl_view(frame, self.crop.fbox)
            self.ctl_samples.append((el, self.ctl_view_now))
            self.tracker.update(self.ctl_view_now, el, held, scene_change=scene)
            try:
                self.rec.add(el, self.ctl_view_now, self.tracker.me(), self.tracker.static_mask())
            except Exception as e:  # noqa: BLE001
                log.debug("recorder: %r", e)
            for eff in self.effects.observe(P.effect_view(frame, self.crop.fbox), el, held=bool(held)):
                self.glog.write("effect", el, **{({"t": "sent_t", "kind": "effect"}.get(k, k)): v for k, v in eff.items()})
            if self.tracker.prev is not None and not P.still(self.tracker.view, self.tracker.prev):
                px_active = 2 * self.cfg.frozen_eps
                self.win_active = max(self.win_active, px_active)
                if self.run_entry is not None:
                    self.run_entry["active"] = round(max(self.run_entry["active"], px_active), 4)
                self.turn_still = 0
        except Exception as e:  # noqa: BLE001
            log.warning("tracker error: %r", e)
            self.ctl_view_now = None

        # --- known screens: learn which input leaves them, replay it when they come back --------
        act = self._escape(el, small, frac, trans, W, H, skey)
        if act is not None:
            return act

        # --- model availability (local server may still be loading) --------------------------
        if not self.model_ready:
            if time.time() - self._health_t > 3.0:
                self._health_t = time.time()
                self.model_ready = self.actor_client.health() and self.coach_client.health()
            if not self.model_ready:
                self.mode = "no-model"
                if el + self.lat_est < self.commit_until or el - self._warm_t < 1.0:
                    return Action("skip")
                self._warm_t = el
                text = UNSTICK[self.unstick_i % len(UNSTICK)]
                self.unstick_i += 1
                return self._send(parse_program(text), W, H, el, skey, "unstick")

        # --- coach: collect a finished reply, start a new one when needed ----------------------
        self._poll_coach(el)
        if self._coach_due(el, delta, info) and not self.coach_worker.busy():
            self._start_coach(info, el, refused)

        # --- fast tier, in priority order ------------------------------------------------------
        self._explore_gate(info, el)
        self._ctl_judge(el)
        self._ctl_dequeue(el)
        self._poll_scouts(el)
        self._scout_turn(el)
        self._ctl_flash_resume(el, small)
        if self.ctl is not None and self.ctl.on:
            act = self._ctl_step(el, delta, refused, W, H, skey)
            if act is not None:
                return act

        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            if self.coach_t is not None and el - self.coach_t > self.cfg.coach_stale_s + 15:
                self.turn_hold, self.turn_ops = False, None
            elif self.turn_ops:
                ops, self.turn_ops = self.turn_ops, None
                self.mode = "turn"
                act = self._send(ops, W, H, el, skey, "coach")
                self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S
                return act
            else:
                self.mode = "turn-wait"
                return Action("skip")

        if self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05 and not scene and not refused:
            self.mode = "commit"
            return Action("skip")

        probe = self._probe_next(info, el)
        if probe is not None:
            return self._send(probe, W, H, el, skey, "probe")

        if not self.cfg.actor_enabled:
            return Action("skip")
        got = self.actor_worker.take()
        if got is not None:
            res, err, tag, started = got
            # frozen = actor replies in a row during which the screen did not change at all
            self.frozen = self.frozen + 1 if self.win_active < self.cfg.frozen_eps else 0
            self.win_active = 0.0
            self._log_llm("actor", got, el, self.actor_req)
            if err is not None:
                self._model_error("actor", err)
            elif self.frozen >= 6 and self.frozen % 2 == 0 and (MENU_RE.search(self._screen_line()) or self.frozen % 8 == 0):
                self.mode = "unstick"     # generic probes for screens that ignore the model's inputs
                text = UNSTICK[self.unstick_i % len(UNSTICK)]
                self.unstick_i += 1
                self.mem.event(el, "unstick: screen frozen for several replies", frozen=self.frozen, probe=text)
                return self._send(parse_program(text), W, H, el, skey, "unstick")
            elif tag == self.epoch:
                self.errors_in_row = 0
                ops = parse_program(res.text)
                self.mode = "act"
                if not ops and self.frozen < 3 and self.last_good:
                    ops, self.mode = self.last_good, "repeat"
                if ops:
                    return self._send(ops, W, H, el, skey, "actor")
        if not self.actor_worker.busy():
            self._start_actor(frame, info, el, refused, skey)
        self.mode = "think"
        return Action("skip")

    # =========================================================================================
    # known screens (menus, game over, level complete): the input that left one is replayed at once
    # =========================================================================================
    def _fresh_still(self, el) -> bool:
        """The screen is still the one that appeared with the last scene change, and has sat still."""
        return (self.entry_small is not None and self.prev_small is not None
                and P.changed_frac(self.entry_small, self.prev_small) < 0.02
                and el - self.quiet_t >= self.cfg.escape_wait_s)

    def _escape(self, el, small, frac, scene, W, H, skey):
        """``scene`` here is a screen transition (changed_frac based), not only the big mean-change scene."""
        if not self.cfg.escape_enabled:
            return None
        if frac >= self.cfg.escape_still_frac or self.prev_small_before is None:
            self.quiet_t = el
        pend = self.esc_pending
        if pend is not None:
            if scene and el > pend[1]:
                self.escapes.verdict(pend[0], True)
                self.esc_pending = None
                self.mem.event(el, f"known screen #{pend[0]['id']} left with {pend[0]['cmd'][:40]}")
                c = self.ctl                 # the game is back: a controller stopped by the menu plays on
                if c is not None and not c.on and c.stopped in ("frozen screen", "scene change"):
                    c.on, c.renewed, c.errors, c.still = True, el, 0, 0
                    self.ctl_lib.start(self.ctl_lib.get(getattr(c, "version", 0) or 0), el)
                    self.glog.write("controller", el, action="resume", version=getattr(c, "version", None),
                                    note="after known screen")
            elif el - pend[1] > ESCAPE_VERDICT_S + self.lat_est:
                self.escapes.verdict(pend[0], False)
                self.esc_pending = None
                self.mem.event(el, f"replay on known screen #{pend[0]['id']} did nothing", cmd=pend[0]["cmd"],
                               fails=pend[0]["fails"])
        if scene and pend is None and el - self.esc_last_t > 1.0:
            self.esc_recent = []         # the game changed screen by itself (a death, a new level): no loop
        if scene:
            self.scout_last_scene = el
        if scene or self.entry_small is None:
            e = self.run_entry
            if (scene and e is not None and e.get("_esc") is not None and e["src"] != "escape"
                    and el - e["t"] <= ESCAPE_LEARN_S + self.lat_est):
                ops = parse_program(e["cmd"])
                if ops and self._has_restart(ops):
                    # run 3: Blarglike's R (restart) "left" every screen it was pressed on; replayed, it threw
                    # the run away 16 times. A restart is never remembered as the way out of a screen.
                    self.glog.write("escape", el, action="skip_restart", cmd=e["cmd"], src=e["src"])
                    ops = None
                if ops:
                    it = self.escapes.learn(e["_esc"], ops, e["cmd"], el)
                    self.glog.write("escape", el, action="learn", id=it["id"], cmd=e["cmd"], src=e["src"],
                                    learned=it["learned"])
            self.entry_small = small
            return None
        if (self.esc_pending is not None or not self.escapes.items or el - self.esc_last_t < ESCAPE_VERDICT_S
                or not self._fresh_still(el)):
            return None
        if self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05:
            return None
        if el < self.esc_off_until:
            return None
        it = self.escapes.match(small)
        if it is None:
            return None
        self.esc_recent = [r for r in self.esc_recent if el - r[0] <= ESCAPE_LOOP_S
                           and r[2] == it["cmd"].split(";")[0].strip()]      # a toggle: the same input every time
        self.esc_recent.append((el, it["id"], it["cmd"].split(";")[0].strip()))
        if len(self.esc_recent) >= ESCAPE_LOOP_N:
            # Replays in quick succession do not lead back to play: the input only toggles between still screens
            # (a pause overlay on a board that waits for a move). Forget those screens and leave them to the models.
            ids = {r[1] for r in self.esc_recent}
            self.escapes.items = [x for x in self.escapes.items if x["id"] not in ids]
            self.esc_recent, self.esc_off_until = [], el + ESCAPE_OFF_S
            self.mem.event(el, f"known screens {sorted(ids)} forgotten: their replays only went round in circles")
            self.glog.write("escape", el, action="loop", ids=sorted(ids))
            return None
        it["uses"] += 1
        self.esc_pending, self.esc_last_t = (it, el), el
        self.mode = "escape"
        self.glog.write("escape", el, action="replay", id=it["id"], cmd=it["cmd"], uses=it["uses"], ok=it["ok"])
        return self._send(it["ops"], W, H, el, skey, "escape")

    # =========================================================================================
    # sending inputs
    # =========================================================================================
    def _has_restart(self, ops) -> bool:
        for o in ops:
            keys = [o["key"]] if o["op"] == "tap" else (o.get("keys") or []) if o["op"] == "hold" else []
            if any(str(k).lower() in (self.restart_keys or ()) for k in keys):
                return True
        return False

    def _guard_restart(self, ops, el, src):
        """Restarting throws the run's progress away: a key the brief names as restart is let through from the
        controller / actor at most once per RESTART_EVERY_S (run 1: a controller pressed R ~550 times)."""
        if not self.restart_keys or src not in ("ctl", "actor"):
            return ops
        out, hit = [], False
        for o in ops:
            keys = [o["key"]] if o["op"] == "tap" else (o.get("keys") or []) if o["op"] == "hold" else []
            if any(k.lower() in self.restart_keys for k in keys):
                if el - self.restart_last_t < RESTART_EVERY_S:
                    hit = True
                    continue
                self.restart_last_t = el
            out.append(o)
        if hit:
            self.restart_blocked += 1
            if self.restart_blocked in (1, 10, 100) or self.restart_blocked % 500 == 0:
                self.mem.event(el, "restart key held back", src=src, blocked=self.restart_blocked,
                               keys=sorted(self.restart_keys))
        return out

    def _send(self, ops, W, H, el, skey, src):
        ops = self._guard_restart(ops, el, src)
        comp = Compiler(W, H, self.table, self.pointer, self.crop.box, self.cfg.trail_hold_ms, self.cfg.max_program_ms)
        action = comp.compile(ops, self.use_sequence)
        self.last_prog_s = comp.committed_ms / 1000.0
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or "skip"
        if ops:
            try:
                self.effects.on_input(el, cmd, ops)   # every input is an experiment on what the controls do
            except Exception as exc:  # noqa: BLE001
                log.debug("effects: %r", exc)
        e = self.mem.add_input(el, cmd, src, skey if ops else None)
        e["_commit"] = min(self.last_prog_s, self.cfg.commit_max_s) if action.tool == "sequence" else 0.0
        if src in ("actor", "coach") and ops:
            e["_ops"] = ops
        if ops and src != "escape" and self._fresh_still(el):
            e["_esc"] = self.entry_small     # sent from a still screen that appeared with a scene change
        if self.run_entry is not None and self.run_entry.get("_ops") and (self.run_entry["active"] >= self.cfg.frozen_eps):
            self.last_good = self.run_entry["_ops"]
        self.next_entry = e
        e["id"] = len(self.mem.log) - 1
        p = action.params or {}
        size = ({"steps": len(p.get("steps") or []), "total_ms": sum(int(x.get("duration_ms") or 0) for x in p.get("steps") or [])}
                if action.tool == "sequence" else p)
        self.gstats["inputs"][src] += 1
        self.gstats["tools"][action.tool] += 1
        self.glog.write("input", el, id=e["id"], src=src, mode=self.mode, cmd=cmd, tool=action.tool, params=size,
                        committed_s=round(self.last_prog_s, 3), screen=skey)
        return action

    # =========================================================================================
    # start-of-game probe: try each control named in the brief once, so the first coach reply
    # already sees what each input does (affordance discovery, like the ARC-AGI-3 agents' first moves)
    # =========================================================================================
    def _probe_next(self, info, el):
        if not self.cfg.probe_enabled or self.coach_replies > 0:
            return None
        if self.probe_queue is None:
            self.probe_queue = self._probe_plan(info)
            self.probe_t0 = el
        if not self.probe_queue or el - self.probe_t0 > self.cfg.probe_max_s:
            self.probe_queue = []
            return None
        return parse_program(self.probe_queue.pop(0))

    @staticmethod
    def _probe_plan(info) -> list[str]:
        text = f"{info.get('controls', '')} {info.get('description', '')}"
        keys: list[str] = []
        if re.search(r"\barrow", text, re.I):
            keys += ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]
        if re.search(r"\bwasd\b", text, re.I):
            keys += [k for k in "wasd" if k not in keys]
        for tok in re.split(r"[\s,/;:()\[\]]+", text):
            if not tok or len(tok) > 12:
                continue
            k = norm_key(tok)
            if k and (len(k) > 1 or (len(tok) == 1 and tok.isupper())) and k not in keys:
                keys.append(k)
        plan = []
        if re.search(r"mouse|click|tap|drag|aim|cursor|point", text, re.I) or not keys:
            plan.append("click 500 500")
        for k in keys[:7]:
            plan.append(f"hold {k} 250; wait 150")
        return plan

    # =========================================================================================
    # actor
    # =========================================================================================
    def _start_actor(self, frame, info, el, refused, skey) -> None:
        img = P.model_view(frame, self.crop.fbox, self.cfg.img_side, self.cfg.upscale_to, self.cfg.grid_overlay)
        prompt = self._act_prompt(info, el, refused, skey)
        msgs = [{"role": "system", "content": SYSTEM_ACT}, user_message([img], prompt, self.cfg.jpeg_quality)]
        files = [self.glog.image(img, f"actor_t{el:07.1f}")] if self.glog.want_images("actor") else []
        self.actor_req = {"prompt": prompt, "images": files, "n_images": 1}
        self.actor_worker.submit(self.actor_client.chat, msgs, stop=["\n"], tag=self.epoch, started=el)

    def _brief(self, info) -> str:
        # Deliberately ignores title / genre / game_id: only the 4 published sample games carry them, and the
        # agent must play those exactly as it plays the hidden ones.
        parts = [f"Brief: {info.get('description', '')}"]
        parts.append(f"Controls: {info.get('controls', '')}")
        return "\n".join(parts)

    def _time(self, info, el) -> str:
        rem = info.get("remaining_s")
        return f"Game time: {el:.0f} s played" + (f", {float(rem):.0f} s left." if rem is not None else ".")

    def _log_text(self, n: int) -> str:
        rows = []
        for e in self.mem.recent(n):
            ch = "not seen yet" if e["change"] is None else f"{100 * e['change']:.1f}%"
            extra = f" REFUSED: {e['refused'][:60]}" if e["refused"] else ""
            rows.append(f"  t={e['t']:.0f}s [{e['src']}]: {e['cmd'][:90]} -> screen change: {ch}{extra}")
        return "\n".join(rows) if rows else "  (none yet)"

    def _looping(self) -> bool:
        last = self.mem.recent(4)
        if len(last) < 4 or len({e["cmd"] for e in last}) != 1:
            return False
        ch = [e["change"] for e in last if e["change"] is not None]
        return bool(ch) and max(ch) < 0.02

    def _warnings(self, refused, skey) -> str:
        w = []
        if refused:
            w.append(f"The game refused your previous input: {refused}")
        if self.frozen >= 3:
            w.append(f"The screen has not changed for {self.frozen} replies: your inputs are not working. "
                     "Try something different (click a visible button, Enter, Space, other keys).")
        if self._looping():
            w.append("You repeated the same input 4 times with almost no effect. Change it.")
        if self.restart_blocked:
            w.append(f"The restart key ({', '.join(sorted(self.restart_keys))}) was sent {self.restart_blocked} times "
                     f"too often and held back: it is let through at most once every {RESTART_EVERY_S:.0f} s because "
                     "restarting throws the run away. Restart only when the run has clearly ended.")
        dead = self.mem.dead_inputs(skey)
        if dead:
            w.append("On this screen these inputs did nothing: " + " | ".join(d[:60] for d in dead))
        return "\n".join(w)

    def _act_prompt(self, info, el, refused, skey) -> str:
        text = [self._brief(info), self._time(info, el)]
        if self.notes:
            text.append("NOTES from your coach:\n" + self.notes)
        text.append("Recent inputs (oldest first):\n" + self._log_text(4))
        w = self._warnings(refused, skey)
        if w:
            text.append("WARNING: " + w)
        text.append("The screenshot is NOW. Your commands:")
        return "\n".join(text)

    def _screen_line(self) -> str:
        return next((l for l in self.notes.splitlines() if l.upper().startswith("SCREEN")), "")

    # =========================================================================================
    # coach
    # =========================================================================================
    def _coach_due(self, el, delta, info) -> bool:
        if self.coach_t is None:   # first request once the start-of-game probe has run
            return not self.cfg.probe_enabled or self.probe_queue == []
        since = el - self.coach_t
        rem = info.get("remaining_s")
        if not self.reflected and rem is not None and float(rem) < 25:
            return True
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            return (self.turn_ops is None and self.turn_until is not None and el >= self.turn_until
                    and (self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S))
        every = self.cfg.coach_every_ctl_s if self.ctl is not None and self.ctl.on else self.cfg.coach_every_s
        gap = self.cfg.coach_min_gap_s
        return (since >= every or (since >= gap and (self.frozen >= 3 or delta > self.cfg.big_change or self._looping())))

    def _plan_images(self, el) -> list:
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        return [(t, self._view_jpeg(j)) for t, j in chosen + [now]]

    def _view_jpeg(self, j: bytes) -> Image.Image:
        return P.model_view(Image.open(io.BytesIO(j)).convert("RGB"), self.crop.fbox, self.cfg.img_side,
                            self.cfg.upscale_to, self.cfg.grid_overlay)

    def _start_coach(self, info, el, refused) -> None:
        imgs = self._plan_images(el)
        first = self.convo.turns == 0
        if not first:
            imgs = imgs[-2:]
        text = []
        if first:
            text.append(self._brief(info))
            lessons = self.run.text()
            if lessons:
                text.append(lessons)
            journal = self.mem.journal_text(el)
            if journal:
                text.append(journal)
        text.append(self._time(info, el))
        if self.mem.scores:
            text.append("Score readings so far: " + ", ".join(f"{t:.0f}s: {s}" for t, s in self.mem.scores[-6:]))
        text.append("Recent inputs (oldest first):\n" + self._log_text(8))
        w = self._warnings(refused, P.screen_key(self.prev_small))
        if w:
            text.append("WARNING: " + w)
        if self.mem.query:
            text.append(f"QUERY RESULT for `{self.mem.query[:200]}`:\n{self.mem.query_result}")
            self.mem.query = ""
        if self.turn_hold:
            text.append("MODE turns: only your ACT lines play; nothing else touched the game since your last reply.")
        if self._exploring(el):
            text.append(EXPLORE_NOTE.format(end=self.explore_end))
        text.append(self._ctl_brief(el))
        controls = self.effects.describe()
        if controls and (not self.cfg.lean_prompt or self._changed("controls", controls)):
            text.append(controls)
        known = self.escapes.describe()
        if known and (not self.cfg.lean_prompt or self._changed("known", known)):
            text.append("KNOWN SCREENS (the harness presses the input that left them as soon as they come back): " + known)
        bb = self.big_before
        if bb is not None and (self.coach_t is None or bb[2] > self.coach_t):
            try:
                imgs = [(bb[0], self._view_jpeg(bb[1]))] + imgs
                text.append(f"The screen changed completely at t={bb[2]:.0f}s (game over, new level or menu?). "
                            f"The FIRST image is the screen just before that (t={bb[0]:.0f}s): check what ended the run "
                            "or what was completed.")
            except Exception:
                pass
            self.big_before = None
        ages = ", ".join(f"{el - t:.0f} s ago" for t, _ in imgs[:-1])
        diff = P.diff_image(imgs[-2][1], imgs[-1][1]) if len(imgs) >= 2 else None
        if diff is not None:
            text.append(f"Screenshots: {ages + ', ' if ages else ''}and NOW, then a CHANGES image (pixels that changed "
                        "between the last two, in colour; unchanged = dark grey).")
            imgs = imgs + [(el, diff)]
        else:
            text.append(f"Screenshots: {ages + ', ' if ages else ''}and NOW (last).")
        if self.mem.progress_age(el) > self.cfg.reconsider_after_s and el - self.reconsider_t > self.cfg.reconsider_after_s:
            text.append(RECONSIDER)
            self.reconsider_t = el
        rem = info.get("remaining_s")
        if not self.reflected and rem is not None and float(rem) < 25:
            text.append(REFLECT)
            self.reflected = True
        header = (self._brief(info) + "\n" + self.mem.journal_text(el)
                  + "\n(Earlier turns of this game were dropped to save memory; your replies are listed above.)")
        if self.convo.trim(self.cfg.convo_trim_tokens, self.cfg.convo_keep_pairs, header):
            self.mem.event(el, "coach conversation trimmed", trims=self.convo.trims)
        prompt = "\n".join(text)
        user = user_message([im for _, im in imgs], prompt, self.cfg.jpeg_quality)
        history = list(self.convo.messages)
        files = ([self.glog.image(im, f"coach_t{el:07.1f}_{i}") for i, (_, im) in enumerate(imgs)]
                 if self.glog.want_images("coach") else [])
        live = self.ctl is not None and self.ctl.on and not self.turn_hold
        budget = self.cfg.coach_live_budget if live and self.cfg.coach_live_budget > 0 else None
        self.coach_req = {"prompt": prompt, "images": files, "n_images": len(imgs), "history": len(history), "t": el,
                          "ctl_v": getattr(self.ctl, "version", None) if self.ctl is not None and self.ctl.on else None,
                          "thinking_budget": budget}
        self.coach_t = el
        self.coach_fresh = True
        self.coach_worker.submit(coach_call, self.coach_client, SYSTEM_COACH, history, user, budget,
                                 tag=self.epoch, started=el)
        if self._scout_due(info, el):
            self.scout_t = el
            for i, w in enumerate(self.scout_workers):
                if not w.busy():
                    self.gstats["scouts"]["asked"] += 1
                    w.submit(scout_call, self.coach_client, SYSTEM_COACH, history, user, SCOUTS[i % len(SCOUTS)],
                             self.rec, self.cfg.dry_frames, self.cfg.dry_cap_s, self.cfg.coach_live_budget or None,
                             tag=self.epoch, started=el)

    # =========================================================================================
    # scouts: parallel samples of the coach, each asked for a different controller
    # =========================================================================================
    def _scout_due(self, info, el) -> bool:
        """Only in games where the coach itself found a controller worth writing, when nothing is climbing."""
        if not self.scout_workers or not self.cfg.controller_enabled or self.turn_hold or not self.ctl_lib.versions:
            return False
        rem = info.get("remaining_s")
        if (rem is not None and float(rem) < 45) or el - self.scout_t < self.cfg.scout_every_s:
            return False
        if len(self.scout_pool) >= self.cfg.scout_pool:
            return False
        c = self.ctl
        if c is None or not c.on:
            return True
        v = self.ctl_lib.get(getattr(c, "version", 0) or 0)
        return v is None or self.ctl_lib.flat_for(v, el) >= 0.5 * self.cfg.scout_flat_s

    def _poll_scouts(self, el) -> None:
        for w in self.scout_workers:
            got = w.take()
            if got is None:
                continue
            res, err, tag, started = got
            if tag != self.epoch:
                continue
            if err is not None:
                self.gstats["scouts"]["failed"] += 1
                self.glog.write("scout", el, asked=started, error=repr(err)[:300])
                continue
            known = any(v["src"] == res["src"] for v in self.ctl_lib.versions)
            ok = bool(res["fn"]) and not res["err"] and not known
            self.gstats["scouts"]["ok" if ok else "rejected"] += 1
            self.glog.write("scout", el, asked=started, idea=res["idea"], error=res["err"], known=known,
                            report=res["report"], source=res["src"], seconds=res["chat"].seconds,
                            usage=res["chat"].usage)
            if ok:
                self.scout_pool.append(dict(src=res["src"], fn=res["fn"], idea=res["idea"], report=res["report"], t=el))
                del self.scout_pool[:-self.cfg.scout_pool]

    def _scout_turn(self, el) -> None:
        """Give the next candidate its trial, preferably between two runs of the game, never while the running
        version is still in its own trial, being held as the best one, or improving."""
        if not self.scout_pool or self.turn_hold or self.ctl_queued is not None or el < self.ctl_hold_until:
            return
        c = self.ctl
        if c is not None:
            v = self.ctl_lib.get(getattr(c, "version", 0) or 0)
            if v is not None:
                flat = self.ctl_lib.flat_for(v, el)
                if self.ctl_lib.seconds(v, el) < self.cfg.ctl_min_trial_s or flat < self.cfg.scout_flat_s:
                    return
                between = not c.on or el - self.scout_last_scene < 3.0
                if not between and flat < 2 * self.cfg.scout_flat_s:
                    return
        q = self.scout_pool.pop(0)
        v = self.ctl_lib.add(q["src"], el)
        v["idea"] = q["idea"] or "robust variant"
        if self._ctl_install(v, el, "start", q["fn"]):
            self.gstats["scouts"]["played"] += 1
            self.ctl_note = (f"v{v['v']} is a different idea written in parallel ({v['idea'][:160]}); it plays a "
                             f"{self.cfg.ctl_min_trial_s:.0f} s trial. Judge it by the score; answer CODE: keep "
                             f"meanwhile unless it does nothing.\n{q['report']}").strip()

    def _poll_coach(self, el) -> None:
        got = self.coach_worker.take()
        if got is None:
            return
        res, err, tag, started = got
        stale = err is None and tag == self.epoch and el - started > self.cfg.coach_stale_s
        if stale:
            self.gstats["stale"]["coach"] += 1
        self._log_llm("coach", got, el, getattr(self, "coach_req", None),
                      used="stale: notes only" if stale else ("yes" if self.coach_fresh else "notes only: scene changed"))
        if err is not None:
            self._model_error("coach", err)
            return
        self.errors_in_row = 0
        if tag != self.epoch:
            return
        user, chat = res
        self.convo.add(user, chat.text, chat.size)
        self.coach_replies += 1
        f = parse_fields(chat.text)
        log.info("coach t=%.0fs (%.1fs): SCREEN %s | SCORE %s | MODE %s | PLAN %s", el, chat.seconds,
                 f.get("SCREEN", "")[:70], f.get("SCORE", "?")[:20], f.get("MODE", "")[:8], f.get("PLAN", "")[:90])
        self._apply_advice(chat.text, el, allow_actions=self.coach_fresh and not stale)

    def _apply_advice(self, text: str, el: float, allow_actions: bool) -> None:
        f = parse_fields(text)
        before = (self.turn_hold, self.ctl.src if self.ctl else None, bool(self.ctl and self.ctl.on))
        self.mem.add_note(el, f)
        req = getattr(self, "coach_req", None) or {}
        val = score_value(f.get("SCORE"))
        if req.get("ctl_v") and val is not None:
            v = self.ctl_lib.get(req["ctl_v"])
            if v is not None:
                v["readings"].append((round(req.get("t", el), 1), val))
        notes = [f"{k}: {f[k][:450]}" for k in ("SCREEN", "LEARNED", "PLAN") if f.get(k)]
        if notes:
            self.notes = "\n".join(notes)
        if f.get("LESSON"):
            self.run.add(f["LESSON"])
        q = f.get("QUERY", "").strip()
        if q and q.lower() not in ("none", "-", "n/a"):
            self.mem.run_query(q, el)
        if not allow_actions:
            self.glog.write("coach_apply", el, fields=f, allow_actions=False, notes_for_actor=self.notes)
            return
        if self.cfg.controller_enabled:
            self._ctl_advice(text, el)
        mode = (f.get("MODE", "").lower().split() or [""])[0]
        ops = parse_program("ACT: " + f["ACT"]) if f.get("ACT") else []
        busy = self.ctl is not None and self.ctl.on
        taps_only = bool(ops) and len(ops) <= 8 and all(o["op"] == "tap" or (o["op"] == "wait" and o["ms"] <= 600)
                                                        for o in ops) and any(o["op"] == "tap" for o in ops)
        if mode.startswith("turn") and ops and (uses_mouse(ops) or taps_only) and not busy:
            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None
        else:
            self.turn_hold, self.turn_ops, self.turn_until = False, None, None
        self.glog.write("coach_apply", el, fields=f, allow_actions=allow_actions, notes_for_actor=self.notes,
                        turn_hold=self.turn_hold, turn_ops=fmt_program(ops) if self.turn_hold else None,
                        controller_changed=(self.ctl.src if self.ctl else None) != before[1],
                        controller_on=bool(self.ctl and self.ctl.on), query_result=self.mem.query_result if f.get("QUERY") else None,
                        lessons=list(self.run.lessons))

    # =========================================================================================
    # coach-written controllers
    # =========================================================================================
    def _ctl_advice(self, text: str, el: float) -> None:
        m = re.search(r"(?im)^[ \t*#]*CODE[ \t*]*:", text)
        if m:
            rest = text[m.end():]
        elif re.search(r"(?m)^\s*def control\s*\(", text):
            # the model often writes the controller as a bare ```python block after ACT, without "CODE:"
            # (run 1: 39 controllers of one game were silently ignored that way)
            rest = text[text.find("```"):] if "```" in text else text
        else:
            return
        head = rest.strip().lower()
        if "def control" not in rest:
            self.ctl_queued = None          # the coach's latest word replaces queued code
            rv = re.match(r"revert\s*(?:to\s*)?v?(\d+)", head)
            if rv:
                v = self.ctl_lib.get(int(rv.group(1)))
                if v is None:
                    self.ctl_note = f"there is no controller v{rv.group(1)}"
                else:
                    self._ctl_install(v, el, "revert")
                return
            if head.startswith("keep") and self.ctl is not None:
                if not self.ctl.on:
                    self.glog.write("controller", el, action="resume", version=getattr(self.ctl, "version", None))
                    self.ctl_lib.start(self.ctl_lib.get(self.ctl.version), el)
                self.ctl.on, self.ctl.renewed, self.ctl.errors, self.ctl.still = True, el, 0, 0
            elif head.startswith(("none", "no", "stop", "n/a", "-")) and self.ctl_pending is not None:
                self.ctl_pending = None
                self.glog.write("controller", el, action="pending dropped")
            elif head.startswith(("none", "no", "stop", "n/a", "-")) and self.ctl is not None:
                self._ctl_stop("the coach said none", el)
                self.ctl = None
            return
        src = extract_code(rest, "control")
        if self.ctl is not None and self.ctl.src == src:
            if not self.ctl.on:
                self.glog.write("controller", el, action="resume", note="same code")
                self.ctl_lib.start(self.ctl_lib.get(self.ctl.version), el)
            self.ctl.on, self.ctl.renewed, self.ctl.errors, self.ctl.still = True, el, 0, 0
            return
        fn, err = compile_controller(src)
        report = ""
        if fn is not None and (self.cfg.explore_frac > 0 or self.cfg.dry_test):
            err, report = dry_test(fn, src, self.rec, self.cfg.dry_frames, self.cfg.dry_cap_s)
        elif fn is not None:
            err = dry_run(fn, src, list(self.ctl_samples), self.tracker)
        if err:
            self.ctl_note = f"your last controller was rejected: {err}"
            self.mem.event(el, "controller rejected: " + err)
            self.glog.write("controller", el, action="reject", reason=err, source=src)
            log.info("controller rejected at t=%.0fs: %s", el, err)
            return
        if report:
            self.glog.write("controller", el, action="test", report=report)
        if self._exploring(el):
            self.ctl_pending = (src, fn, el, report)
            self.ctl_note = (f"EXPLORE phase: your code passed its test and starts at t={self.explore_end:.0f}s "
                             f"(send new CODE to replace it).\n{report}").strip()
            self.glog.write("controller", el, action="pending", source=src)
            return
        c = self.ctl
        if c is not None and c.on and self.cfg.ctl_min_trial_s > 0:
            cur = self.ctl_lib.get(getattr(c, "version", 0) or 0)
            played = self.ctl_lib.seconds(cur, el) if cur is not None else 1e9
            if el < self.ctl_hold_until:
                self.ctl_queued = (src, fn, el)
                self.ctl_note = (f"v{c.version} is the best version so far and plays untouched until "
                                 f"t={self.ctl_hold_until:.0f}s; your new code (tested) starts then. "
                                 f"Until then answer CODE: keep.\n{report}").strip()
                self.glog.write("controller", el, action="queue", version_running=c.version, source=src, why="hold")
                return
            if played < self.cfg.ctl_min_trial_s:
                # run 2: Off Line went through 26-29 versions of 5-30 s each, none judged on its play
                self.ctl_queued = (src, fn, el)
                self.ctl_note = (f"v{c.version} has played only {played:.0f} s; your new code starts when it has "
                                 f"played {self.cfg.ctl_min_trial_s:.0f} s (or stops)")
                self.glog.write("controller", el, action="queue", version_running=c.version, source=src)
                return
        if self._ctl_install(self.ctl_lib.add(src, el), el, "start", fn) and report:
            self.ctl_note = report

    def _exploring(self, el) -> bool:
        return self.cfg.explore_frac > 0 and self.explore_end is not None and el < self.explore_end

    def _explore_gate(self, info, el) -> None:
        """Set the end of the explore phase once the episode length is known; start the pending code then."""
        if self.cfg.explore_frac <= 0:
            return
        if self.explore_end is None:
            rem = info.get("remaining_s") if isinstance(info, dict) else None
            episode = el + float(rem) if rem is not None else 600.0
            self.explore_end = min(self.cfg.explore_max_s, max(self.cfg.explore_min_s, self.cfg.explore_frac * episode))
            self.glog.write("explore", el, until=round(self.explore_end, 1))
        if self.ctl_pending is not None and el >= self.explore_end:
            src, fn, _, report = self.ctl_pending
            self.ctl_pending = None
            self.mem.event(el, "explore phase over: the controller starts")
            if self._ctl_install(self.ctl_lib.add(src, el), el, "start", fn) and report:
                self.ctl_note = report

    def _ctl_flash_resume(self, el, small) -> None:
        """A hit or explosion flash looks like a scene change; when the old screen is back within ctl_flash_s,
        the controller plays on instead of waiting for the coach."""
        c, p = self.ctl, self.ctl_pause
        if c is None or c.on or p is None or c.stopped != "scene change":
            return
        if el - p[0] > self.cfg.ctl_flash_s:
            self.ctl_pause = None
            return
        if el - p[0] >= 0.4 and P.changed_frac(p[1], small) < 0.15:
            c.on, c.renewed, c.errors, c.still = True, el, 0, 0
            self.ctl_pause = None
            self.ctl_lib.start(self.ctl_lib.get(getattr(c, "version", 0) or 0), el)
            self.mem.event(el, f"controller v{getattr(c, 'version', '?')} resumed after a {el - p[0]:.1f} s flash")
            self.glog.write("controller", el, action="resume", version=getattr(c, "version", None), note="after flash")

    def _ctl_judge(self, el) -> None:
        """G (champion/challenger): when a new version has played its trial, compare its best score reading with
        the best earlier version's; if it is lower, go back to that one and let it play untouched for a while."""
        if not self.cfg.ctl_judge:
            return
        c = self.ctl
        if c is None or not c.on:
            return
        v = self.ctl_lib.get(getattr(c, "version", 0) or 0)
        if v is None or v.get("judged") or self.ctl_lib.seconds(v, el) < self.cfg.ctl_min_trial_s:
            return
        v["judged"] = True
        mine = self.ctl_lib.stats(v)["best"]
        champ = self.ctl_lib.best(exclude=v, min_s=self.cfg.ctl_min_trial_s, t=el)
        if mine is None or champ is None:
            return
        theirs = self.ctl_lib.stats(champ)["best"]
        self.glog.write("controller", el, action="judge", version=v["v"], best=mine, champion=champ["v"],
                        champion_best=theirs)
        if theirs is not None and mine < theirs:
            if self._ctl_install(champ, el, "revert"):
                self.ctl_hold_until = el + self.cfg.ctl_champ_hold_s
                self.ctl_note = (f"v{v['v']} scored at best {mine:g} in its {self.cfg.ctl_min_trial_s:.0f} s trial, "
                                 f"below v{champ['v']}'s {theirs:g}: the harness went back to v{champ['v']}, which "
                                 f"plays untouched until t={self.ctl_hold_until:.0f}s. Answer CODE: keep until then; "
                                 f"new code you send is tested and waits.")
                self.mem.event(el, f"v{v['v']} lost to v{champ['v']} ({mine:g} < {theirs:g}): back to v{champ['v']}")

    def _ctl_dequeue(self, el) -> None:
        q = self.ctl_queued
        if q is None:
            return
        c = self.ctl
        if c is not None and c.on:
            cur = self.ctl_lib.get(getattr(c, "version", 0) or 0)
            if cur is not None and self.ctl_lib.seconds(cur, el) < self.cfg.ctl_min_trial_s:
                return
            if el < self.ctl_hold_until:
                return
        self.ctl_queued = None
        self._ctl_install(self.ctl_lib.add(q[0], el), el, "start", q[1])

    def _ctl_install(self, v: dict, el: float, how: str, fn=None) -> bool:
        """Run controller version v (new, reverted to, or fallen back on); s.mem carries over."""
        if fn is None:
            fn, err = compile_controller(v["src"])
            if fn is None:
                self.ctl_note = f"v{v['v']} could not be restored: {err}"
                return False
        old_mem = self.ctl.mem if self.ctl is not None else None
        if self.ctl is not None and self.ctl.on:
            self.ctl_lib.stop(el, "replaced")
        self.ctl = Controller(fn, v["src"], el, self.cfg.ctl_slow_s)
        self.ctl.version = v["v"]
        if old_mem:
            self.ctl.mem = old_mem          # a revised controller keeps what the previous one learned
        self.ctl_note = "" if how == "start" else f"{how}: now running v{v['v']}"
        self.ctl_cur = self.ctl_prev = None
        self.ctl_lib.start(v, el)
        self.mem.event(el, f"controller v{v['v']} {how}")
        self.glog.write("controller", el, action=how, version=v["v"], source=v["src"] if how == "start" else None)
        log.info("controller v%d %s at t=%.0fs (%d lines)", v["v"], how, el, v["src"].count("\n") + 1)
        return True

    def _ctl_stop(self, why: str, el: float) -> None:
        c = self.ctl
        if c is None:
            return
        if c.on:
            self.mem.event(el, f"controller stopped after {c.n} calls: {why}")
            self.glog.write("controller", el, action="stop", reason=why, calls=c.n, status=c.status(el))
            log.info("controller stopped at t=%.0fs after %d calls: %s", el, c.n, why)
        c.on, c.stopped = False, why
        self.ctl_cur = self.ctl_prev = None
        self.ctl_pause = (el, self.prev_small_before) if why == "scene change" and self.prev_small_before is not None else None
        v = self.ctl_lib.get(getattr(c, "version", 0) or 0)
        played = self.ctl_lib.seconds(v, el) if v is not None else 0.0
        self.ctl_lib.stop(el, why)
        if why.startswith("error"):
            self.ctl_note = f"your last controller was dropped: {why}"
            self.ctl = None
            if v is not None and self.cfg.ctl_revert and played < self.cfg.ctl_revert_s:
                v["broken"] = True       # a new version that breaks at once: fall back on the best earlier one
                best = self.ctl_lib.best(exclude=v, t=el)
                if best is not None and self._ctl_install(best, el, "fallback"):
                    self.ctl_note = f"v{v['v']} was dropped ({why[:80]}); the harness went back to v{best['v']}"

    def _ctl_step(self, el, delta, refused, W, H, skey):
        c = self.ctl
        why = ("scene change" if delta > self.cfg.big_change else
               "input refused: " + refused[:60] if refused else
               "not renewed by the coach" if el - c.renewed > self.cfg.ctl_max_s else "")
        if not why:
            self.ctl_prev, self.ctl_cur = self.ctl_cur, self.ctl_view_now
            c.still = c.still + 1 if P.still(self.ctl_cur, self.ctl_prev) else 0
            self.frozen, self.win_active = c.still, 0.0
            if c.still >= 8:
                why = "frozen screen"
        if not why and self.ctl_cur is not None:
            line, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.tracker, self.effects.summary())
            self.mode = "ctl"
            self.gstats["ctl_calls"] += 1
            self.gstats["ctl_errors"] += bool(fail)
            self.glog.write("controller", el, action="call", n=c.n, line=line, error=fail or None, ms=c.last_ms,
                            found={str(q): len(b) for q, b in c.last_seen.items()})
            if fail:
                if c.errors < 3:
                    return Action("skip")
                why = "error: " + fail
            elif line.upper().startswith("DONE"):
                why = "it returned DONE"
            elif not line:
                if el - max(c.t0, c.last_t) > 5.0:
                    why = "no command for five seconds"
                else:
                    return Action("skip")
            else:
                ops = parse_program(line)
                single_hold = len(ops) == 1 and ops[0]["op"] in ("hold", "move") and not ops[0].get("ms")
                if line == c.last and ((single_hold and el - c.last_t < 1.0)
                                       or (self.run_entry and el + 0.2 < self.commit_until - 0.05)):
                    return Action("skip")
                c.last, c.last_t = line, el
                return self._send(ops, W, H, el, skey, "ctl")
        if why:
            self._ctl_stop(why, el)
        return None

    def _changed(self, key: str, value) -> bool:
        """Whether a context section differs from what the coach was last shown (and remember it)."""
        if self.sent.get(key) == value:
            return False
        self.sent[key] = value
        return True

    def _ctl_brief(self, el) -> str:
        parts = []
        c = self.ctl
        trouble = (c is None or not c.on or bool(self.ctl_note) or self.coach_replies < 3
                   or self.ctl_queued is not None or self._ctl_stalled(el))
        lean = self.cfg.lean_prompt and not trouble
        try:
            if self.tracker.view is not None and lean:
                parts.append("COLOURS/MOTION: not repeated while the controller plays without trouble (QUERY can show them).")
            elif self.tracker.view is not None:
                parts.append("COLOURS now (approximate rgb, share of the game area, largest blobs as x,y wxh on the "
                             "0-999 grid; static = unchanged for 5 s):\n"
                             + P.palette_text(self.tracker.view, self.tracker.prev, tracker=self.tracker)
                             + ("\n" + mt if (mt := self.tracker.motion_text(self.effects.camera_v)) else ""))
        except Exception as e:  # noqa: BLE001
            log.warning("palette error: %r", e)
        if self.ctl is not None:
            note = f" [{self.ctl_note}]" if self.ctl_note else ""
            head = f"CONTROLLER v{getattr(self.ctl, 'version', '?')}: " + self.ctl.status(el) + note
            if not self.cfg.lean_prompt or trouble or self._changed("ctl_src", self.ctl.src):
                parts.append(head + "\n" + self.ctl.src)
            else:
                parts.append(head + " (code as shown before)")
        else:
            parts.append("CONTROLLER: none" + (f" ({self.ctl_note})" if self.ctl_note else ""))
        table = self.ctl_lib.table(el)
        if table and (not self.cfg.lean_prompt or trouble):
            parts.append(table)              # the ledger only when the running controller is in trouble
        return "\n".join(parts)

    def _ctl_stalled(self, el) -> bool:
        """The running controller has played 25 s or more and its last score readings did not go up."""
        c = self.ctl
        if c is None or not c.on:
            return False
        v = self.ctl_lib.get(getattr(c, "version", 0) or 0)
        if v is None or self.ctl_lib.seconds(v, el) < 25:
            return False
        r = [x for _, x in v["readings"][-3:]]
        return len(r) >= 3 and max(r) <= r[0]
