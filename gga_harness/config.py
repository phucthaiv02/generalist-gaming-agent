"""Harness configuration. Every field can be set from an environment variable ``GGA_<FIELD>`` (upper case).

Two presets:
* ``openai``  - OpenAI API (or any hosted OpenAI-compatible endpoint); replies take seconds, so programs
                are longer, the actor is asked less often and the controller does more of the fast play.
* ``kaggle``  - local SGLang/vLLM server on the competition GPU (Qwen3.8-Flash-Next); replies take ~0.3 s.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Any


@dataclasses.dataclass
class LLMEndpoint:
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-5.4-mini"
    provider: str = "openai"            # "openai" (hosted API) or "local" (SGLang / vLLM chat template)
    max_tokens: int = 64
    temperature: float | None = None    # None: let the server choose (needed for OpenAI reasoning models)
    reasoning_effort: str | None = None # OpenAI reasoning models: "minimal" / "low" / "medium" / "high"
    thinking: bool = False              # local Qwen: enable the <think> block
    thinking_budget: int = 0            # local Qwen: extra tokens allowed for reasoning
    timeout_s: float = 20.0


@dataclasses.dataclass
class HarnessConfig:
    preset: str = "openai"
    actor: LLMEndpoint = dataclasses.field(default_factory=LLMEndpoint)
    coach: LLMEndpoint = dataclasses.field(default_factory=lambda: LLMEndpoint(max_tokens=1200, timeout_s=90.0))

    # --- timing (game seconds) ---------------------------------------------------------------
    coach_every_s: float = 15.0         # periodic coach request
    coach_min_gap_s: float = 5.0        # minimum gap for event-triggered requests
    coach_every_ctl_s: float = 6.0      # while a controller plays
    coach_stale_s: float = 75.0         # drop coach replies whose request started longer ago than this
    commit_max_s: float = 1.5           # the timed part of a program runs to its end, up to this
    trail_hold_ms: int = 1600           # an open-ended final hold lasts this long (covers the next reply)
    max_program_ms: int = 5000
    actor_enabled: bool = True

    # --- perception ---------------------------------------------------------------------------
    img_side: int = 1024                # long side of screenshots sent to the model
    upscale_to: int = 448               # enlarge tiny game areas up to this long side
    crop: bool = True                   # send only the game area when the page around it is flat
    grid_overlay: bool = True           # faint 0-999 axis grid on screenshots
    jpeg_quality: int = 85
    frozen_eps: float = 0.004           # mean |diff| (0..1) below which the screen counts as unchanged
    big_change: float = 0.22            # scene change threshold

    # --- memory / context ---------------------------------------------------------------------
    journal_n: int = 8
    convo_trim_tokens: int = 44000      # coach conversation is cut back past this many tokens
    convo_keep_pairs: int = 3
    lessons_max: int = 8                # cross-game lessons kept for the whole run
    reconsider_after_s: float = 60.0    # no progress this long -> "reconsider" prompt to the coach

    # --- controller ---------------------------------------------------------------------------
    controller_enabled: bool = True
    ctl_max_s: float = 75.0
    coach_live_budget: int = 0          # local coach: reasoning tokens while a controller plays (0 = the usual budget)
    ctl_revert: bool = True             # a new controller that breaks within ctl_revert_s -> back to the best earlier one
    ctl_revert_s: float = 15.0
    # --- known screens (menus, game over, level complete): replay the input that left them --------
    escape_enabled: bool = True
    escape_wait_s: float = 0.6          # the screen must sit still this long before the replay
    escape_still_frac: float = 0.003    # share of changed thumbnail pixels below which the screen is still
    # a screen transition (for known screens): this share of the pixels changed, or ``trans_ratio`` times the
    # usual share of the last ~10 s (busy games change a lot every step)
    trans_frac: float = 0.10
    trans_ratio: float = 4.0
    trans_sure: float = 0.5
    ctl_flash_s: float = 10.0           # a controller stopped by a scene change resumes if the old screen is back within this
    lean_prompt: bool = True            # bulky context (colours, motion, controller code, ledgers) only when it changed or matters
    explore_frac: float = 0.0           # share of the episode played by actor + coach experiments before any controller
    explore_min_s: float = 30.0
    explore_max_s: float = 150.0
    rec_cap: int = 120                  # recorded frames kept to test new controller code on
    rec_every_s: float = 0.5
    dry_frames: int = 60
    dry_cap_s: float = 1.5
    ctl_judge: bool = False             # G: champion/challenger: a new version that scores below the best one after
    ctl_champ_hold_s: float = 25.0      #    its trial goes back to the best; the best then plays this long untouched
    dry_test: bool = False              # test new controller code on recorded frames (always on while explore_frac > 0)
    scouts: int = 0                     # H: extra coach samples asked in parallel for a DIFFERENT controller each
    scout_every_s: float = 25.0         #    at most one round this often
    scout_pool: int = 3                 #    tested candidates waiting for a turn to play
    scout_flat_s: float = 25.0          #    a running version without a better reading for this long may be swapped out
    ctl_min_trial_s: float = 20.0       # new code for a controller that runs fine waits until it has played this long
    ctl_slow_s: float = 0.12

    # --- start-of-game probe -------------------------------------------------------------------
    probe_enabled: bool = True
    probe_max_s: float = 6.0

    # --- logs (see gga_harness/tracelog.py) ----------------------------------------------------
    log_dir: str = ""                   # run folder: run.json, game_XX/trace.jsonl, images/, summary.json ('' = off)
    log_images: str = "coach"           # screenshots saved as sent to the model: "coach", "all" (also actor), "none"
    log_frame_every_s: float = 2.0      # also save a small raw frame this often (0 = never)
    log_steps: bool = True              # one record per decision point (200 ms)
    verbose: bool = False               # human-readable console log (logger "gga")

    # ------------------------------------------------------------------------------------------
    @classmethod
    def preset_openai(cls) -> "HarnessConfig":
        c = cls(preset="openai")
        c.actor = LLMEndpoint(provider="openai", model="gpt-5.4-mini", max_tokens=400,
                              reasoning_effort="minimal", timeout_s=20.0)
        c.coach = LLMEndpoint(provider="openai", model="gpt-5.4", max_tokens=6000,
                              reasoning_effort="low", timeout_s=90.0)
        c.coach_every_s = 20.0
        c.trail_hold_ms = 3000          # replies take seconds: open holds must cover them
        c.commit_max_s = 2.5
        return c

    @classmethod
    def preset_kaggle(cls, base_url: str = "http://127.0.0.1:8001/v1", model: str = "flashnext") -> "HarnessConfig":
        c = cls(preset="kaggle")
        c.actor = LLMEndpoint(base_url=base_url, api_key="none", model=model, provider="local",
                              max_tokens=56, temperature=0.0, thinking=False, timeout_s=15.0)
        c.coach = LLMEndpoint(base_url=base_url, api_key="none", model=model, provider="local",
                              max_tokens=1800, temperature=0.6, thinking=True, thinking_budget=2400,
                              timeout_s=150.0)
        c.coach_every_s = 15.0
        # reasoning floors: 2400 while discovering, 1200 while a controller plays. Runs 2-3 cut 3-6% of coach replies
        # at the token limit (1000 out + 800 thinking left no room for controller code); a public write-up saw the
        # same drop (0.397 -> 0.374) with a 1500 cap.
        c.coach_live_budget = 1200
        c.ctl_judge = True              # G: run F had 17-23 controller versions per real-time game
        c.ctl_min_trial_s = 30.0
        # H (jam logs, 2026-12): the coach stream was idle ~45% of a game, asked only every 15 s while no controller
        # played, and the explore phase (F, G) made that the first 20% of every game. Now it is asked again at once,
        # code may start as soon as it passes its test, and idle GPU time goes to parallel, different candidates.
        # REJECTED in the paired run (Kaggle Version 24: 8 better, 15 worse): the defaults are G's again.
        c.coach_every_s = 15.0
        c.explore_frac = 0.2
        c.dry_test = True
        c.scouts = 0
        c.trail_hold_ms = 1600
        return c

    @classmethod
    def from_env(cls, preset: str | None = None) -> "HarnessConfig":
        preset = (preset or os.environ.get("GGA_PRESET") or "openai").lower()
        if preset == "kaggle":
            c = cls.preset_kaggle(os.environ.get("GGA_BASE_URL", "http://127.0.0.1:8001/v1"),
                                  os.environ.get("GGA_MODEL", "flashnext"))
        else:
            c = cls.preset_openai()
            key = os.environ.get("OPENAI_API_KEY", "")
            base = os.environ.get("OPENAI_BASE_URL") or os.environ.get("GGA_BASE_URL") or c.actor.base_url
            for ep in (c.actor, c.coach):
                ep.api_key, ep.base_url = key, base
        _apply_env(c, "GGA_")
        _apply_env(c.actor, "GGA_ACTOR_")
        _apply_env(c.coach, "GGA_COACH_")
        return c


def _coerce(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(float(value))
    if isinstance(current, float):
        return float(value)
    if value.strip().lower() in ("none", "null", ""):
        return None
    try:
        return float(value) if "." in value else value
    except ValueError:
        return value


def _apply_env(obj: Any, prefix: str) -> None:
    for f in dataclasses.fields(obj):
        if dataclasses.is_dataclass(getattr(obj, f.name)):
            continue
        raw = os.environ.get(prefix + f.name.upper())
        if raw is None:
            continue
        cur = getattr(obj, f.name)
        if f.name in ("temperature",):
            setattr(obj, f.name, None if raw.lower() in ("none", "") else float(raw))
        elif f.name in ("reasoning_effort",):
            setattr(obj, f.name, None if raw.lower() in ("none", "") else raw)
        elif isinstance(cur, str) or cur is None:
            setattr(obj, f.name, raw)
        else:
            setattr(obj, f.name, _coerce(raw, cur))
