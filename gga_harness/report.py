"""Read back the run logs written by ``tracelog`` (``GGA_LOG_DIR``).

    python -m gga_harness.report runs/my_run                 # one block per game
    python -m gga_harness.report runs/my_run --timeline 0    # coach replies, inputs and events of game 0
    python -m gga_harness.report runs/my_run --llm 0         # every model call of game 0 with prompt / reply

    from gga_harness.report import load, summarize
    records = load("runs/my_run/game_00/trace.jsonl")        # list of dicts (pandas.DataFrame(records) works)
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from .coach import parse_fields


def load(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def traces(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(root.rglob("trace.jsonl"))


def summarize(path: str | Path) -> dict:
    recs = load(path)
    by = Counter(r["kind"] for r in recs)
    inputs = Counter(r.get("src") for r in recs if r["kind"] == "input")
    tools = Counter(r.get("tool") for r in recs if r["kind"] == "input")
    modes = Counter(r.get("mode") for r in recs if r["kind"] == "step")
    results = [r for r in recs if r["kind"] == "input_result" and r.get("change") is not None]
    eff = {}
    for src in inputs:
        ch = [r["active"] for r in results if r.get("src") == src]
        if ch:
            eff[src] = {"n": len(ch), "no_effect_share": round(sum(1 for c in ch if c < 0.004) / len(ch), 3)}
    lat = {}
    for role in ("actor", "coach"):
        xs = sorted(r["latency_s"] for r in recs if r["kind"] == "llm" and r.get("role") == role and r.get("latency_s") is not None)
        if xs:
            lat[role] = {"n": len(xs), "p50": xs[len(xs) // 2], "p90": xs[min(len(xs) - 1, int(0.9 * len(xs)))],
                         "mean": round(statistics.mean(xs), 3)}
    scores = []
    for r in recs:
        if r["kind"] == "llm" and r.get("role") == "coach" and r.get("reply"):
            sc = parse_fields(r["reply"]).get("SCORE", "")
            if sc and sc != "?":
                scores.append((round(r.get("t") or 0), sc[:30]))
    start = next((r for r in recs if r["kind"] == "game_start"), {})
    last_t = max((r.get("t") or 0.0 for r in recs), default=0.0)
    return {
        "trace": str(path), "brief": (start.get("info") or {}).get("description"), "game_seconds": round(last_t),
        "records": dict(by), "inputs_by_source": dict(inputs), "tools": dict(tools), "modes": dict(modes),
        "input_effect": eff, "llm_latency_s": lat,
        "llm_errors": sum(1 for r in recs if r["kind"] == "llm" and r.get("error")),
        "llm_unused": Counter(r.get("used") for r in recs if r["kind"] == "llm" and r.get("used") != "yes"),
        "score_readings": scores[-10:],
        "controller": Counter(r.get("action") for r in recs if r["kind"] == "controller" and r.get("action") != "call"),
        "controller_calls": sum(1 for r in recs if r["kind"] == "controller" and r.get("action") == "call"),
        "queries": by.get("query", 0),
        "scene_changes": sum(1 for r in recs if r["kind"] == "event" and "screen changed" in (r.get("text") or "")),
        "unstick": inputs.get("unstick", 0),
        "agent_errors": sum(1 for r in recs if r["kind"] == "event" and r.get("text") == "agent error"),
    }


def print_report(root: str | Path) -> None:
    for path in traces(root):
        s = summarize(path)
        print(f"== {path.parent.name}: {s['game_seconds']} s | {str(s['brief'])[:90]}")
        print(f"   inputs {s['inputs_by_source']} | tools {s['tools']}")
        print(f"   modes {s['modes']}")
        print(f"   share of inputs with no visible effect: { {k: v['no_effect_share'] for k, v in s['input_effect'].items()} }")
        print(f"   llm latency {s['llm_latency_s']} | errors {s['llm_errors']} | unused {dict(s['llm_unused'])}")
        print(f"   controller {dict(s['controller'])} ({s['controller_calls']} calls) | queries {s['queries']} "
              f"| scene changes {s['scene_changes']} | agent errors {s['agent_errors']}")
        print(f"   score read by the coach: {s['score_readings'] or 'none'}")


def print_timeline(path: str | Path, steps: bool = False) -> None:
    for r in load(path):
        k, t = r["kind"], r.get("t")
        ts = f"{t:7.1f}s" if isinstance(t, (int, float)) else "       "
        if k == "input":
            print(f"{ts} INPUT  [{r.get('src')}/{r.get('mode')}] {r.get('cmd')}  ({r.get('tool')})")
        elif k == "input_result":
            print(f"{ts}   -> #{r.get('id')} change {r.get('change')} active {r.get('active')}"
                  + (f" REFUSED {r.get('refused')}" if r.get("refused") else "") + (" SCENE" if r.get("scene") else ""))
        elif k == "llm" and r.get("role") == "coach":
            f = parse_fields(r.get("reply") or "")
            print(f"{ts} COACH  ({r.get('latency_s')}s, {r.get('used')}) SCREEN {f.get('SCREEN', '')[:80]}")
            print(f"           SCORE {f.get('SCORE')} | MODE {f.get('MODE')} | PLAN {f.get('PLAN', '')[:100]}")
            if f.get("LEARNED"):
                print(f"           LEARNED {f['LEARNED'][:160]}")
        elif k == "controller" and r.get("action") != "call":
            print(f"{ts} CTL    {r.get('action')} {r.get('reason') or ''}")
        elif k == "query":
            print(f"{ts} QUERY  {r.get('expr')} => {str(r.get('result'))[:120]}")
        elif k in ("event", "game_start", "game_end"):
            print(f"{ts} {k.upper():6} {r.get('text') or ''}")
        elif k == "step" and steps:
            print(f"{ts} step {r.get('mode')} {r.get('tool')} delta {r.get('delta')} {r.get('compute_ms')}ms")


def print_llm(path: str | Path, role: str | None = None) -> None:
    for r in load(path):
        if r["kind"] != "llm" or (role and r.get("role") != role):
            continue
        print(f"===== t={r.get('t')} {r.get('role')} {r.get('model')} latency {r.get('latency_s')}s used={r.get('used')} "
              f"images={r.get('images') or r.get('n_images')}")
        print("--- prompt ---\n" + str(r.get("prompt")))
        if r.get("reasoning"):
            print("--- reasoning ---\n" + str(r.get("reasoning")))
        print("--- reply ---\n" + str(r.get("reply") if r.get("error") is None else r.get("error")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--timeline", type=int, metavar="GAME")
    ap.add_argument("--llm", type=int, metavar="GAME")
    ap.add_argument("--role", choices=["actor", "coach"])
    ap.add_argument("--steps", action="store_true", help="include every decision point in --timeline")
    a = ap.parse_args()
    files = traces(a.root)
    if a.timeline is not None:
        print_timeline(files[a.timeline], a.steps)
    elif a.llm is not None:
        print_llm(files[a.llm], a.role)
    else:
        print_report(a.root)


if __name__ == "__main__":
    main()
