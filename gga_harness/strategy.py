"""Game-agnostic bookkeeping that turns experience inside one game into faster play.

* ``score_value``: the number in the coach's SCORE reading (no knowledge of what the number means).
* ``EscapeMemory``: screens that appeared after a full scene change and sat still (menus, game over,
  "level complete") are remembered together with the input that left them; when the same screen comes
  back, that input is replayed at once instead of waiting seconds for the models (run 1: 120-180 s of
  10 min were spent on such screens).
* ``ControllerLibrary``: every controller the coach writes is a version; the harness records what the
  score did while each version played, shows the coach that table, and can go back to a better version.

Nothing here knows any game: it only uses screen pixels, the inputs sent and the numbers the coach read.
"""
from __future__ import annotations

import re

import numpy as np

_NUM = re.compile(r"(?<![\w.])[-+]?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")
_CLOCK = re.compile(r"\b(\d{1,2}):([0-5]\d)(?::([0-5]\d))?\b")


def score_value(text: str | None) -> float | None:
    """First number of a SCORE reading ("1,250", "$3,550", "Score: 46 (best 93)", "4:05" -> 245 s)."""
    if not text:
        return None
    s = str(text).strip()
    if not s or s.startswith("?"):
        return None
    c = _CLOCK.search(s)
    m = _NUM.search(s)
    if c and (m is None or c.start() <= m.start()):
        h, mi, se = c.group(1), c.group(2), c.group(3)
        return float(int(h) * 3600 + int(mi) * 60 + int(se)) if se else float(int(h) * 60 + int(mi))
    if m is None:
        return None
    v = float(m.group(1).replace(",", "") + (m.group(2) or ""))
    return -v if m.group(0).lstrip().startswith("-") else v


# ------------------------------------------------------------------------------------------------
# screens that the same input always leaves
# ------------------------------------------------------------------------------------------------
class EscapeMemory:
    MATCH = 0.03         # share of thumbnail pixels allowed to differ for two screens to count as the same
    MAX_FAILS = 2

    def __init__(self, max_items: int = 24):
        self.items: list[dict] = []
        self.max_items = max_items
        self.next_id = 1

    def match(self, small: np.ndarray) -> dict | None:
        best, bd = None, self.MATCH
        for it in self.items:
            if it["sig"].shape != small.shape:
                continue
            d = float((np.abs(it["sig"] - small) > 0.08).mean())
            if d < bd:
                best, bd = it, d
        return best

    def learn(self, sig: np.ndarray, ops: list[dict], cmd: str, t: float) -> dict:
        it = self.match(sig)
        if it is not None:
            if it["cmd"] != cmd:          # a different input left it this time: prefer the latest
                it.update(ops=ops, cmd=cmd, fails=0)
            it["learned"] += 1
            it["t"] = t
            return it
        it = {"id": self.next_id, "sig": sig.copy(), "ops": ops, "cmd": cmd, "uses": 0, "ok": 0, "fails": 0, "learned": 1, "t": t}
        self.next_id += 1
        self.items.append(it)
        del self.items[:-self.max_items]
        return it

    def verdict(self, item: dict, left: bool) -> None:
        if left:
            item["ok"] += 1
            item["fails"] = 0
        else:
            item["fails"] += 1
            if item["fails"] >= self.MAX_FAILS and item in self.items:
                self.items.remove(item)

    def describe(self) -> str:
        if not self.items:
            return ""
        return "; ".join(f"screen #{it['id']} -> {it['cmd'][:40]} (worked {it['ok']}x)" for it in self.items[-6:])


# ------------------------------------------------------------------------------------------------
# controller versions and what the score did under each
# ------------------------------------------------------------------------------------------------
class ControllerLibrary:
    def __init__(self):
        self.versions: list[dict] = []
        self.active: dict | None = None
        self.active_since: float | None = None

    def add(self, src: str, t: float) -> dict:
        for v in self.versions:
            if v["src"] == src:
                return v
        v = {"v": len(self.versions) + 1, "src": src, "created": t, "active_s": 0.0, "readings": [],
             "stops": {}, "errors": 0}
        self.versions.append(v)
        return v

    def get(self, n: int) -> dict | None:
        return next((v for v in self.versions if v["v"] == n), None)

    def start(self, v: dict, t: float) -> None:
        self.stop(t)
        self.active, self.active_since = v, t

    def stop(self, t: float, why: str = "") -> None:
        """End the running version's playing period (paused, replaced or dropped)."""
        if self.active is not None and self.active_since is not None:
            self.active["active_s"] += max(0.0, t - self.active_since)
            if why:
                key = "error" if why.startswith("error") else why.split(":")[0][:30]
                self.active["stops"][key] = self.active["stops"].get(key, 0) + 1
        self.active, self.active_since = None, None

    def flat_for(self, v: dict, t: float) -> float:
        """Seconds since this version's best reading was first reached (its whole play time without readings)."""
        r = v["readings"]
        if len(r) < 2:
            return self.seconds(v, t)
        top = max(x for _, x in r)
        return t - next(tt for tt, x in r if x == top)

    def reading(self, t: float, value: float | None) -> None:
        if self.active is not None and value is not None:
            self.active["readings"].append((round(t, 1), value))

    def seconds(self, v: dict, t: float) -> float:
        extra = t - self.active_since if v is self.active and self.active_since is not None else 0.0
        return v["active_s"] + max(0.0, extra)

    @staticmethod
    def stats(v: dict) -> dict:
        r = [x for _, x in v["readings"]]
        return {"n": len(r), "first": r[0] if r else None, "last": r[-1] if r else None,
                "best": max(r) if r else None, "gain": (r[-1] - r[0]) if len(r) >= 2 else None}

    def best(self, exclude: dict | None = None, min_s: float = 20.0, t: float = 0.0) -> dict | None:
        """Version with the highest score reading after at least ``min_s`` of play (ties: longer play)."""
        cand = [v for v in self.versions if v is not exclude and self.seconds(v, t) >= min_s
                and self.stats(v)["best"] is not None and not v.get("broken")]
        if not cand:
            return None
        return max(cand, key=lambda v: (self.stats(v)["best"], self.seconds(v, t)))

    def table(self, t: float, n: int = 6) -> str:
        if len(self.versions) < 2 and not any(v["readings"] for v in self.versions):
            return ""
        rows = []
        for v in self.versions[-n:]:
            s = self.stats(v)
            sc = (f"score read {s['first']:g} -> {s['last']:g}, best {s['best']:g}" if s["n"] >= 2
                  else f"score read {s['first']:g}" if s["n"] == 1 else "no score read")
            stops = ", ".join(f"{k} x{c}" for k, c in v["stops"].items())
            mark = " (running)" if v is self.active else ""
            if v.get("idea"):
                mark += f" [other idea: {v['idea'][:90]}]"
            rows.append(f"  v{v['v']}{mark}: played {self.seconds(v, t):.0f} s, {sc}" + (f"; stopped: {stops}" if stops else ""))
        return ("CONTROLLER VERSIONS (what the score did while each played; a version needs ~30 s of play to be "
                "judged; `CODE: revert vN` brings an earlier one back):\n" + "\n".join(rows))
