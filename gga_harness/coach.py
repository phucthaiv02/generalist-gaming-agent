"""The coach: a slow, stateful planner conversation for one game (runs on a background thread).

The conversation is append-only between trims so the server can reuse the cached prefix (Franzen's
long-context finding; xz/Zatravkin's persistent sessions).  When it grows past a limit it is cut back to
the last exchanges with a header holding the brief and the journal (NVIDIA's trim summary)."""
from __future__ import annotations

import copy
import re

from .llm import ChatClient, ChatResult

FIELDS = ("SCREEN", "SCORE", "LEARNED", "PLAN", "MODE", "ACT", "CODE", "QUERY", "LESSON")
_FIELD_RE = re.compile(r"^\s*[\*#]*\s*(" + "|".join(FIELDS) + r")\s*[\*]*\s*:\s*(.*)$", re.I)


def parse_fields(text: str) -> dict:
    """One-line fields of a coach reply (CODE keeps only its first line here; see sandbox.extract_code)."""
    out: dict = {}
    for line in (text or "").splitlines():
        m = _FIELD_RE.match(line)
        if m:
            key = m.group(1).upper()
            if key not in out:
                out[key] = m.group(2).strip()
    return out


class Conversation:
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.turns = 0
        self.tokens = 0
        self.trims = 0

    def add(self, user: dict, reply: str, size: int) -> None:
        self.messages += [user, {"role": "assistant", "content": reply}]
        self.turns += 1
        self.tokens = max(self.tokens, size)

    def trim(self, limit: int, keep_pairs: int, header: str) -> bool:
        if self.tokens < limit or len(self.messages) < 2 * (keep_pairs + 1):
            return False
        kept = copy.deepcopy(self.messages[-2 * keep_pairs:])
        for m in kept[:-2]:   # older images go; the text stays
            if m["role"] == "user" and isinstance(m["content"], list):
                m["content"] = [p for p in m["content"] if p.get("type") == "text"]
        first = kept[0]
        if isinstance(first["content"], list):
            for p in first["content"]:
                if p.get("type") == "text":
                    p["text"] = header + "\n\n" + p["text"]
                    break
        else:
            first["content"] = header + "\n\n" + str(first["content"])
        self.messages, self.tokens = kept, 0
        self.trims += 1
        return True


def coach_call(client: ChatClient, system: str, history: list[dict], user: dict,
               thinking_budget: int | None = None) -> tuple[dict, ChatResult]:
    """Run one coach request.  If the reply is cut off inside its reasoning or lacks the format, ask again
    without thinking, handing back the unfinished analysis (NVIDIA's force-act)."""
    messages = [{"role": "system", "content": system}] + history + [user]
    res = client.chat(messages, thinking_budget=thinking_budget)
    if res.text and "SCREEN" in res.text.upper() and res.finish != "length":
        return user, res
    fb = copy.deepcopy(messages)
    last = fb[-1]["content"]
    note = ("\n\nYOUR ANALYSIS SO FAR (unfinished):\n" + (res.reasoning or res.text)[-3000:]
            + "\n\nNow reply in exactly the required format.")
    if isinstance(last, list):
        last[-1]["text"] += note
    else:
        fb[-1]["content"] = str(last) + note
    res2 = client.chat(fb, thinking=False, max_tokens=client.ep.max_tokens)
    res2.usage = res2.usage or res.usage
    return user, res2
