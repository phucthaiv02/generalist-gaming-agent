"""A small, restricted Python sandbox for code the model writes (controllers and memory queries).

Static checks (no imports beyond math/random, no while loops, no dunder/underscore attributes, no
eval/exec/open...), a reduced set of builtins, and a line budget enforced with ``sys.settrace`` so a
runaway loop cannot freeze a game.  This is a guard against accidents, not a security boundary."""
from __future__ import annotations

import ast
import builtins
import math
import random
import re
import sys

SAFE_BUILTINS = {k: getattr(builtins, k) for k in (
    "abs", "min", "max", "len", "range", "sorted", "enumerate", "zip", "int", "float", "round", "sum", "any",
    "all", "list", "dict", "tuple", "set", "bool", "str", "isinstance", "reversed", "map", "filter", "divmod",
    "pow", "hasattr", "callable", "next", "iter", "ord", "chr", "repr", "format", "frozenset", "slice",
    "Exception", "ValueError", "IndexError", "KeyError", "ZeroDivisionError", "TypeError")}
SAFE_BUILTINS["print"] = lambda *a, **k: None

BAD_NAMES = {"eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "getattr", "setattr",
             "delattr", "breakpoint", "exit", "quit", "help", "memoryview", "type", "object", "super", "dir"}
BAD_NODES = (ast.Import, ast.ImportFrom, ast.While, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom,
             ast.Global, ast.Nonlocal, ast.ClassDef, ast.With, ast.AsyncWith, ast.AsyncFor)
MATH_NAMES = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
IMPORT_OK = re.compile(r"^\s*(import\s+(math|random)(\s+as\s+\w+)?|from\s+(math|random)\s+import\s+[\w\s,*]+)\s*$")
SANDBOX_FILE = "<model-code>"


class Budget(Exception):
    pass


def check(tree: ast.AST) -> str:
    for node in ast.walk(tree):
        if isinstance(node, BAD_NODES):
            return f"{type(node).__name__} is not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"attribute {node.attr} is not allowed"
        if isinstance(node, ast.Name) and (node.id in BAD_NAMES or node.id.startswith("__")):
            return f"{node.id} is not allowed"
    return ""


def run_limited(fn, args=(), max_lines: int = 20000):
    """Call fn(*args) counting only lines of sandboxed code; too many raises Budget inside it."""
    left = [max_lines]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != SANDBOX_FILE:
            return None
        if event == "line":
            left[0] -= 1
            if left[0] < 0:
                raise Budget("too many steps (a loop that does not end?)")
        return tracer
    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        sys.settrace(old)


def strip_source(src: str) -> str:
    return "\n".join(l for l in src.splitlines() if not IMPORT_OK.match(l) and not l.lstrip().startswith("#"))


def compile_function(src: str, name: str, extra_globals: dict | None = None, max_chars: int = 3000):
    """(function, '') or (None, reason)."""
    if not src or f"def {name}" not in src:
        return None, f"no def {name}(...)"
    src = strip_source(src)
    if len(src) > max_chars:
        return None, f"too long ({len(src)} characters)"
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return None, f"syntax error line {e.lineno}: {e.msg}"
    err = check(tree)
    if err:
        return None, err
    g = dict(MATH_NAMES)
    g.update({"__builtins__": SAFE_BUILTINS, "math": math, "random": random})
    g.update(extra_globals or {})
    try:
        run_limited(exec, (compile(tree, SANDBOX_FILE, "exec"), g), 5000)
    except BaseException as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:80]}"
    fn = g.get(name)
    if not callable(fn):
        return None, f"no def {name}(...)"
    return fn, ""


def eval_expression(expr: str, env: dict, max_lines: int = 50000, max_chars: int = 1500) -> str:
    """Evaluate one expression (or a small block ending in an expression) over ``env``; return its repr."""
    expr = strip_source(expr.strip().strip("`"))
    if not expr:
        return "(empty query)"
    try:
        tree = ast.parse(expr, mode="exec")
    except SyntaxError as e:
        return f"syntax error: {e.msg}"
    err = check(tree)
    if err:
        return err
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return "the query must end with an expression"
    last = ast.Expression(tree.body[-1].value)
    body = ast.Module(body=tree.body[:-1], type_ignores=[])
    g = dict(MATH_NAMES)
    g.update({"__builtins__": SAFE_BUILTINS, "math": math})
    g.update(env)
    try:
        run_limited(exec, (compile(body, SANDBOX_FILE, "exec"), g), max_lines)
        val = run_limited(eval, (compile(last, SANDBOX_FILE, "eval"), g), max_lines)
    except BaseException as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:160]}"
    out = repr(val)
    return out if len(out) <= max_chars else out[:max_chars] + f"... ({len(out)} chars)"


def extract_code(text: str, name: str) -> str:
    """The code of ``def name`` in a model reply (after 'CODE:'), without fences or trailing prose."""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        if len(parts) >= 2:
            t = re.sub(r"^\s*(?:python|py)\b", "", parts[1], count=1, flags=re.I)
    lines = [l.rstrip() for l in t.splitlines()]
    idx = next((i for i, l in enumerate(lines) if l.lstrip().startswith(f"def {name}")), None)
    if idx is None:
        return ""
    start = idx
    while start > 0 and re.match(r"^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+)", lines[start - 1]):
        start -= 1   # module-level helpers / constants written just before the function
    field = re.compile(r"^\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|CODE|QUERY|LESSON)\s*\**\s*:", re.I)
    end = next((i for i in range(idx + 1, len(lines)) if field.match(lines[i])), len(lines))
    body = lines[start:end]
    lead = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    body = [l[lead:] for l in body]
    while body and not body[-1].strip():
        body.pop()
    for cut in range(min(12, len(body))):
        src = "\n".join(body[:len(body) - cut]).rstrip()
        try:
            ast.parse(src)
            return src
        except SyntaxError:
            continue
    return "\n".join(body)
