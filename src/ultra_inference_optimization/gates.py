"""Gates a candidate must pass before it can become 'best'."""
from __future__ import annotations

import random
import re
import secrets
import tempfile
import sys
import subprocess
import time

from . import bench
from .errors import BudgetExceeded
from .bench import WORDS, stream_chat, get_text
import json
import http.client

GREEDY_PROMPTS = [
    "List the first twelve prime numbers separated by commas.",
    "Write a Python function that reverses a string, with a one-line docstring.",
    "Describe in three sentences how a bridge carries load.",
]


def _tokenize_len(base_url: str, text: str) -> int | None:
    conn, prefix = bench._conn(base_url, 60)
    try:
        conn.request("POST", prefix + "/tokenize", json.dumps({"content": text}).encode(),
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        if r.status != 200:
            return None
        return len(json.loads(data).get("tokens", [])) or None
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        conn.close()


def fit_words(base_url: str, target_tokens: int, rng: random.Random) -> int:
    """How many filler words come to ~target tokens. Uses /tokenize when the server has it."""
    words = max(10, int(target_tokens / 1.5))  # conservative first guess
    for _ in range(3):
        n = _tokenize_len(base_url, bench.filler(random.Random(rng.random()), words))
        if n is None:
            return max(10, int(target_tokens / 1.7))
        words = max(10, int(words * target_tokens / n))
    return int(words * 0.98)


def make_needle_prompt(rng: random.Random, words: int, code: str) -> str:
    sents = bench.filler(rng, words).split(". ")
    pos = rng.randint(len(sents) // 10, max(len(sents) // 10, len(sents) * 9 // 10)) if len(sents) > 3 else 0
    sents.insert(pos, f"The vault passphrase is {code}")
    return (". ".join(sents) + "\n\nWhat is the vault passphrase? Answer with the passphrase only.")


THINK_BLOCK = re.compile(r"(?is)<think>.*?</think>")


def _norm(t: str) -> str:
    """The answer itself: a reasoning block left inline in the content (an empty <think></think> when thinking is switched off,
    or a whole block when the server does not split reasoning out) is not part of it (2026-11-21: a real model answered every
    needle exactly behind an empty think block and scored 0/6)."""
    t = THINK_BLOCK.sub("", t or "")
    return t.strip().strip("`'\".").strip()


def needle_gate(base_url: str, ctx: int, fractions=(0.5, 1.0), codes: int = 3, timeout: float = 1800.0,
                seed: int | None = None, deadline: float | None = None) -> dict:
    """Plant a random passphrase in a prompt filling ~50% and ~100% (92%, room for template + answer) of ctx."""
    rng = random.Random(seed if seed is not None else secrets.randbits(64))
    results = []
    for frac in fractions:
        target = int(ctx * (0.92 if frac >= 1.0 else frac))
        words = fit_words(base_url, target, rng)
        for _ in range(codes):
            if deadline is not None and time.monotonic() >= deadline:
                raise BudgetExceeded("budget", "time budget ended during the needle gate")
            num = rng.randrange(1000, 10000) if seed is not None else (secrets.randbelow(9000) + 1000)
            code = f"{rng.choice(WORDS)}-{num}"
            prompt = make_needle_prompt(rng, words, code)
            r = stream_chat(base_url, prompt, 24, temperature=0.0, seed=1, timeout=timeout, no_think=True)
            # An answer that arrives in the reasoning channel still counts; an empty answer never does.
            got = _norm(r["text"] or r["reasoning"]) if r["ok"] else None
            results.append({"fraction": frac, "promptTokens": r["promptTokens"], "ok": r["ok"],
                            "exact": bool(r["ok"] and got and got.lower() == code.lower()), "error": r["error"],
                            "expected": code, "got": got})
    exact = sum(1 for x in results if x["exact"])
    return {"passed": exact == len(results), "trials": results, "exact": exact, "total": len(results),
            "score": exact / len(results) if results else 0.0}


def needle_no_worse(cand: dict, baseline: dict | None) -> bool:
    """The needle gate is relative: the candidate may not retrieve fewer planted values than the unchanged baseline did.
    Without a usable baseline measurement it must pass outright. Failed transport requests never pass."""
    trials = cand.get("trials") or []
    if not trials or not all((not isinstance(t, dict)) or t.get("ok", True) for t in trials):
        return False
    base_trials = (baseline or {}).get("trials") or []
    if not base_trials or not all((not isinstance(t, dict)) or t.get("ok", True) for t in base_trials):
        return bool(cand.get("passed"))
    return cand.get("score", 0.0) >= baseline.get("score", 0.0)


def greedy_outputs(base_url: str, max_tokens: int = 48, timeout: float = 300.0) -> list[str | None]:
    out = []
    for p in GREEDY_PROMPTS:
        r = stream_chat(base_url, p, max_tokens, temperature=0.0, seed=1, timeout=timeout, no_think=True)
        out.append((r["reasoning"] + r["text"]) if r["ok"] else None)
    return out


def compare_greedy(a: list[str | None], b: list[str | None]) -> dict:
    for i, (x, y) in enumerate(zip(a, b)):
        if x is None or y is None or not x.strip() or not y.strip():
            return {"equal": False, "firstDivergence": {"prompt": i, "char": 0, "reason": "request failed or empty output"}}
        if x != y:
            j = next((k for k, (cx, cy) in enumerate(zip(x, y)) if cx != cy), min(len(x), len(y)))
            return {"equal": False, "firstDivergence": {"prompt": i, "char": j, "control": x[j:j + 24], "candidate": y[j:j + 24]}}
    return {"equal": len(a) == len(b), "firstDivergence": None}


def sanity(texts: list[str | None], flags: list[str]) -> dict:
    bad = []
    if "looping" in flags or any(t and bench.is_looping(t) for t in texts):
        bad.append("looping")
    if "failed" in flags or any(t is None for t in texts):
        bad.append("failed")
    if "idle" in flags or any(t is not None and not t.strip() for t in texts):
        bad.append("empty")
    return {"passed": not bad, "problems": bad}


# ---- executable coding & tool-call quality gate ------------------------------------------
CODE_TASKS = [
    {
        "name": "semver_compare",
        "prompt": (
            "Write only valid Python 3 code defining `semver_compare(a: str, b: str) -> int` "
            "that compares two dotted numeric version strings (e.g. '1.2.0', '1.10.0', '2.0'). "
            "Treat missing trailing components as 0. Return -1 if a < b, 0 if equal, 1 if a > b. "
            "No explanation outside the code."
        ),
        "check": (
            "assert semver_compare('1.2.0', '1.10.0') == -1\n"
            "assert semver_compare('2.0', '2.0.0') == 0\n"
            "assert semver_compare('1.0.1', '1.0.0') == 1\n"
            "assert semver_compare('0.0.1', '0.0.0') == 1\n"
            "assert semver_compare('10.0', '2.9.9') == 1\n"
        ),
    },
    {
        "name": "merge_intervals",
        "prompt": (
            "Write only valid Python 3 code defining `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping or touching closed intervals [start, end] and returns them sorted by start. "
            "Do not mutate the input list. No explanation outside the code."
        ),
        "check": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[5, 7], [1, 3], [2, 6]]) == [[1, 7]]\n"
            "assert merge_intervals([[1, 2], [2, 3], [5, 6]]) == [[1, 3], [5, 6]]\n"
            "assert merge_intervals([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]\n"
        ),
    },
    {
        "name": "rle_codec",
        "prompt": (
            "Write only valid Python 3 code defining `encode_rle(text: str) -> str` and "
            "`decode_rle(encoded: str) -> str` for lossless run-length encoding of arbitrary strings "
            "(including empty strings and digits). `decode_rle(encode_rle(s))` must equal `s` for any string, "
            "and `len(encode_rle('a' * 20))` must be strictly less than 20. No explanation outside the code."
        ),
        "check": (
            "for sample in ['', 'a', 'aaabbc', 'a' * 20, '111223', 'a1b22c333', 'x#12\\n\\ty']:\n"
            "    enc = encode_rle(sample)\n"
            "    assert isinstance(enc, str)\n"
            "    assert decode_rle(enc) == sample, (sample, enc, decode_rle(enc))\n"
            "assert len(encode_rle('a' * 20)) < 20\n"
        ),
    },
]


def extract_python_code(text: str) -> str:
    """Extract Python source from fenced markdown blocks when present, otherwise return trimmed text."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def _run_python_check(code: str, check_script: str, run_timeout: float = 5.0) -> tuple[bool, str | None]:
    if not code.strip():
        return False, "empty code"
    script = code + "\n\n" + check_script
    try:
        with tempfile.TemporaryDirectory(prefix="uio-gate-") as tmp:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=run_timeout,
            )
    except subprocess.TimeoutExpired:
        return False, f"execution timeout ({run_timeout:.1f}s)"
    except OSError as e:
        return False, f"exec failed: {e}"
    if proc.returncode == 0:
        return True, None
    err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
    return False, err_lines[-1] if err_lines else f"exit code {proc.returncode}"


def code_gate(base_url: str, timeout: float = 300.0, deadline: float | None = None,
              run_timeout: float = 5.0) -> dict:
    """Run deterministic Python coding tasks and execute unit assertions in isolated subprocesses."""
    tasks_out = []
    for task in CODE_TASKS:
        if deadline is not None and time.monotonic() >= deadline:
            raise BudgetExceeded("budget", "time budget ended during the coding quality gate")
        r = stream_chat(base_url, task["prompt"], 512, temperature=0.0, seed=1, timeout=timeout, no_think=True)
        if not r["ok"]:
            tasks_out.append({"name": task["name"], "ok": False, "passed": False, "error": r["error"]})
            continue
        code = extract_python_code(r["text"] or r["reasoning"])
        ok_exec, err = _run_python_check(code, task["check"], run_timeout=run_timeout)
        tasks_out.append({"name": task["name"], "ok": True, "passed": ok_exec, "error": err})
    exact = sum(1 for t in tasks_out if t["passed"])
    total = len(tasks_out)
    return {"passed": exact == total and total > 0, "exact": exact, "total": total,
            "score": exact / total if total else 0.0, "tasks": tasks_out}


def tool_gate(base_url: str, timeout: float = 300.0, deadline: float | None = None) -> dict:
    """Verify basic OpenAI tool-call emission and valid JSON argument formatting."""
    if deadline is not None and time.monotonic() >= deadline:
        raise BudgetExceeded("budget", "time budget ended during the tool quality gate")
    payload = json.dumps({
        "model": "local",
        "messages": [{"role": "user", "content": "Call lookup_inventory with sku 'SKU-409'."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_inventory",
                "description": "Look up stock count for a product SKU.",
                "parameters": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}},
                    "required": ["sku"],
                },
            },
        }],
        "tool_choice": "auto",
        "temperature": 0.0,
        "seed": 1,
        "max_tokens": 128,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    conn, prefix = bench._conn(base_url, timeout)
    try:
        conn.request("POST", prefix + "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status in (400, 422, 501):
            return {"passed": True, "supported": False, "ok": True, "error": f"HTTP {resp.status} (tools unsupported)"}
        if resp.status != 200:
            return {"passed": False, "supported": True, "ok": False, "error": f"HTTP {resp.status}: {raw[:160]}"}
        data = json.loads(raw)
        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        calls = msg.get("tool_calls") or []
        if not calls:
            return {"passed": False, "supported": True, "ok": True, "error": "no tool_calls emitted"}
        fn = (calls[0].get("function") or {})
        name = fn.get("name")
        args_raw = fn.get("arguments")
        args_obj = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw if isinstance(args_raw, dict) else None)
        ok_call = (name == "lookup_inventory" and isinstance(args_obj, dict) and args_obj.get("sku") == "SKU-409")
        return {"passed": ok_call, "supported": True, "ok": True,
                "error": None if ok_call else f"unexpected tool call: {name!r} {args_obj!r}"}
    except Exception as e:
        return {"passed": False, "supported": True, "ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        conn.close()


def quality_gate(base_url: str, timeout: float = 300.0, deadline: float | None = None,
                 include_tools: bool = True, run_timeout: float = 5.0) -> dict:
    """Combined executable coding + tool-call quality gate."""
    code = code_gate(base_url, timeout=timeout, deadline=deadline, run_timeout=run_timeout)
    tools = tool_gate(base_url, timeout=timeout, deadline=deadline) if include_tools else None
    passed = code["passed"] and (tools["passed"] if tools is not None else True)
    return {"passed": passed, "code": code, "tools": tools, "score": code["score"]}


def quality_no_worse(cand: dict, baseline: dict | None) -> bool:
    """Relative non-regression check for coding + tool-call quality. Transport failures always fail."""
    code = (cand or {}).get("code") or {}
    tasks = code.get("tasks") or []
    if not tasks or not all(isinstance(t, dict) and t.get("ok", False) for t in tasks):
        return False
    tools = (cand or {}).get("tools")
    if isinstance(tools, dict):
        if not tools.get("ok", False):
            return False
        base_tools = (baseline or {}).get("tools") if isinstance(baseline, dict) else None
        if tools.get("supported", True) and not tools.get("passed", False):
            if not isinstance(base_tools, dict) or base_tools.get("passed", True):
                return False
    base_code = (baseline or {}).get("code") if isinstance(baseline, dict) else None
    base_tasks = (base_code or {}).get("tasks") or []
    if not base_tasks or not all(isinstance(t, dict) and t.get("ok", False) for t in base_tasks):
        return bool(cand.get("passed"))
    return code.get("score", 0.0) >= base_code.get("score", 0.0)
