"""Tests for multi-stream concurrency benchmarking/tuning and executable coding + tool-call quality gates."""
import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import support  # noqa: F401
from support import FakeBehavior, FakeEngine, tiny_model
from ultra_inference_optimization import bench, cli, experiment, gates, sysinfo
from ultra_inference_optimization.engines.base import Lever, Variant
from ultra_inference_optimization.errors import Refused
from ultra_inference_optimization.tune import Tuner

GOOD_SEMVER = """```python
def semver_compare(a: str, b: str) -> int:
    pa = [int(x) for x in a.split('.')]
    pb = [int(x) for x in b.split('.')]
    n = max(len(pa), len(pb))
    pa += [0] * (n - len(pa))
    pb += [0] * (n - len(pb))
    return -1 if pa < pb else (1 if pa > pb else 0)
```"""

GOOD_MERGE = """```python
def merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted((list(iv) for iv in intervals), key=lambda x: (x[0], x[1]))
    out = [ordered[0]]
    for s, e in ordered[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
```"""

GOOD_RLE = """```python
def encode_rle(text: str) -> str:
    if not text:
        return ""
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        j = i + 1
        while j < len(text) and text[j] == ch:
            j += 1
        out.append(f"{j - i}:{ch.encode('unicode_escape').decode('ascii')};")
        i = j
    return "".join(out)

def decode_rle(encoded: str) -> str:
    if not encoded:
        return ""
    out = []
    i = 0
    while i < len(encoded):
        colon = encoded.index(":", i)
        count = int(encoded[i:colon])
        semi = encoded.index(";", colon + 1)
        ch = encoded[colon + 1:semi].encode("ascii").decode("unicode_escape")
        out.append(ch * count)
        i = semi + 1
    return "".join(out)
```"""

BAD_CODE = "```python\ndef semver_compare(a, b): return 99\n```"


class _RealClockServer:
    """Minimal real-clock multi-threaded OpenAI server for concurrency and quality-gate tests."""

    def __init__(self, *, code_good=True, tools_mode="good", status_pressure=None, delay_s=0.005, hang_code=False):
        self.code_good = code_good
        self.tools_mode = tools_mode
        self.status_pressure = status_pressure
        self.delay_s = delay_s
        self.hang_code = hang_code
        self.lock = threading.Lock()
        self.seen_prefixes = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                    return
                if self.path == "/status" and parent.status_pressure is not None:
                    raw = json.dumps({
                        "ready": True,
                        "memory_pressure": parent.status_pressure,
                        "maximum_context_tokens": 65536,
                        "memory_plan": {"budget": {"fixed_runtime_bytes": 8 * 1024 ** 3, "concurrent_requests": 4}},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode())
                user = next((m["content"] for m in reversed(body.get("messages", [])) if m.get("role") == "user"), "")
                with parent.lock:
                    parent.seen_prefixes.append(user[:28])

                if body.get("tools") and not body.get("stream", False):
                    if parent.tools_mode == "unsupported":
                        self.send_response(400)
                        self.end_headers()
                        self.wfile.write(b'{"error":"tools not supported"}')
                        return
                    if parent.tools_mode == "good":
                        call = {"id": "c1", "type": "function",
                                "function": {"name": "lookup_inventory", "arguments": json.dumps({"sku": "SKU-409"})}}
                        msg = {"role": "assistant", "content": None, "tool_calls": [call]}
                    else:
                        msg = {"role": "assistant", "content": "I cannot call tools."}
                    raw = json.dumps({"choices": [{"message": msg}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                # Coding gate responses
                if "semver_compare" in user:
                    text = "while True: pass" if parent.hang_code else (GOOD_SEMVER if parent.code_good else BAD_CODE)
                elif "merge_intervals" in user:
                    text = GOOD_MERGE if parent.code_good else BAD_CODE
                elif "encode_rle" in user:
                    text = GOOD_RLE if parent.code_good else BAD_CODE
                else:
                    text = " ".join(f"tok{i}" for i in range(32))

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(parent.delay_s)
                c1 = json.dumps({"choices": [{"delta": {"content": text[:16]}}]})
                self.wfile.write(f"data: {c1}\n\n".encode())
                self.wfile.flush()
                time.sleep(parent.delay_s)
                c2 = json.dumps({"choices": [{"delta": {"content": text[16:]}}]})
                self.wfile.write(f"data: {c2}\n\n".encode())
                self.wfile.flush()
                usage = json.dumps({"choices": [], "usage": {"prompt_tokens": 24, "completion_tokens": 32}})
                self.wfile.write(f"data: {usage}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class ConcurrencyTests(unittest.TestCase):
    def test_parse_concurrency_validation(self):
        self.assertEqual(bench.parse_concurrency("4"), [4])
        self.assertEqual(bench.parse_concurrency("4, 8, 4"), [4, 8])
        self.assertEqual(bench.parse_concurrency(None), [])
        for bad in ("0", "-2", "65", "abc", ",,,"):
            with self.assertRaises(Refused):
                bench.parse_concurrency(bad)

    def test_concurrent_bench_and_memory_pressure_flag(self):
        srv = _RealClockServer(status_pressure="warning", delay_s=0.005)
        try:
            res = bench.run_concurrent_bench(srv.base_url, "2,4", rounds=2, max_tokens=32, seed=1, timeout=15)
        finally:
            srv.close()
        self.assertEqual(sorted(res["levels"].keys()), ["2", "4"])
        for key in ("2", "4"):
            lvl = res["levels"][key]
            self.assertEqual(lvl["failures"], 0)
            self.assertGreater(lvl["aggregateTokS"]["median"], 0)
            self.assertEqual(len(lvl["aggregateTokS"]["samples"]), 2)
            self.assertGreater(lvl["perStreamDecodeTokS"]["median"], 0)
        self.assertIn("memory-pressure", res["flags"])
        self.assertEqual(res["serverStatus"]["memoryPressure"], "warning")
        # Unique random prefix per stream request
        self.assertEqual(len(set(srv.seen_prefixes)), len(srv.seen_prefixes))
        # metrics_of extracts tagged concurrent samples compatible with experiment.decide
        m = bench.metrics_of({"perSample": [], "concurrency": res})
        self.assertEqual(len(m["concurrent"]), 4)
        self.assertEqual(m["concurrent"].tags, [(0, "c2"), (1, "c2"), (0, "c4"), (1, "c4")])


class QualityGateTests(unittest.TestCase):
    def test_extract_python_code(self):
        self.assertEqual(gates.extract_python_code("Here:\n```python\ndef f(): return 1\n```\nDone."), "def f(): return 1")
        self.assertEqual(gates.extract_python_code("def g(): return 2\n"), "def g(): return 2")

    def test_quality_gate_pass_and_fail_and_timeout(self):
        srv_ok = _RealClockServer(code_good=True, tools_mode="good", delay_s=0.001)
        try:
            qg = gates.quality_gate(srv_ok.base_url, timeout=15)
        finally:
            srv_ok.close()
        self.assertTrue(qg["passed"])
        self.assertEqual(qg["code"]["exact"], 3)
        self.assertEqual(qg["code"]["total"], 3)
        self.assertTrue(qg["tools"]["passed"])
        self.assertTrue(qg["tools"]["supported"])

        srv_bad = _RealClockServer(code_good=False, tools_mode="bad", delay_s=0.001)
        try:
            qg_bad = gates.quality_gate(srv_bad.base_url, timeout=15)
        finally:
            srv_bad.close()
        self.assertFalse(qg_bad["passed"])
        self.assertEqual(qg_bad["code"]["exact"], 0)
        self.assertFalse(qg_bad["tools"]["passed"])
        self.assertFalse(gates.quality_no_worse(qg_bad, qg))
        self.assertTrue(gates.quality_no_worse(qg, qg))

        # Tools unsupported (HTTP 400) does not falsely fail non-tool servers
        srv_notools = _RealClockServer(code_good=True, tools_mode="unsupported", delay_s=0.001)
        try:
            qg_nt = gates.quality_gate(srv_notools.base_url, timeout=15)
        finally:
            srv_notools.close()
        self.assertTrue(qg_nt["passed"])
        self.assertFalse(qg_nt["tools"]["supported"])

        # Infinite loop in model output is killed cleanly by run_timeout
        srv_hang = _RealClockServer(code_good=True, hang_code=True, delay_s=0.001)
        try:
            cg = gates.code_gate(srv_hang.base_url, timeout=15, run_timeout=0.3)
        finally:
            srv_hang.close()
        self.assertFalse(cg["passed"])
        self.assertIn("timeout", cg["tasks"][0]["error"])

    def test_cli_bench_concurrency_and_quality_gate(self):
        srv = _RealClockServer(code_good=True, tools_mode="good", status_pressure="normal", delay_s=0.002)
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["bench", "--base-url", srv.base_url, "--samples", "6",
                               "--concurrency", "2", "--concurrency-rounds", "2", "--quality-gate"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertIn("concurrency", out)
            self.assertIn("2", out["concurrency"]["levels"])
            self.assertIn("qualityGate", out)
            self.assertTrue(out["qualityGate"]["passed"])
        finally:
            srv.close()

    def test_tuner_rejects_candidate_when_quality_gate_regresses(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = tiny_model(root / "m.gguf")
            prof = root / "profile.json"
            prof.write_text(json.dumps({"id": "p", "source": {"path": str(model)}, "ctx": 1500, "extraArgs": []}))

            def delay_for(args):
                return 0.0005 if "--fast-lossy" in args else 0.0010

            eng = FakeEngine(delay=delay_for)
            levers = [Lever("lossy_knob", [Variant("fast_lossy", lambda a: a + ["--fast-lossy"])], False)]

            base_q = {"passed": True, "score": 1.0,
                      "code": {"passed": True, "exact": 3, "total": 3, "score": 1.0,
                               "tasks": [{"name": "a", "ok": True, "passed": True}]},
                      "tools": {"passed": True, "supported": True, "ok": True}}
            bad_q = {"passed": False, "score": 0.33,
                     "code": {"passed": False, "exact": 1, "total": 3, "score": 0.33,
                              "tasks": [{"name": "a", "ok": True, "passed": False}]},
                     "tools": {"passed": True, "supported": True, "ok": True}}
            calls = {"n": 0}

            def fake_qg(url, deadline=None):
                calls["n"] += 1
                return base_q if calls["n"] == 1 else bad_q

            with mock.patch.dict(os.environ, {"UIO_HOME": str(root / "home")}), \
                 mock.patch.object(sysinfo, "read_power", lambda: {"powerSource": "ac", "powerProfile": "normal"}), \
                 mock.patch.object(gates, "quality_gate", fake_qg):
                tuner = Tuner(str(prof), eng, allow="lossy", levers=levers, bandwidth_gbs=400.0,
                              preflight=False, samples=6, quality_gate=True)
                res = tuner.tune()

            self.assertEqual(res["accepted"], [])
            self.assertEqual(res["bestArgs"], [])
            self.assertTrue(any(r.get("verdict") == "rejected-gate" and "quality" in r.get("reason", "") for r in res["rejected"]))
            self.assertEqual(calls["n"], 2)

    def test_tuner_optimizes_concurrent_target(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = tiny_model(root / "m.gguf")
            prof = root / "profile.json"
            prof.write_text(json.dumps({"id": "p", "source": {"path": str(model)}, "ctx": 1500, "extraArgs": []}))
            eng = FakeEngine(delay=lambda args: 0.001)
            levers = [Lever("slots", [Variant("slots=8", lambda a: a + ["--max-concurrent-requests", "8"])], True)]

            def fake_conc(url, levels, rounds=3, seed=1, deadline=None):
                fast = any("--max-concurrent-requests" in a for a in eng.starts[-1:])
                tps = 420.0 if fast else 200.0
                per_round = [{"round": i, "wallS": 0.5, "totalTokens": int(tps / 2), "aggregateTokS": tps,
                              "perStreamDecodeTokS": tps / 2, "medianTtftMs": 12.0, "maxTtftMs": 15.0,
                              "stalls": 0, "failures": 0} for i in range(rounds)]
                return {"levels": {str(levels[0]): {"streams": levels[0], "rounds": rounds,
                                                    "aggregateTokS": {"median": tps, "samples": [tps] * rounds},
                                                    "perStreamDecodeTokS": {"median": tps / 2, "samples": [tps / 2] * rounds},
                                                    "ttftMs": {"median": 12.0, "max": 15.0},
                                                    "failures": 0, "stalls": 0, "perRound": per_round}},
                        "flags": [], "serverStatus": None}

            with mock.patch.dict(os.environ, {"UIO_HOME": str(root / "home")}), \
                 mock.patch.object(sysinfo, "read_power", lambda: {"powerSource": "ac", "powerProfile": "normal"}), \
                 mock.patch.object(bench, "run_concurrent_bench", fake_conc):
                tuner = Tuner(str(prof), eng, target="concurrent", concurrency=2, levers=levers,
                              bandwidth_gbs=400.0, preflight=False, samples=6)
                res = tuner.tune()
            self.assertEqual(res["bestArgs"], ["--max-concurrent-requests", "8"])
            self.assertEqual(len(res["accepted"]), 1)
            self.assertEqual(res["baseline"]["concurrent"], 200.0)
            self.assertEqual(res["best"]["concurrent"], 420.0)


if __name__ == "__main__":
    unittest.main()
