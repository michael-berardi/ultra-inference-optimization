"""Tests for the first-class Splash engine, probe detection, and non-GGUF profile tuning."""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import support  # noqa: F401
from support import FakeBehavior, FakeEngine, FakeServer
from ultra_inference_optimization import argmap, probe, profile, sysinfo
from ultra_inference_optimization.engines import get_engine
from ultra_inference_optimization.engines import splash as splash_mod
from ultra_inference_optimization.engines.base import Lever, Variant
from ultra_inference_optimization.errors import Refused
from ultra_inference_optimization.tune import Tuner

FULL_HELP = """usage: splash serve [-h] --model MODEL [--model-dir PATH] [--offline]
  --ple-file-cache {on,off,auto}
  --max-concurrent-requests REQUESTS
  --persistent-cache
  --decode-share SHARE
  --activations {auto,bf16}
  --kv-format {int8,bf16,nvfp4}
  --state-format {fp32,bf16}
  --cached-states {int8,exact}
  --disable-ane
  --max-context TOKENS
  --no-webui
"""


class SplashEngineTests(unittest.TestCase):
    def test_probe_and_factory_register_splash(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "splash"
            fake.write_text("#!/bin/sh\necho 'Splash 1.9.0'\n")
            os.chmod(fake, 0o755)
            self.assertEqual(probe.find_splash(str(fake)), str(fake))
            self.assertEqual(probe.splash_version(str(fake)), "1.9.0")
            res = probe.probe(measure=False, splash=str(fake))
            self.assertEqual(res["engines"]["splash"], {"path": str(fake), "version": "1.9.0", "supported": True})
            eng = get_engine("splash", binary=str(fake))
            self.assertEqual(eng.name, "splash")
            self.assertEqual(eng.info(), {"path": str(fake), "version": "1.9.0"})

    def test_missing_binary_refuses(self):
        eng = splash_mod.SplashEngine(binary="/nonexistent/splash-bin-xyz")
        with self.assertRaises(Refused) as ctx:
            eng.require_binary()
        self.assertEqual(ctx.exception.cause, "engine-missing")

    def test_build_command_for_file_dir_and_spec(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "splash"
            fake.write_text("#!/bin/sh\nexit 0\n")
            os.chmod(fake, 0o755)
            eng = splash_mod.SplashEngine(binary=str(fake))

            # Local file / directory source
            prof_file = {"id": "local-model", "source": {"path": "/tmp/model.gguf"}, "ctx": 65536}
            cmd = eng.build_command(prof_file, ["--host", "0.0.0.0", "--port", "9999", "--ple-file-cache", "off"], 8123)
            self.assertEqual(cmd[:7], [str(fake), "serve", "--model-dir", "/tmp/model.gguf", "--model", "local-model", "--offline"])
            self.assertIn("--max-context", cmd)
            self.assertIn("65536", cmd)
            self.assertIn("--no-webui", cmd)
            self.assertEqual(cmd[-6:], ["--host", "127.0.0.1", "--port", "8123", "--ple-file-cache", "off"])

            # Hub spec source (no --model-dir, no forced --offline)
            prof_spec = {"id": "hub-model", "source": {"spec": "org/model:variant"}, "ctx": 32768}
            cmd2 = eng.build_command(prof_spec, ["--activations", "bf16"], 8124)
            self.assertEqual(cmd2[:4], [str(fake), "serve", "--model", "org/model:variant"])
            self.assertNotIn("--model-dir", cmd2)
            self.assertNotIn("--offline", cmd2)
            self.assertIn("--activations", cmd2)

            # Empty source refused
            with self.assertRaises(Refused):
                eng.build_command({"id": "bad", "source": {}}, [], 8125)

    def test_catalog_capability_gating_and_memory_tiers(self):
        levers_big = splash_mod.catalog(FULL_HELP, [], {"memoryBytes": 36 * 1024 ** 3})
        by_name = {lv.name: lv for lv in levers_big}
        self.assertEqual(len(levers_big), 9)
        self.assertTrue(all(lv.skip_reason is None for lv in levers_big))
        self.assertTrue(by_name["ple_file_cache"].lossless)
        self.assertTrue(by_name["max_concurrent_requests"].lossless)
        self.assertFalse(by_name["activations"].lossless)
        self.assertFalse(by_name["kv_format"].lossless)
        self.assertEqual([v.label for v in by_name["max_concurrent_requests"].variants],
                         ["concurrency=2", "concurrency=4", "concurrency=8", "concurrency=12"])

        levers_small = splash_mod.catalog(FULL_HELP, [], {"memoryBytes": 16 * 1024 ** 3})
        small_conc = {lv.name: lv for lv in levers_small}["max_concurrent_requests"]
        self.assertEqual([v.label for v in small_conc.variants], ["concurrency=1", "concurrency=2", "concurrency=4"])

        # Minimal help text skips unsupported levers cleanly
        levers_min = splash_mod.catalog("usage: splash serve --ple-file-cache {on,off}\n", [], {"memoryBytes": 36 * 1024 ** 3})
        min_by_name = {lv.name: lv for lv in levers_min}
        self.assertIsNone(min_by_name["ple_file_cache"].skip_reason)
        self.assertIsNotNone(min_by_name["kv_format"].skip_reason)

        # Applying variants updates args cleanly without duplicates
        a0 = ["--ple-file-cache", "on", "--persistent-cache"]
        a1 = by_name["ple_file_cache"].variants[0].apply(a0)
        self.assertEqual(argmap.flag_map(a1)["--ple-file-cache"], "off")
        a2 = by_name["persistent_cache"].variants[1].apply(a0)
        self.assertNotIn("--persistent-cache", a2)

    def test_status_endpoint_parsing(self):
        payload = {
            "ready": True,
            "memory_pressure": "warning",
            "maximum_context_tokens": 262144,
            "memory_plan": {"budget": {"fixed_runtime_bytes": 19412893696, "concurrent_requests": 8}},
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/status":
                    raw = json.dumps(payload).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            st = splash_mod.fetch_status(url + "/v1")
            summary = splash_mod.summarize_status(st)
            self.assertEqual(summary["ready"], True)
            self.assertEqual(summary["memoryPressure"], "warning")
            self.assertEqual(summary["concurrentRequests"], 8)
            self.assertEqual(summary["fixedRuntimeBytes"], 19412893696)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_kv_format_maps_for_ceiling_and_profile_accepts_spec(self):
        self.assertEqual(Tuner._kv_types(["--kv-format", "int8"]), ("q8_0", "q8_0"))
        self.assertEqual(Tuner._kv_types(["--kv-format", "bf16"]), ("bf16", "bf16"))
        self.assertEqual(Tuner._kv_types(["--kv-format", "nvfp4"]), ("q4_0", "q4_0"))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "splash_spec.json"
            p.write_text(json.dumps({"id": "s", "source": {"spec": "org/repo:var"}, "ctx": 8192, "extraArgs": []}))
            loaded = profile.load_profile(str(p))
            self.assertEqual(loaded["source"]["spec"], "org/repo:var")

    def test_tuner_runs_with_splash_directory_profile_without_gguf(self):
        class FakeSplashEngine(FakeEngine):
            name = "splash"

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model_dir = root / "prepared-model"
            model_dir.mkdir()
            prof_path = root / "profile.json"
            prof_path.write_text(json.dumps({
                "id": "prepared",
                "source": {"path": str(model_dir)},
                "ctx": 1500,
                "extraArgs": ["--ple-file-cache", "on"],
            }))

            def delay_for(args):
                fast = "--ple-file-cache" in args and args[args.index("--ple-file-cache") + 1] == "off"
                return 0.0005 if fast else 0.0010

            eng = FakeSplashEngine(delay=delay_for)
            levers = [Lever("ple_file_cache", [
                Variant("ple_file_cache=off", lambda a: ["--ple-file-cache", "off"]),
            ], True)]
            with mock.patch.dict(os.environ, {"UIO_HOME": str(root / "home")}), \
                 mock.patch.object(sysinfo, "read_power", lambda: {"powerSource": "ac", "powerProfile": "normal"}):
                tuner = Tuner(str(prof_path), eng, levers=levers, bandwidth_gbs=400.0, preflight=False, samples=6)
                res = tuner.tune()
            self.assertIsNone(res["ceiling"])
            self.assertEqual(res["bestArgs"], ["--ple-file-cache", "off"])
            self.assertEqual(len(res["accepted"]), 1)


if __name__ == "__main__":
    unittest.main()
