"""Splash Metal inference engine: launch, capability-gated lever catalog, status inspection, graceful stop."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .. import probe, sysinfo
from ..errors import Failed, Refused
from ..util import private_mkdir
from .base import Engine, Lever, Server, Variant
from .llamacpp import drop, get_value, has_flag, help_lists, set_bare, set_value, stop_process


def _toggle_bare(args: list[str], flag: str, enabled: bool) -> list[str]:
    return set_bare(args, (flag,)) if enabled else drop(args, (flag,), takes_value=False)


def fetch_status(base_url: str, timeout: float = 3.0) -> dict | None:
    """Read Splash's `/status` telemetry when available. Returns None for servers that do not expose it."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with urllib.request.urlopen(root + "/status", timeout=timeout) as r:
            if r.status == 200:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
                return data if isinstance(data, dict) else None
    except (OSError, ValueError, urllib.error.URLError):
        return None
    return None


def summarize_status(status: dict | None) -> dict | None:
    """Compact summary of Splash `/status` fields relevant to tuning and stall diagnosis."""
    if not isinstance(status, dict):
        return None
    budget = ((status.get("memory_plan") or {}).get("budget") or {})
    out = {
        "ready": status.get("ready"),
        "memoryPressure": status.get("memory_pressure"),
        "maxContextTokens": status.get("maximum_context_tokens"),
        "fixedRuntimeBytes": budget.get("fixed_runtime_bytes"),
        "concurrentRequests": budget.get("concurrent_requests"),
    }
    return {k: v for k, v in out.items() if v is not None} or None


def catalog(help_text: str, baseline: list[str], machine: dict) -> list[Lever]:
    """Splash tuning levers, capability-gated against `splash serve --help`."""
    levers: list[Lever] = []
    mem_gb = (machine.get("memoryBytes") or 0) / (1024 ** 3)

    def add(name: str, flag: str, variants: list[Variant], lossless: bool, note: str = ""):
        if flag and not help_lists(help_text, flag):
            levers.append(Lever(name, [], lossless, note, skip_reason=f"not supported by this splash ({flag})"))
        else:
            levers.append(Lever(name, variants, lossless, note))

    # 1. Streamed table OS page-cache policy (lossless; large effect on unified-memory pressure)
    add("ple_file_cache", "--ple-file-cache", [
        Variant("ple_file_cache=off", lambda a: set_value(a, ("--ple-file-cache",), "off")),
        Variant("ple_file_cache=auto", lambda a: set_value(a, ("--ple-file-cache",), "auto")),
        Variant("ple_file_cache=on", lambda a: set_value(a, ("--ple-file-cache",), "on")),
    ], True, "OS page-cache policy for streamed tables; off avoids page-cache pressure on unified memory")

    # 2. Concurrent request slots (lossless; affects multi-stream throughput and lane-state reservation)
    slots = [2, 4, 8, 12] if mem_gb >= 32 else ([2, 4, 8] if mem_gb >= 20 else [1, 2, 4])
    add("max_concurrent_requests", "--max-concurrent-requests", [
        Variant(f"concurrency={n}", lambda a, n=n: set_value(a, ("--max-concurrent-requests",), str(n)))
        for n in slots
    ], True, "request slot budget for batched decode and state reservation")

    # 3. Persistent prefix cache (lossless)
    add("persistent_cache", "--persistent-cache", [
        Variant("persistent_cache=on", lambda a: _toggle_bare(a, "--persistent-cache", True)),
        Variant("persistent_cache=off", lambda a: _toggle_bare(a, "--persistent-cache", False)),
    ], True, "persist prefix cache across restarts")

    # 4. Decode share under mixed prefill/decode load (lossless)
    add("decode_share", "--decode-share", [
        Variant(f"decode_share={s}", lambda a, s=s: set_value(a, ("--decode-share",), s))
        for s in ("0.5", "0.75", "0.9")
    ], True, "GPU time share reserved for decode during concurrent prefill")

    # 5. Activation precision (lossy: auto may use quantized activations vs bf16)
    add("activations", "--activations", [
        Variant("activations=bf16", lambda a: set_value(a, ("--activations",), "bf16")),
        Variant("activations=auto", lambda a: set_value(a, ("--activations",), "auto")),
    ], False, "activation precision; bf16 avoids runtime activation quantize dispatches")

    # 6. KV cache format (lossy)
    add("kv_format", "--kv-format", [
        Variant(f"kv={fmt}", lambda a, fmt=fmt: set_value(a, ("--kv-format",), fmt))
        for fmt in ("int8", "bf16", "nvfp4")
    ], False, "KV cache storage format")

    # 7. Recurrent state format (lossy)
    add("state_format", "--state-format", [
        Variant("state=fp32", lambda a: set_value(a, ("--state-format",), "fp32")),
        Variant("state=bf16", lambda a: set_value(a, ("--state-format",), "bf16")),
    ], False, "recurrent state precision")

    # 8. Cached state format (lossy)
    add("cached_states", "--cached-states", [
        Variant("cached_states=int8", lambda a: set_value(a, ("--cached-states",), "int8")),
        Variant("cached_states=exact", lambda a: set_value(a, ("--cached-states",), "exact")),
    ], False, "prefix-cache state storage format")

    # 9. Neural-engine FFN offload toggle (lossy: numerical ULP differences possible)
    add("disable_ane", "--disable-ane", [
        Variant("ane=on", lambda a: _toggle_bare(a, "--disable-ane", False)),
        Variant("ane=off", lambda a: _toggle_bare(a, "--disable-ane", True)),
    ], False, "toggle neural-engine FFN offload during prefill")

    return levers


class SplashServer(Server):
    def __init__(self, proc: subprocess.Popen, base_url: str, log_fh, sigint_wait=20.0, sigterm_wait=10.0):
        self.proc, self.base_url, self.pid = proc, base_url, proc.pid
        self._log, self._sw = log_fh, (sigint_wait, sigterm_wait)
        self.stopped_by = None

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self) -> None:
        try:
            self.stopped_by = stop_process(self.proc, *self._sw)
        finally:
            try:
                self._log.close()
            except OSError:
                pass


def wait_healthy(server: SplashServer, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not server.alive():
            raise Failed("server-exited", f"splash exited early (code {server.proc.returncode}); see its log")
        for path in ("/health", "/ready"):
            try:
                with urllib.request.urlopen(server.base_url + path, timeout=3) as r:
                    if r.status == 200:
                        return
            except urllib.error.HTTPError:
                pass
            except (OSError, urllib.error.URLError):
                pass
        st = fetch_status(server.base_url, timeout=2.0)
        if st and st.get("ready") is True:
            return
        time.sleep(0.5)
    raise Failed("server-start-timeout", f"splash not healthy after {timeout:.0f}s")


class SplashEngine(Engine):
    name = "splash"

    def __init__(self, binary: str | None = None, startup_timeout: float = 600.0):
        self.binary = probe.find_splash(binary)
        self.startup_timeout = startup_timeout
        self._help: str | None = None

    def require_binary(self) -> str:
        if not self.binary:
            raise Refused("engine-missing", "splash not found: put it on PATH, set UIO_SPLASH, or pass --splash")
        return self.binary

    def info(self) -> dict:
        b = self.require_binary()
        return {"path": b, "version": probe.splash_version(b)}

    def help_text(self) -> str:
        if self._help is None:
            self._help = sysinfo.run([self.require_binary(), "serve", "--help"], timeout=30)
        return self._help

    def levers(self, baseline_args, ctx, machine, model_bytes=None):
        return catalog(self.help_text(), baseline_args, machine)

    def build_command(self, profile: dict, args: list[str], port: int) -> list[str]:
        src = profile.get("source") or {}
        src_path = src.get("path")
        src_spec = src.get("spec")
        cmd = [self.require_binary(), "serve"]
        if isinstance(src_path, str) and src_path:
            model_name = profile.get("model") or profile.get("id") or Path(src_path).stem
            cmd += ["--model-dir", str(src_path), "--model", str(model_name)]
            if not has_flag(args, ("--offline",)):
                cmd.append("--offline")
        elif isinstance(src_spec, str) and src_spec:
            cmd += ["--model", str(src_spec)]
        else:
            raise Refused("bad-profile", "splash profile needs source.path or source.spec")
        ctx = profile.get("ctx")
        cleaned = list(args)
        for flags in (("--port",), ("--host",), ("--model",), ("--model-dir",)):
            cleaned = drop(cleaned, flags)
        if ctx and not get_value(cleaned, ("--max-context",)):
            cmd += ["--max-context", str(ctx)]
        if not has_flag(cleaned, ("--no-webui",)):
            cmd.append("--no-webui")
        return cmd + ["--host", "127.0.0.1", "--port", str(port)] + cleaned

    def start(self, profile, args, port, log_path) -> SplashServer:
        cmd = self.build_command(profile, args, port)
        private_mkdir(log_path.parent)
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.fchmod(fd, 0o600)
        fh = os.fdopen(fd, "ab")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        srv = SplashServer(proc, f"http://127.0.0.1:{port}", fh)
        try:
            hook = getattr(self, "spawn_hook", None)
            if hook:
                hook(srv)
            wait_healthy(srv, self.startup_timeout)
        except BaseException:
            srv.stop()
            raise
        return srv
