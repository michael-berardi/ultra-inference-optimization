# Changelog

## 0.4.0 (2026-12-20)

- First-class `splash` engine (`engines/splash.py`): `uio probe` detects `splash` alongside `llama-server` (`--splash` /
  `UIO_SPLASH`), and `uio tune --engine splash` launches `splash serve` against local model files, prepared directories,
  or hub specs with a capability-gated lever catalog (`--ple-file-cache`, `--max-concurrent-requests`, `--persistent-cache`,
  `--decode-share`, `--activations`, `--kv-format`, `--state-format`, `--cached-states`, `--disable-ane`), `/status`
  readiness/memory-pressure inspection, and Splash `--kv-format` mapping in ceiling calculations.
- Multi-stream concurrency benchmarking and tuning: `uio bench --concurrency 4,8 [--concurrency-rounds 3]` measures
  simultaneous cold-prefix aggregate tok/s, per-stream decode tok/s, TTFT stall counts, and server memory-pressure flags
  without adding any requests to default single-stream runs; `uio tune --target concurrent [--concurrency N]` (or
  `--concurrency N` as a guard alongside another target) optimizes multi-stream aggregate throughput using the same
  paired whole-round bootstrap CI and control-gap rules.
- Optional executable coding and tool-call quality gate (`--quality-gate` on `uio bench` and `uio tune`): runs
  deterministic Python coding tasks in isolated `python3 -I` subprocesses plus an OpenAI tool-call check, judged with
  baseline-relative non-regression (`gates.quality_no_worse`) so faster lossy flags or quantisations cannot silently
  degrade coding or tool reliability.

## 0.3.0 (2026-12-19)

- Hybrid and built-in draft GGUF accounting: `gguf.py` and `ceiling.py` now exclude full built-in multi-token-prediction (`nextn`) draft blocks from target `attention_layers`, `recurrentLayers`, and `active_weight_bytes`, and exclude streamed per-layer lookup tables (`per_layer_token_embd.weight`) from per-token decode reads. Lookup-only shards with zero target decode weights now produce `None` cleanly instead of raising on speculative or prefill ceiling arithmetic.
- Independent K/V cache types and block-draft ceilings: `ceiling.py` and `tune.py` support separate `-ctk` and `-ctv` types (defaulting `-ctv` independently to `f16` when omitted), add `f8_e4m3`, `q5_1`, `q5_0`, and `q4_1` byte sizes, use the profile's baseline KV types for preflight/`ceiling.json`, and model single-pass block-draft speculation when a draft GGUF advertises `block_size`.
- Expanded capability-gated `llama.cpp` lever catalog: `"speculation off"` now atomically removes all dependent draft flags (`--spec-busy-max`, `--spec-draft-hf`, `--spec-draft-device`, `--spec-draft-threads`, `--spec-draft-backend-sampling`, draft KV/offload flags, etc.), `--spec-draft-n-max` sweeps cap at `block_size - 1` for block drafters, and `--spec-busy-max`, `--cache-idle-slots`/`--no-cache-idle-slots`, and `--poll` are swept when advertised by `--help`.
- Tighter statistical and gate integrity: `experiment.decide()` rejects candidates with missing prompts or incomplete per-round coverage; `tune.py` handles `invalid` decisions without indexing `ratio` and fails cleanly instead of reusing an expired control when a control refresh fails; `gates.needle_no_worse()` rejects failed transport trials and treats failed baselines as unusable; `needle_gate()` generates deterministic codes when seeded; `sysinfo.measure_bandwidth()` reports `"bandwidthScope": "host-cpu"` to clarify CPU-copy lower-bound provenance.

## 0.2.0 (2026-11-26)

- One-line installer and release assets: `install.sh` downloads the wheel and `SHA256SUMS`, verifies the wheel before
  installing, and uses uv, pipx or a private venv under `~/.local/share/uio`, with a managed shim in `~/.local/bin` that
  refuses to overwrite a foreign command. The offline checkout installer keeps working in the same script; `install.ps1`
  installs on Windows through WSL; `scripts/build-release.sh` builds the wheel, installer and checksum assets.
- Update notice: after a command in an interactive terminal, two stderr lines when a newer stable release exists, at
  most once a day per version. Never in the JSON result, in CI, in agent sessions, off a terminal or after an opt-out
  (`UIO_NO_UPDATE_CHECK=1` or `uio update --check-auto off`).
- `uio update` installs the new release with whatever installed `uio`: uv, pipx, a checkout `install.sh` (from the
  release tag), or the one-line installer (the release's `install.sh`, run only when it matches `SHA256SUMS`, with the
  same root, bin directory and backend). It puts the running version back when that fails and keeps one rollback
  (`--rollback`). Also `--check` (exit 0 / 10 / 1), `--skip`, `--auto on|off|status` (off by default) and
  `--clear-state`.
- The check is one anonymous GET of the public latest-release record, at most once per 24 hours, from a detached
  background process with a 4 s timeout. State is one 0600 file; automatic installs log to one file of at most
  256 KB. See `docs/updates.md` and `PRIVACY.md`.
- Privacy: no telemetry, result uploads or model downloads (audited); regression tests for telemetry packages and
  endpoints and for network calls outside the server you supply. `PRIVACY.md` holds the detail; the README section is
  a short summary.
- Local run state is created with 0700 directories and 0600 files (ledgers, plans, configs, server logs, lock, child
  PID and last-tune records); files left by older versions are tightened on the next write. `UIO_HOME` and everything
  below it is tightened to 0700 even when pre-existing; directories that already exist outside it (an explicit
  `--workdir`, a profile's parent) keep their permissions.
- Default `tune`/`climb` keep only the ten newest run folders; older benchmark logs are deleted at the start of the next
  run. An explicit `--workdir` is never pruned.
- uv and pipx run with `DO_NOT_TRACK=1`, in the pinned install commands and inside the installer.
- Tests: the installer against a local release directory with a temporary HOME (venv, uv, pipx, bad checksums,
  foreign-shim refusal), and `uio update` for one-line installs (verified install, rollback, tampered `install.sh` or
  wheel, restore after a broken shim, each real backend detected). Adds `uv.lock`.

## 0.1.1 (2026-11-25)

- `llamacpp.get_value` now follows `llama-server` last-wins semantics when a flag is overridden by `extraArgs` after `launchArgs`, and `catalog()` respects `--cache-type-v=<type>` (`=` syntax) and overrides when deciding whether `-fa off` is valid.
- Close Linux `/sys` and `/proc` file handles cleanly via context managers in `sysinfo.py`.
- Fix single-file unittest execution (`python3 -m unittest tests/test_bench.py`) via `tests/__init__.py` and place `if __name__ == "__main__":` guards at file ends so direct runs execute all test classes.
- Replace the busy-wait in `tests/support.py` (`precise_sleep`) with a virtual clock on `FakeServer` (retaining a real-clock end-to-end timing test in `tests/test_bench.py`) and lower the server shutdown poll interval so `python3 -m unittest discover -s tests` runs quickly and deterministically without weakening assertions.
- Add `SECURITY.md` and `CONTRIBUTING.md`.

## 0.1.0 (2026-11-21)

First release. Tested against a real llama.cpp server before release, which found and fixed:
- hybrid models: KV layers are read from `attention.recurrent_layers` / `full_attention_interval` / fused qkv beside SSM state;
- built-in MTP heads are counted per draft step, not per verified token;
- an OpenAI-style base URL ending in `/v1` no longer doubles the path;
- GPU-busy preflight uses a 5 s median (desktop compositing no longer refuses every run);
- `--launch-args` measures the flags a model manager adds at launch, so the baseline is the server really in use;
- adaptive draft cutoff and draft backend sampling levers; `-fa off` is skipped with a quantised V cache.

Review fixes, before release:
- result contract v2: `applied` is always present (`written`, exact `extraArgs`, `backup`, `reason`), plus `confirmation`,
  `percentOfCeiling` (speculative ceiling when acceptance was measured) and `stoppedBecause`;
- statistics: a gain must exceed the gap between its two controls; the bootstrap resamples whole rounds and compares each
  prompt with itself; a confirmation round (control/best/control/best) must reproduce the gain before `--apply`;
  decode is benchmarked at temperature 0 with a seed; a single control exits early only when worse by more than 3x the
  control gap; plateau counts only levers whose every variant was noise; a non-target drop below 0.97 rejects on its own;
  no-op candidates are detected on normalised flag maps;
- apply: only the per-flag difference from the launch flags is written and verified; refuses on a removed launch flag or a
  repeatable flag (`launch-flag-removed`), on a profile edited during the run (`profile-changed`), writes an fsynced temp file,
  unique backup names;
- safety: SIGTERM/SIGHUP run the cleanup; the server PID and start time are recorded and a stale one is reaped by the next run;
  the memory watchdog starts at spawn and also watches system free memory, peak recorded in the ledger;
  the time budget is checked inside rounds and gates;
- gates: thinking disabled per request, reasoning text counted, empty output fails, needle gate is no worse than the baseline;
- hostile GGUF input (wrong types, layer count over 4096, nesting over 2, bad alignment, oversized counts) fails with a named cause;
- any unexpected exception exits 3 with the cause; `--launch-args` must be a JSON list of strings;
- `install.sh` refuses outside a checkout and installs a fixed launcher run by the absolute python3 with `-I`; the README
  install section uses the pinned release URL; the neutrality scan covers `tests/`.

Second review round:
- the reported ceiling percentage uses the benchmark's basis (short prompts, the server's KV cache type) and is withheld
  with a named `ceilingNote` when any measured decode exceeds its own ceiling (a low bandwidth figure printed 328%);
- with no accepted change, "after" is the baseline itself;
- the needle gate stops at the budget deadline, and `--apply` reserves the confirmation round inside the budget;
- a failed bandwidth measurement refuses with `no-bandwidth` instead of an unexpected error;
- an inline `<think>` block is stripped from gate answers.

## 0.1.0-pre

First release.

- `uio probe`: machine facts (macOS Apple silicon, Linux), power source and low-power mode, a measured
  memory-bandwidth figure with the method named, installed engines.
- `uio ceiling`: pure-Python GGUF header reader, decode / prefill / KV ceilings with the arithmetic printed,
  hybrid-attention and mixture-of-experts aware, speculative accepted-length math.
- `uio bench`: streaming OpenAI-compatible benchmark; tokens counted from `usage`, seeded panel, unique prefix
  per request, median of rounds, looping / failed / idle flags, draft acceptance when exposed.
- `uio tune` (llama.cpp): one change per experiment, control/candidate/control, bootstrap 95% CI, regression
  guard, needle / greedy-equivalence / sanity gates, plateau and budget stops, environment guard, memory watchdog,
  exclusive lock, ledger and plan files, safe `--apply`.
- `uio climb`: the same statistics for any numeric metric.
- `mlx_lm.server` and `vllm` engines are documented stubs that refuse with `engine-not-implemented`.
