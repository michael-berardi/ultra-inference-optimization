# ultra-inference-optimization guide

The details behind the [README](../README.md).

## Install

macOS / Linux (one line):

```sh
curl -fsSL https://github.com/michael-berardi/ultra-inference-optimization/releases/latest/download/install.sh | sh
```

Windows (one line; uio needs POSIX locks and process groups, so this installs inside WSL):

```powershell
irm https://github.com/michael-berardi/ultra-inference-optimization/releases/latest/download/install.ps1 | iex
```

The installer downloads the release wheel with `SHA256SUMS`, verifies its SHA-256 before installing anything, and uses
`uv` or `pipx` when present; otherwise it creates a private venv under `~/.local/share/uio`. It writes a managed shim at
`~/.local/bin/uio` and never overwrites a `uio` it did not install. Set `UIO_VERSION=0.4.0` to pin a release or
`UIO_RELEASE_BASE` to test against a local release directory.

Other ways to install a pinned release (works without a checkout):

```sh
DO_NOT_TRACK=1 uv tool install "git+https://github.com/michael-berardi/ultra-inference-optimization@v0.4.0"
# or: DO_NOT_TRACK=1 pipx install "git+https://github.com/michael-berardi/ultra-inference-optimization@v0.4.0"
```

From a checkout (offline; copies the source tree next to `install.sh`):

```sh
sh install.sh            # ~/.local/share/uio/<version> + shim ~/.local/bin/uio (refuses to overwrite a foreign uio)
```

The shim runs a fixed launcher under the absolute `python3` found at install time, in isolated mode (`-I`).

## Commands

Every command prints one JSON object on stdout (put `--human` before the command for text). Exit codes: 0 ok, 2 refused (named cause), 3 failed.

| command | what it does |
| --- | --- |
| `uio probe` | chip, memory, cores, power state, measured memory bandwidth (method named), installed engines |
| `uio ceiling --gguf F [--ctx N] [--bandwidth GBs] [--draft-accept a --draft-n k] [--tflops T]` | theoretical decode / prefill ceilings, KV bytes per token, sequences under a memory cap, arithmetic printed |
| `uio bench --base-url URL [--samples 6] [--panel default\|FILE] [--long-context] [--concurrency 4,8] [--quality-gate]` | decode tok/s, prefill tok/s, TTFT, draft acceptance, multi-stream aggregate tok/s, optional coding/tool quality gate |
| `uio tune --profile P.json [--engine llama.cpp\|splash] [--budget 45m] [--target decode\|prefill\|ttft\|balanced\|concurrent] [--concurrency N] [--quality-gate] [--allow lossless\|lossy] [--apply]` | launches its own server (`llama-server` or `splash`), hill-climbs the lever catalog, gates the winner |
| `uio climb --metric-cmd C --param NAME=v1,v2 --apply-cmd C` | the same statistics for any numeric metric |
| `uio update [--check] [--skip] [--auto on\|off\|status] [--rollback]` | install the latest release (see [Updates](../README.md#updates)) |

`tune` reads a local profile JSON with `source.path` (model file), `ctx`, `extraArgs` (the baseline) and optionally `port`.
`--apply` rewrites only `extraArgs`, with a unique timestamped backup, an fsynced temp file, an atomic replace and mode 0600, and
only when every gate passed **and** a confirmation round reproduced the gain (see Guarantees). The result JSON always carries
`applied` (`written`, the exact `extraArgs` written, `backup`, and a `reason` when nothing was written, for example
`confirmation-failed`, `profile-changed` or `launch-flag-removed`). Only the per-flag difference from the launch flags is
written; a removed launch flag or a repeatable flag such as `--lora-scaled` refuses the write.

## A real run

One real tune (`--budget 90m`, decode target), a hybrid model (17 of 65 layers with attention, built-in MTP draft head) as a
12.1 GB GGUF, llama.cpp, Apple M5 Max. Bandwidth was passed by hand as `--bandwidth 546` (an estimate, not a measurement:
the built-in stdlib probe reads 100-150 GB/s from CPU processes, a lower bound that is far below what the GPU streams on
unified memory; a no-speculation decode of 24.3 tok/s already exceeds the ceiling that figure would give). The numbers
below are from that run's `PLAN.md` and `ledger.jsonl`:

| | value |
| --- | --- |
| baseline (the profile's launch flags plus extra args) | decode 49.0 tok/s, prefill 396.9 tok/s, TTFT 2938 ms |
| a second run of the same baseline (control #11) | decode 50.7 tok/s |
| draft acceptance at the launch configuration | 0.57 (baseline), 0.60 (control) |
| draft acceptance across the draft-length sweep | 0.26 (16 drafted) to 0.80 (2 drafted); 0.74-0.90 with a confidence cutoff of 0.5-0.85 |
| ceiling, weights only (at the 546 GB/s estimate) | 46.8 tok/s (the speculative ceiling was not computed in that run) |
| levers reached | draft-length sweep (2, 3, 4, 6, 8, 12, 16 and speculation off), confidence cutoff (0.5, 0.7, 0.85), draft backend sampling |
| not reached | flash attention and ubatch size: the run stopped at the plateau rule after those three levers |
| accepted | none; every variant was equal to or worse than the baseline, and speculation off halved decode (24.3 tok/s) |

The useful result is the negative one: the launch flags were already the best of the levers tried, and the remaining gap to
the ceiling is draft acceptance (content dependent), not a flag. Two runs of the identical baseline differed by 3%, which is
why a gain must exceed the gap between its own two controls. That run used the earlier statistics (flat bootstrap, no
confirmation round, no baseline-relative needle gate); the rules below are what 0.1.0 now does.

## Guarantees

- The update notice is never part of a result: it goes to stderr, and only on a terminal.
- Tokens are counted from the server's `usage`, never from stream chunks.
- Each request carries a fresh random prefix, so prefix caches cannot flatter the numbers.
- A change is kept only if it beats both neighbouring controls, its gain exceeds the gap between those two controls (the
  run-to-run drift of an unchanged config), the bootstrap 95% CI of the ratio is above 1.0 (whole rounds are resampled and
  each prompt is compared with itself), the gain is at least the minimum (2%), and no other metric is more than 3% worse
  (a point drop below 0.97 rejects on its own).
- A single control ends an experiment early only when the candidate is worse by more than 3x the control gap seen so far.
- Plateau means three consecutive levers whose every variant was indistinguishable from noise.
- Decode is benchmarked at temperature 0 with a fixed seed; every prompt keeps its unique random prefix.
- Gates ask the server not to think (`chat_template_kwargs` `enable_thinking: false` and `reasoning_format: none`), count
  reasoning text if it arrives anyway, and treat empty output as a failure. The needle gate is "no worse than the unchanged
  baseline", which is needle-tested once at the start.
- Before `--apply`, a confirmation round (baseline, best, baseline, best, run after the climb and outside its time budget)
  must reproduce the gain with the same rules, or nothing is written. When it runs, `baseline` and `best` in the result are
  the confirmation numbers.
- `percentOfCeiling` is best decode over the speculative ceiling when draft acceptance was measured (and the draft length is
  known), else over the weights-only ceiling.
- Tuning refuses on battery or in low-power mode, voids a run if that changes, kills the server at a memory cap or when
  system free memory runs out (watched from the moment the process spawns; the peak is recorded in the ledger), and holds an
  exclusive lock at `~/.cache/uio/lock`. SIGTERM and SIGHUP stop the server cleanly; a server left behind by a hard kill is
  found by PID and start time and stopped by the next run.
- The tool ships no model id, publisher, repository or quantisation default.

## Tests

```sh
python3 -m unittest discover -s tests
```
