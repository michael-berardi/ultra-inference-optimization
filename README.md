# ultra-inference-optimization

Find out which settings actually speed up your local AI model. Keep only repeatable gains that pass the answer checks.

**One setting changes at a time, against fresh controls, and the winner is tested a second time before your configuration changes.**

[Website](https://paretocybernetics.com/projects/ultra-inference-optimization/) · [Guide](docs/guide.md) · [Method](docs/METHOD.md) · [Releases](https://github.com/michael-berardi/ultra-inference-optimization/releases) · [Changelog](CHANGELOG.md)

## Why uio

Local speed tests mislead easily: results drift between runs, and a repeated prompt looks fast only because it was remembered. The command-line tool, `uio`, closes those gaps.

| Common trap | What uio does |
|---|---|
| Normal drift looks like a gain | The gain must exceed the gap between two unchanged controls |
| A cached prompt looks fast | Every request starts with fresh random text |
| Speed costs quality | A candidate that loses a fact in a long text is rejected |
| A lucky result changes your settings | The gain must reproduce before anything is written |

In one [recorded run](docs/guide.md#a-real-run) on an Apple M5 Max with llama.cpp, two identical baselines decoded at 49.0 and 50.7 tokens a second, 3% apart. No variant beat the settings already in use, so nothing changed. That run used the tool's earlier statistics.

## Install

You need Python 3.10 or newer. On macOS and Linux:

```sh
curl -fsSL https://github.com/michael-berardi/ultra-inference-optimization/releases/latest/download/install.sh | sh
```

You can also install a fixed version with uv:

```sh
uv tool install "git+https://github.com/michael-berardi/ultra-inference-optimization@v0.4.0"
```

[Windows and other ways to install](docs/guide.md#install)

## First use

See what your computer has, then measure a model server that is already running:

```sh
uio --human probe
uio --human bench --base-url http://127.0.0.1:8080
```

You get your hardware details, then decode speed, prompt speed and time to first token. To search for better settings, you need llama-server or splash and a [settings file for your model](docs/guide.md#commands), here called `model.json`. Stop any server that uses the same port, then set a time limit:

```sh
uio --human tune --profile model.json --budget 45m
```

This starts its own server and reports what it found; add `--engine splash` for splash. Your settings stay as they are unless you add `--apply`.

## What you can do

- **Estimate the headroom.** See roughly how fast your memory lets the model run.
- **Tune for many users.** Measure and optimize several simultaneous requests with `--concurrency`.
- **Guard answer quality.** Add optional coding and tool-call tests with `--quality-gate`.
- **Stay within a budget.** The search stops when time is up or gains get too small to measure; the last tests can run a little longer.
- **Measure other servers.** Benchmark any server that speaks the OpenAI format and reports token counts.

## Compatibility and limitations

- Runs on macOS and Linux, and on Windows inside WSL.
- Tuning works with llama.cpp and splash.
- It does not tune on battery power.
- The quality tests run code the model wrote on your computer. Use them only with a model you trust.
- The built-in memory probe reads from the processor, so it understates GPU bandwidth on Apple silicon.

## Privacy

- No telemetry, analytics or crash reports.
- It talks only to the server you name, plus one anonymous release check a day in a terminal. Set `UIO_NO_UPDATE_CHECK=1` to turn it off.
- Results stay in one folder, which you can delete with `rm -rf ~/.cache/uio`. With `--apply`, a backup of your old settings stays next to your settings file.
- [PRIVACY.md](PRIVACY.md) has the details.

## Updates

Run `uio update` to install a new version. [More about updates](docs/updates.md)

## License

[MIT](LICENSE). The idea came from the MIT-licensed `inference-optimisation` agent skill; the code is our own. See [Contributing](CONTRIBUTING.md) and [Security](SECURITY.md).

Part of [Pareto Cybernetics](https://paretocybernetics.com/projects/ultra-inference-optimization/).
