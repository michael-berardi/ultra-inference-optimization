# ultra-inference-optimization

Find faster settings for an AI model running on your own computer, and see the measurements behind each change.

[Website](https://paretocybernetics.com/projects/ultra-inference-optimization/) · [Guide](docs/guide.md) · [Method](docs/METHOD.md) · [Releases](https://github.com/michael-berardi/ultra-inference-optimization/releases) · [Changelog](CHANGELOG.md)

Speed tests on local models are easy to get wrong. Results drift from run to run, and a repeated prompt can look fast only because it was remembered. This tool, called `uio` on the command line, changes one setting at a time, compares it with fresh tests of your current settings, and keeps a change only when the gain is clearly real and the answers do not get worse.

## Install

You need Python 3.10 or newer. On macOS and Linux:

```sh
curl -fsSL https://github.com/michael-berardi/ultra-inference-optimization/releases/latest/download/install.sh | sh
```

You can also install a fixed version with uv:

```sh
uv tool install "git+https://github.com/michael-berardi/ultra-inference-optimization@v0.4.0"
```

On Windows it runs inside WSL. [Windows and other ways to install](docs/guide.md#install)

## First use

See what your computer has, then measure a model server that is already running:

```sh
uio --human probe
uio --human bench --base-url http://127.0.0.1:8080
```

To look for better settings, you need llama-server or splash and a [settings file for your model](docs/guide.md#commands), here called `model.json`. Stop any server that uses the same port, then give it a time limit:

```sh
uio --human tune --profile model.json --budget 45m
```

This starts its own llama-server and tells you what it found; add `--engine splash` if you use splash. Your settings stay as they are unless you add `--apply`.

## What it does

- **Estimates the limit.** It works out roughly how fast your memory lets the model run, so you know whether there is much to gain.
- **Checks answers too.** A faster setting is thrown out if the model gets worse at finding a fact in a long text. Optional coding tests run code the model wrote on your computer, so use them only with a model you trust.
- **Tests the winner again.** With `--apply`, the gain has to show up a second time before your settings change.
- **Stops when it should.** It stops looking when time is up or the gains get too small to measure, though the last tests can run a little longer. It does not tune on battery power.

Tuning works with llama.cpp and splash. Measuring also works with other servers that answer in the OpenAI format and report token counts.

## An honest example

In one real run on an Apple M5 Max, it tried several settings and kept none. The settings in use were already the best of those it tested. [The full run](docs/guide.md#a-real-run)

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
