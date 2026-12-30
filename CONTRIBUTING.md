# Contributing to Kindling

This is for people changing Kindling itself, and for AI tools helping them. If you want to
use it, start with the [README](README.md).

## Two rules

1. **A plain `pip install` has to give people a working recommender.** At run time Kindling
   needs only numpy, pandas and scipy. The heavy math and the recommend path are in the Rust
   core, `kindling_core`, and there is no Python fallback. Anything else is an optional extra.
2. **A new idea has to beat the benchmark.** Each scoring layer is a closed-form solution or
   a counting statistic, and it switches on because of something measured in the data. Record
   what you tried in [EXPERIMENTS.md](docs/EXPERIMENTS.md), especially if it didn't work.

## Set up

You need Python 3.11 or newer and a [Rust toolchain](https://rustup.rs).

```bash
pip install -e ".[dev,serve,bench]"
```

Run that again after any change in `native/kindling_core/`. Otherwise Python keeps using the
old compiled core, and your results will be wrong without an error.

## Check your change

```bash
ruff check .
ruff format --check .
mypy
pytest
python bench/check_gate.py
```

- A warning fails the tests.
- `check_gate.py` downloads MovieLens-1M the first time, then fails if accuracy (NDCG@10) has
  dropped below the figure in `bench/gates.toml`. Run it before you claim anything is faster
  or more accurate.
- CI runs all of these on every pull request.

## Where things are

| Path | What it holds |
|---|---|
| `src/kindling/` | The Python package: `Engine`, serving, dataset loaders |
| `native/kindling_core/` | The Rust core: the scoring math and the recommend path |
| `bench/` | The accuracy check, benchmarks and saved reports |
| `examples/` | Complete programs, run by the tests |
| `tests/` | Unit, property and integration tests |
| `docs/` | [Everything written down](docs/README.md), including [the architecture and what switches each layer on](docs/REFERENCE.md) |

## Style

- Python: lines up to 100 characters, with types and docstrings on anything public. Import
  optional packages only where they're used.
- Rust: keep the interface to Python small, and release the GIL when recommending in batches.

## Pull requests

- Branch from `master`, and make each logical change its own commit.
- Update the docs your change affects. If people using Kindling would notice it, add a line
  under "Unreleased" at the top of [CHANGELOG.md](CHANGELOG.md), adding that heading if it
  isn't there.
- Contributions are under the [Apache 2.0 license](LICENSE), like the rest of Kindling.
