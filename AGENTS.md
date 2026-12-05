# Repository Guidelines

## Project structure

LoopLens develops lenses that read what Inkling 2 Mini is computing from its activations. Start with `claudelog/overview.md` for current results and `CLAUDE.md` for the model and scoring setup.

- Keep experiment scripts at the repository root. Reuse `utils.py` for loading questions, harvesting activations, and scoring lenses.
- `data/` holds question sets, `acts/local/` holds cached activations, and `runs/<name>/` holds per-question results and judge records. Git ignores activations, runs, and weights.
- Develop submissions in the separate `looped-lens-challenge/` checkout. Copy the changed submission folder into `entries/` before committing.

## Setup and development commands

Run commands from the repository root with Python 3.12 or newer.

- `uv sync --locked` installs dependencies in `.venv/`. The `mechtools` dependency requires GitHub SSH access.
- `source .venv/bin/activate` selects the project interpreter. Use `uv add` to add dependencies.
- `python dashboard.py` rebuilds `figures/dashboard.html` from labeled runs and `dashboard_template.html`. Scripts that import `utils.py`, including the dashboard, need the challenge checkout, CUDA, and an `NDIF_KEY` loaded from `.env`.

## Coding style

Use four-space indentation, `snake_case` for functions and variables, and `UPPER_SNAKE_CASE` for constants. Keep imports at the top, use the `from mechtools import *` prelude, and divide experiment scripts into `#%%` cells. Some cells launch remote jobs when the file runs. Check which cells are enabled first. The root project has no configured formatter or linter.

## Testing and evaluation

This repository validates lenses against `data/clean.jsonl`. Choose settings on dev, then confirm the same settings on holdout. This command scores the starter lens on dev using cached activations and judge records.

```sh
python -c 'from utils import load_set, score_lens; score_lens(load_set("dev"), "acts/local", name="starter_dev_check")'
```

`testset.py` builds and audits evaluation data. The root project has no unit-test runner or coverage threshold.

## Commits and pull requests

Use a descriptive subject naming the affected dataset, lens, or script. For experiment PRs, give the run command, split, judge, and score against the baseline. Record the result in `claudelog/experiments/E<nn>_<short_name>.md` and add a line to its index.
