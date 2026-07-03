# Contributing to regdiag

Thanks for considering a contribution!

## Setup

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/regdiag.git
cd regdiag
pip install -e ".[dev]"
```

## Running tests

```bash
pytest
```

Statistical functions in `stats.py` are cross-checked against statsmodels in
`tests/test_stats.py` — if you change a formula, keep those tests passing.

## Linting

```bash
ruff check src tests
```

## Pull requests

- Keep changes focused and add/adjust tests for any behavior change.
- Run `pytest` and `ruff check` locally before opening a PR.
- Describe the "why," not just the "what," in the PR description.
