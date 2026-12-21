# Titanic baseline

The original [Titanic Tutorial by Alexis Cook, version 22](https://www.kaggle.com/code/alexisbcook/titanic-tutorial)
is preserved in [notebooks/titanic-tutorial.ipynb](notebooks/titanic-tutorial.ipynb)
under the [Apache 2.0 license](notebooks/LICENSE).

Run the baseline with Python 3.12 and local Titanic CSV files:

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
uv run --locked python -m src.train --train titanic/train.csv --test titanic/test.csv --output submission.csv
```

By default, the script reads `data/train.csv` and `data/test.csv` and writes
`submission.csv` in the project root.

Run the smoke, integration and end-to-end tests:

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
uv run --locked pytest
```

Once the environment is synced, the tests can also run with `--offline`.
All tests use synthetic passenger data.

Measure line coverage, including the CLI process started by the end-to-end test:

```powershell
uv run --locked pytest --cov=src --cov-report=term-missing
```
