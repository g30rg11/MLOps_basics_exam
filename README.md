# Titanic baseline

The original [Titanic Tutorial by Alexis Cook, version 22](https://www.kaggle.com/code/alexisbcook/titanic-tutorial)
is preserved in [notebooks/titanic-tutorial.ipynb](notebooks/titanic-tutorial.ipynb)
under the [Apache 2.0 license](notebooks/LICENSE).

Run the baseline with Python 3.12 and local Titanic CSV files:

```powershell
uv run --locked python -m src.train --train titanic/train.csv --test titanic/test.csv --output submission.csv
```

By default, the script reads `data/train.csv` and `data/test.csv` and writes
`submission.csv` in the project root.
