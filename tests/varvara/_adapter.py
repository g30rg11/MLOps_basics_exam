"""Synthetic data shared by our Titanic tests."""

import pandas as pd


def sample_passengers():
    """Synthetic valid input with a deliberately learnable relationship."""
    rows = []
    for i in range(12):
        female = i % 2 == 0
        rows.append(
            {
                "PassengerId": i + 1,
                "Pclass": 1 + i % 3,
                "Sex": "female" if female else "male",
                "SibSp": i % 3,
                "Parch": (i // 2) % 2,
                "Survived": int(female),
            }
        )
    return pd.DataFrame(rows)
