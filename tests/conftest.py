import pandas as pd
import pytest


@pytest.fixture
def passenger_frames():
    train = pd.DataFrame(
        {
            "PassengerId": list(range(1, 9)),
            "Survived": [0, 0, 0, 0, 1, 1, 1, 1],
            "Pclass": [1, 2, 1, 2] * 2,
            "Sex": ["male"] * 4 + ["female"] * 4,
            "SibSp": [0, 0, 1, 1] * 2,
            "Parch": [0, 1, 0, 1] * 2,
        }
    )
    test = (
        train.iloc[[4, 0, 7]]
        .drop(columns="Survived")
        .assign(PassengerId=[103, 101, 102])
    )
    return train, test
