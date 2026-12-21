import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from src.train import prepare_data

from ._adapter import sample_passengers

passenger_rows = st.lists(
    st.tuples(
        st.integers(1, 3),
        st.sampled_from(["female", "male"]),
        st.integers(0, 8),
        st.integers(0, 6),
    ),
    min_size=1,
    max_size=40,
)


@given(rows=passenger_rows)
@settings(max_examples=40, deadline=None)
def test_valid_passengers_preserve_rows_and_one_hot_encoding(rows):
    test = pd.DataFrame(rows, columns=["Pclass", "Sex", "SibSp", "Parch"])
    X, _, X_test = prepare_data(sample_passengers(), test)

    assert len(X_test) == len(test)
    assert list(X_test.columns) == list(X.columns)
    assert np.isfinite(X_test.to_numpy(dtype=float)).all()
    assert (
        X_test[["Sex_female", "Sex_male"]].astype(int).sum(axis=1) == 1
    ).all()
    assert X_test["Sex_female"].astype(int).tolist() == (
        test["Sex"] == "female"
    ).astype(int).tolist()
    for column in ["Pclass", "SibSp", "Parch"]:
        assert X_test[column].tolist() == test[column].tolist()
