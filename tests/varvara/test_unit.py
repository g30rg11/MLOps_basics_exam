import pandas as pd

from src.train import prepare_data

from ._adapter import sample_passengers


def test_preprocessing_selects_only_expected_features():
    raw = sample_passengers()
    X, y, X_test = prepare_data(raw, raw.drop(columns="Survived"))

    assert set(X.columns) == {
        "Pclass",
        "SibSp",
        "Parch",
        "Sex_female",
        "Sex_male",
    }
    assert len(X) == len(raw)
    assert list(X_test.columns) == list(X.columns)
    pd.testing.assert_series_equal(y, raw["Survived"])


def test_sex_is_encoded_correctly():
    raw = sample_passengers()
    X, _, _ = prepare_data(raw, raw.drop(columns="Survived"))

    assert (
        X["Sex_female"].astype(int).tolist()
        == (raw["Sex"] == "female").astype(int).tolist()
    )
    assert (
        X["Sex_male"].astype(int).tolist()
        == (raw["Sex"] == "male").astype(int).tolist()
    )


def test_preprocessing_does_not_modify_input():
    raw = sample_passengers()
    test = raw.drop(columns="Survived")
    original_train = raw.copy(deep=True)
    original_test = test.copy(deep=True)

    prepare_data(raw, test)

    pd.testing.assert_frame_equal(raw, original_train)
    pd.testing.assert_frame_equal(test, original_test)


def test_missing_sex_category_uses_training_columns():
    raw = sample_passengers()
    only_males = raw.loc[raw["Sex"] == "male"].drop(columns="Survived")
    X, _, X_test = prepare_data(raw, only_males)

    assert list(X_test.columns) == list(X.columns)
    assert (X_test["Sex_female"] == 0).all()
    assert (X_test["Sex_male"] == 1).all()
