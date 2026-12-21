import numpy as np

from src.train import prepare_data, train_model

from ._adapter import sample_passengers


def test_permuting_passengers_only_permutes_predictions():
    raw = sample_passengers()
    test = raw.drop(columns="Survived")
    X, y, X_test = prepare_data(raw, test)
    model = train_model(X, y, model_params={"random_state": 1})
    expected = model.predict(X_test)

    order = np.random.default_rng(17).permutation(len(test))
    shuffled = test.iloc[order].reset_index(drop=True)
    _, _, X_shuffled = prepare_data(raw, shuffled)
    actual = model.predict(X_shuffled)

    np.testing.assert_array_equal(actual, expected[order])


def test_irrelevant_column_does_not_change_predictions():
    raw = sample_passengers()
    test = raw.drop(columns="Survived")
    X, y, X_test = prepare_data(raw, test)
    model = train_model(X, y, model_params={"random_state": 1})
    modified = test.assign(UnusedNote="irrelevant")
    _, _, X_modified = prepare_data(raw, modified)

    np.testing.assert_array_equal(model.predict(X_modified), model.predict(X_test))
