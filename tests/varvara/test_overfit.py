from sklearn.metrics import accuracy_score

from src.train import prepare_data, train_model

from ._adapter import sample_passengers


def test_model_can_overfit_a_tiny_learnable_training_set():
    raw = sample_passengers()
    X, y, _ = prepare_data(raw, raw.drop(columns="Survived"))
    model = train_model(X, y, model_params={"random_state": 1})

    # Training-set accuracy is intentional here; not a generalization score.
    assert accuracy_score(y, model.predict(X)) == 1.0
