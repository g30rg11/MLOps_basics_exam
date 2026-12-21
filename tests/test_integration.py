import pandas as pd

from src.train import prepare_data, save_predictions, train_model


def test_aligned_features_flow_through_model_to_submission(passenger_frames, tmp_path):
    train, test = passenger_frames
    test = test.assign(Sex=["female", "unseen", "female"])
    train_features, target, test_features = prepare_data(train, test)

    assert list(test_features.columns) == list(train_features.columns)
    assert test_features["Sex_female"].tolist() == [1, 0, 1]
    assert test_features["Sex_male"].tolist() == [0, 0, 0]
    assert "Sex_unseen" not in test_features

    model = train_model(train_features, target)
    output_path = tmp_path / "submission.csv"
    save_predictions(model, test_features, test, output_path)

    submission = pd.read_csv(output_path)
    assert list(submission.columns) == ["PassengerId", "Survived"]
    assert submission["PassengerId"].tolist() == test["PassengerId"].tolist()
    assert submission["Survived"].tolist() == model.predict(test_features).tolist()
