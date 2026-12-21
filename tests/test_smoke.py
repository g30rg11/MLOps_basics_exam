from src.train import predict, prepare_data, train_model


def test_random_forest_trains_and_predicts(passenger_frames):
    train, test = passenger_frames
    train_features, target, test_features = prepare_data(train, test)

    model = train_model(train_features, target)
    predictions = predict(model, test_features)

    assert len(model.estimators_) == 100
    assert model.max_depth == 5
    assert model.random_state == 1
    assert len(predictions) == len(test)
    assert set(predictions) <= {0, 1}
