from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = ROOT_DIR / "data" / "train.csv"
DEFAULT_TEST_PATH = ROOT_DIR / "data" / "test.csv"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "submission.csv"

FEATURES = ["Pclass", "Sex", "SibSp", "Parch"]
TARGET = "Survived"


def load_data(
    train_path: Path = DEFAULT_TRAIN_PATH, test_path: Path = DEFAULT_TEST_PATH
):
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    return train_data, test_data


def prepare_data(train_data, test_data):
    X = pd.get_dummies(train_data[FEATURES])
    y = train_data[TARGET]

    X_test = pd.get_dummies(test_data[FEATURES])
    # Prediction uses the columns and order learned from the training data.
    X_test = X_test.reindex(columns=X.columns, fill_value=0)

    return X, y, X_test


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=1,
    )

    model.fit(X_train, y_train)

    return model


def predict(model, features):
    return model.predict(features)


def evaluate_model(model, X_val, y_val):
    predictions = predict(model, X_val)
    accuracy = accuracy_score(y_val, predictions)

    return accuracy


def save_predictions(model, X_test, test_data, output_path: Path = DEFAULT_OUTPUT_PATH):
    predictions = predict(model, X_test)

    output = pd.DataFrame(
        {
            "PassengerId": test_data["PassengerId"],
            "Survived": predictions,
        }
    )

    output.to_csv(output_path, index=False)


def main(
    train_path: Path = DEFAULT_TRAIN_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
):
    train_data, test_data = load_data(train_path, test_path)

    X, y, X_test = prepare_data(train_data, test_data)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = train_model(X_train, y_train)

    accuracy = evaluate_model(model, X_val, y_val)

    print(f"Validation accuracy: {accuracy:.4f}")

    model = train_model(X, y)

    save_predictions(model, X_test, test_data, output_path)

    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Train the Titanic model and write predictions."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    main(args.train, args.test, args.output)
