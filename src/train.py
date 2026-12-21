from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

FEATURES = ["Pclass", "Sex", "SibSp", "Parch"]
TARGET = "Survived"


def load_data():
    train_data = pd.read_csv(DATA_DIR / "train.csv")
    test_data = pd.read_csv(DATA_DIR / "test.csv")

    return train_data, test_data


def prepare_data(train_data, test_data):
    X = pd.get_dummies(train_data[FEATURES])
    y = train_data[TARGET]

    X_test = pd.get_dummies(test_data[FEATURES])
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


def evaluate_model(model, X_val, y_val):
    predictions = model.predict(X_val)
    accuracy = accuracy_score(y_val, predictions)

    return accuracy


def save_predictions(model, X_test, test_data):
    predictions = model.predict(X_test)

    output = pd.DataFrame(
        {
            "PassengerId": test_data["PassengerId"],
            "Survived": predictions,
        }
    )

    output.to_csv(ROOT_DIR / "submission.csv", index=False)


def main():
    train_data, test_data = load_data()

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

    save_predictions(model, X_test, test_data)

    print("Predictions saved to submission.csv")


if __name__ == "__main__":
    main()
