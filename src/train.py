import argparse
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

FEATURES = ["Pclass", "Sex", "SibSp", "Parch"]
TARGET = "Survived"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Titanic Random Forest classifier"
    )

    parser.add_argument("--n-estimators", type=int, required=True)
    parser.add_argument("--max-depth", type=int, required=True)
    parser.add_argument("--random-state", type=int, required=True)
    parser.add_argument("--test-size", type=float, required=True)
    parser.add_argument("--split-random-state", type=int, required=True)

    return parser.parse_args()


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


def train_model(X_train, y_train, model_params):
    model = RandomForestClassifier(**model_params)

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_val, y_val):
    predictions = model.predict(X_val)

    metrics = {
        "val_accuracy": accuracy_score(y_val, predictions),
        "val_precision": precision_score(y_val, predictions, zero_division=0),
        "val_recall": recall_score(y_val, predictions, zero_division=0),
        "val_f1": f1_score(y_val, predictions, zero_division=0),
    }

    return metrics


def save_metrics(metrics):
    metrics_path = ROOT_DIR / "metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False),
        encoding="utf-8",
    )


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
    args = parse_args()

    model_params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "random_state": args.random_state,
    }

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Titanic")

    train_data, test_data = load_data()

    X, y, X_test = prepare_data(train_data, test_data)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.split_random_state,
        stratify=y,
    )

    with mlflow.start_run(run_name="RandomForest") as run:
        mlflow.log_params(vars(args))

        mlflow.log_params(
            {
                "model": "RandomForestClassifier",
                "train_size": len(X_train),
                "validation_size": len(X_val),
            }
        )

        model = train_model(X_train, y_train, model_params)

        metrics = evaluate_model(model, X_val, y_val)

        mlflow.log_metrics(metrics)
        save_metrics(metrics)

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        final_model = train_model(X, y, model_params)

        model_info = mlflow.sklearn.log_model(
            sk_model=final_model,
            name="random_forest",
            input_example=X.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        mlflow.log_dict(
            {
                "features": FEATURES,
                "model_columns": list(X.columns),
            },
            "features.json",
        )

        save_predictions(final_model, X_test, test_data)

        mlflow.log_artifact(str(ROOT_DIR / "submission.csv"))
        mlflow.log_artifact(str(ROOT_DIR / "metrics.json"))
        mlflow.log_artifact(str(ROOT_DIR / "params.yaml"))

        mlflow.log_artifact(
            str(DATA_DIR / "train.csv.dvc"),
            artifact_path="dvc",
        )

        print(f"Run ID: {run.info.run_id}")
        print(f"Model URI: {model_info.model_uri}")
        print("Training completed successfully")


if __name__ == "__main__":
    main()
