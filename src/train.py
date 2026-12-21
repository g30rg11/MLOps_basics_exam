import json
import os
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = ROOT_DIR / "data" / "train.csv"
DEFAULT_TEST_PATH = ROOT_DIR / "data" / "test.csv"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "submission.csv"
DEFAULT_MODEL_PARAMS = {"n_estimators": 100, "max_depth": 5, "random_state": 1}

FEATURES = ["Pclass", "Sex", "SibSp", "Parch"]
TARGET = "Survived"


def parse_args():
    parser = ArgumentParser(
        description="Train the Titanic model and write predictions."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--n-estimators", type=int, default=DEFAULT_MODEL_PARAMS["n_estimators"]
    )
    parser.add_argument(
        "--max-depth", type=int, default=DEFAULT_MODEL_PARAMS["max_depth"]
    )
    parser.add_argument(
        "--random-state", type=int, default=DEFAULT_MODEL_PARAMS["random_state"]
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--split-random-state", type=int, default=42)
    parser.add_argument("--track", action="store_true", help="Log this run to MLflow")
    return parser.parse_args()


def load_data(
    train_path: Path = DEFAULT_TRAIN_PATH, test_path: Path = DEFAULT_TEST_PATH
):
    return pd.read_csv(train_path), pd.read_csv(test_path)


def prepare_data(train_data, test_data):
    X = pd.get_dummies(train_data[FEATURES])
    y = train_data[TARGET]
    X_test = pd.get_dummies(test_data[FEATURES])
    X_test = X_test.reindex(columns=X.columns, fill_value=0)
    return X, y, X_test


def train_model(X_train, y_train, model_params=None):
    params = DEFAULT_MODEL_PARAMS.copy()
    if model_params is not None:
        params.update(model_params)
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    return model


def predict(model, features):
    return model.predict(features)


def evaluate_model(model, X_val, y_val):
    return accuracy_score(y_val, predict(model, X_val))


def evaluate_metrics(model, X_val, y_val):
    predictions = predict(model, X_val)
    return {
        "val_accuracy": accuracy_score(y_val, predictions),
        "val_precision": precision_score(y_val, predictions, zero_division=0),
        "val_recall": recall_score(y_val, predictions, zero_division=0),
        "val_f1": f1_score(y_val, predictions, zero_division=0),
    }


def save_metrics(metrics, path):
    path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_predictions(model, X_test, test_data, output_path: Path = DEFAULT_OUTPUT_PATH):
    output = pd.DataFrame(
        {
            "PassengerId": test_data["PassengerId"],
            "Survived": predict(model, X_test),
        }
    )
    output.to_csv(output_path, index=False)


def log_run(model, X, metrics, params, train_path, output_path):
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("Titanic")
    with mlflow.start_run(run_name="RandomForest") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest",
            input_example=X.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        mlflow.log_dict(
            {"features": FEATURES, "model_columns": list(X.columns)}, "features.json"
        )
        mlflow.log_artifact(str(output_path))
        mlflow.log_artifact(str(ROOT_DIR / "metrics.json"))
        if (ROOT_DIR / "params.yaml").is_file():
            mlflow.log_artifact(str(ROOT_DIR / "params.yaml"))
        dvc_file = Path(f"{train_path}.dvc")
        if dvc_file.is_file():
            mlflow.log_artifact(str(dvc_file), artifact_path="dvc")
        print(f"Run ID: {run.info.run_id}")
        print(f"Model URI: {info.model_uri}")


def main(
    train_path: Path = DEFAULT_TRAIN_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    model_params=None,
    test_size=0.2,
    split_random_state=42,
    track=False,
):
    train_data, test_data = load_data(train_path, test_path)
    X, y, X_test = prepare_data(train_data, test_data)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=split_random_state, stratify=y
    )
    model = train_model(X_train, y_train, model_params)
    metrics = evaluate_metrics(model, X_val, y_val)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    final_model = train_model(X, y, model_params)
    save_predictions(final_model, X_test, test_data, output_path)
    print(f"Predictions saved to {output_path}")

    if track:
        save_metrics(metrics, ROOT_DIR / "metrics.json")
        params = {
            "model": "RandomForestClassifier",
            "n_estimators": final_model.n_estimators,
            "max_depth": final_model.max_depth,
            "random_state": final_model.random_state,
            "test_size": test_size,
            "split_random_state": split_random_state,
            "train_size": len(X_train),
            "validation_size": len(X_val),
        }
        log_run(final_model, X, metrics, params, train_path, output_path)


if __name__ == "__main__":
    args = parse_args()
    main(
        args.train,
        args.test,
        args.output,
        model_params={
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "random_state": args.random_state,
        },
        test_size=args.test_size,
        split_random_state=args.split_random_state,
        track=args.track,
    )
