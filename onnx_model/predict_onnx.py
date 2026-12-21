import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", ROOT_DIR / "output" / "onnx" / "titanic_rf.onnx")
)
OUT_PATH = MODEL_PATH.parent / "submission_onnx.csv"


def main() -> None:
    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta()
    props = meta.custom_metadata_map
    columns = json.loads(props["features"])
    source_features = json.loads(props["source_features"])
    print(f"Модель: {MODEL_PATH.name} — {meta.description}")
    print("Признаки из метаданных:", columns)

    test_data = pd.read_csv(DATA_DIR / "test.csv")
    X = pd.get_dummies(test_data[source_features])
    X = X.reindex(columns=columns, fill_value=0).to_numpy(np.float32)

    input_name = sess.get_inputs()[0].name
    labels, proba = (np.asarray(o) for o in sess.run(None, {input_name: X}))

    pd.DataFrame({"PassengerId": test_data["PassengerId"], "Survived": labels}).to_csv(
        OUT_PATH, index=False
    )

    print(f"Предсказано пассажиров: {len(labels)}, выжило: {int(labels.sum())}")
    print(
        f"Пример вероятностей [не выжил, выжил]: {proba[:3].astype(float).round(3).tolist()}"
    )
    print("scikit-learn загружен:", "sklearn" in sys.modules)
    print(f"Сохранено: {OUT_PATH}")


if __name__ == "__main__":
    main()
