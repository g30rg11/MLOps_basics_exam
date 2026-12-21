import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

warnings.filterwarnings("ignore", message="Since version 1.10")
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

import train

OUT_DIR = Path(os.getenv("ONNX_DIR", ROOT_DIR / "output" / "onnx"))
MODEL_PATH = OUT_DIR / "titanic_rf.onnx"
OPSET = 17


def median_ms(fn, repeats: int) -> float:
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return sorted(times)[repeats // 2] * 1000


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_data, test_data = train.load_data()
    X, y, X_test = train.prepare_data(train_data, test_data)
    model = train.train_model(X, y)
    columns = list(X.columns)
    print("Признаки модели:", columns)

    onx = to_onnx(
        model,
        initial_types=[("features", FloatTensorType([None, len(columns)]))],
        options={type(model): {"zipmap": False}},
        target_opset=OPSET,
    )
    onnx.helper.set_model_props(
        onx,
        {
            "features": json.dumps(columns),
            "source_features": json.dumps(train.FEATURES),
            "target": train.TARGET,
        },
    )
    onx.doc_string = "Titanic RandomForest (titanic-tutorial.ipynb)"
    onnx.checker.check_model(onx)
    onnx.save_model(onx, MODEL_PATH)
    print(f"Сохранено: {MODEL_PATH}")

    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    for i in sess.get_inputs():
        print(f"вход  {i.name}: {i.type} {i.shape}")
    for o in sess.get_outputs():
        print(f"выход {o.name}: {o.type} {o.shape}")

    X_np = X_test.to_numpy(np.float32)
    onnx_labels, onnx_proba = (
        np.asarray(o) for o in sess.run(None, {"features": X_np})
    )
    sk_labels = model.predict(X_test)
    sk_proba = model.predict_proba(X_test)

    mismatches = int(np.count_nonzero(onnx_labels != sk_labels))
    max_diff = float(np.abs(onnx_proba - sk_proba).max())
    print(f"\nНесовпадений классов: {mismatches} из {len(sk_labels)}")
    print(f"Макс. разница вероятностей: {max_diff:.2e}")
    if mismatches:
        raise SystemExit("ONNX-модель отвечает не так, как scikit-learn")

    one_df, one_np = X_test.iloc[:1], X_np[:1]
    bench = {
        "sklearn_batch_ms": median_ms(lambda: model.predict_proba(X_test), 30),
        "onnx_batch_ms": median_ms(lambda: sess.run(None, {"features": X_np}), 30),
        "sklearn_one_ms": median_ms(lambda: model.predict_proba(one_df), 200),
        "onnx_one_ms": median_ms(lambda: sess.run(None, {"features": one_np}), 200),
    }
    sizes = {
        "pickle_kb": len(pickle.dumps(model)) / 1024,
        "onnx_kb": MODEL_PATH.stat().st_size / 1024,
    }
    print(f"\n=== Скорость предсказания (медиана), {len(X_np)} пассажиров ===")
    print(
        f"scikit-learn  батч {bench['sklearn_batch_ms']:7.2f} ms   1 пассажир {bench['sklearn_one_ms']:6.3f} ms"
    )
    print(
        f"ONNX Runtime  батч {bench['onnx_batch_ms']:7.2f} ms   1 пассажир {bench['onnx_one_ms']:6.3f} ms"
    )
    print(
        f"Ускорение на 1 пассажире: x{bench['sklearn_one_ms'] / bench['onnx_one_ms']:.0f}"
    )
    print(
        f"\nРазмер: pickle {sizes['pickle_kb']:.0f} KB, onnx {sizes['onnx_kb']:.0f} KB"
    )

    report = {
        "model": str(MODEL_PATH.name),
        "opset": OPSET,
        "features": columns,
        "mismatches": mismatches,
        "max_proba_diff": max_diff,
        "benchmark": bench,
        "sizes": sizes,
    }
    (OUT_DIR / "export_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
