import cProfile
import json
import os
import platform
import pstats
import sys
import time
import tracemalloc
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import train

OUT_DIR = Path(os.getenv("PROFILE_DIR", ROOT_DIR / "output" / "profile"))
REPEATS = int(os.getenv("PROFILE_REPEATS", "5"))
TOP_N = int(os.getenv("PROFILE_TOP", "15"))


def run_pipeline() -> dict:
    ctx: dict = {}

    def load():
        ctx["train_data"], ctx["test_data"] = train.load_data()

    def prepare():
        ctx["X"], ctx["y"], ctx["X_test"] = train.prepare_data(
            ctx["train_data"], ctx["test_data"]
        )
        (ctx["X_train"], ctx["X_val"], ctx["y_train"], ctx["y_val"]) = train_test_split(
            ctx["X"], ctx["y"], test_size=0.2, random_state=42, stratify=ctx["y"]
        )

    def fit_val():
        ctx["model"] = train.train_model(ctx["X_train"], ctx["y_train"])

    def evaluate():
        ctx["accuracy"] = train.evaluate_model(ctx["model"], ctx["X_val"], ctx["y_val"])

    def fit_full():
        ctx["model"] = train.train_model(ctx["X"], ctx["y"])

    def save():
        train.save_predictions(ctx["model"], ctx["X_test"], ctx["test_data"])

    return {
        "load_data": load,
        "prepare_data": prepare,
        "train_model (80%)": fit_val,
        "evaluate_model": evaluate,
        "train_model (100%)": fit_full,
        "save_predictions": save,
    }


def stage_timings() -> dict[str, dict[str, float]]:
    times: dict[str, list[float]] = {}
    for _ in range(REPEATS):
        for name, stage in run_pipeline().items():
            start = time.perf_counter()
            stage()
            times.setdefault(name, []).append(time.perf_counter() - start)
    result = {}
    for name, values in times.items():
        values.sort()
        result[name] = {"median_s": values[len(values) // 2], "min_s": values[0]}
    return result


def stage_memory() -> dict[str, dict[str, float]]:
    result = {}
    tracemalloc.start()
    for name, stage in run_pipeline().items():
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        stage()
        after, peak = tracemalloc.get_traced_memory()
        result[name] = {
            "peak_mb": (peak - before) / 2**20,
            "retained_mb": (after - before) / 2**20,
        }
    tracemalloc.stop()
    return result


def function_profile() -> list[dict]:
    profiler = cProfile.Profile()
    profiler.enable()
    train.main()
    profiler.disable()

    profiler.dump_stats(OUT_DIR / "train.prof")
    stats = pstats.Stats(profiler).sort_stats("cumulative")
    print(f"\n=== cProfile: топ-{TOP_N} функций по cumulative time ===")
    stats.print_stats(TOP_N)

    profiles = stats.get_stats_profile().func_profiles
    top = sorted(profiles.items(), key=lambda kv: kv[1].cumtime, reverse=True)[:TOP_N]
    return [
        {
            "function": f"{Path(p.file_name).name}:{p.line_number}({func})",
            "calls": p.ncalls,
            "tottime_s": p.tottime,
            "cumtime_s": p.cumtime,
        }
        for func, p in top
    ]


def scaling() -> list[dict]:
    train_data, test_data = train.load_data()
    X, y, _ = train.prepare_data(train_data, test_data)
    rows = []
    for n_jobs in (1, -1):
        for n_estimators in (10, 100, 300):
            model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=5, random_state=1, n_jobs=n_jobs
            )
            start = time.perf_counter()
            model.fit(X, y)
            rows.append(
                {
                    "n_estimators": n_estimators,
                    "n_jobs": n_jobs,
                    "fit_s": time.perf_counter() - start,
                }
            )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "in_docker": Path("/.dockerenv").exists(),
    }
    print("Окружение:", env)

    timings = stage_timings()
    total = sum(t["median_s"] for t in timings.values())
    print(f"\n=== Время по этапам (медиана из {REPEATS} прогонов) ===")
    for name, t in sorted(timings.items(), key=lambda kv: -kv[1]["median_s"]):
        share = 100 * t["median_s"] / total
        print(f"{name:<20} {t['median_s'] * 1000:9.1f} ms  {share:5.1f}%")
    print(f"{'ИТОГО':<20} {total * 1000:9.1f} ms")

    memory = stage_memory()
    print("\n=== Память по этапам (tracemalloc) ===")
    for name, m in memory.items():
        print(
            f"{name:<20} пик {m['peak_mb']:7.2f} MB   осталось {m['retained_mb']:7.2f} MB"
        )

    functions = function_profile()

    scale = scaling()
    print("=== Время обучения RandomForest ===")
    for r in scale:
        print(
            f"n_estimators={r['n_estimators']:<4} n_jobs={r['n_jobs']:<3} {r['fit_s'] * 1000:8.1f} ms"
        )

    report = {
        "environment": env,
        "stage_timings": timings,
        "stage_memory": memory,
        "top_functions": functions,
        "scaling": scale,
    }
    (OUT_DIR / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nОтчёт: {OUT_DIR / 'report.json'}, профиль: {OUT_DIR / 'train.prof'}")


if __name__ == "__main__":
    main()
