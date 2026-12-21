import subprocess
import sys
from pathlib import Path

import pandas as pd


def test_cli_creates_submission_from_csv(passenger_frames, tmp_path):
    train, test = passenger_frames
    train_path = tmp_path / "training passengers.csv"
    test_path = tmp_path / "test passengers.csv"
    output_path = tmp_path / "submission.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "--train",
            str(train_path),
            "--test",
            str(test_path),
            "--output",
            str(output_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    submission = pd.read_csv(output_path)
    assert list(submission.columns) == ["PassengerId", "Survived"]
    assert submission["PassengerId"].tolist() == [103, 101, 102]
    assert submission["Survived"].tolist() == [1, 0, 1]
