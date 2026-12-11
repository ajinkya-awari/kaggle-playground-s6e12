"""Smoke test on synthetic data for all three task types."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import run

rng = np.random.default_rng(0)
x = rng.random(300)
targets = {
    "binary": (x > 0.5).astype(int),
    "multiclass": np.array(["a", "b", "c"])[(x * 3).astype(int)],
    "regression": x * 10,
}
for task, y in targets.items():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        frame = pd.DataFrame({"id": range(300), "x": x, "colour": rng.choice(["red", "blue"], 300)})
        frame.assign(target=y).to_csv(d / "train.csv", index=False)
        frame.to_csv(d / "test.csv", index=False)
        pd.DataFrame({"id": range(300), "target": 0}).to_csv(d / "sample_submission.csv", index=False)
        for library in ("lightgbm", "xgboost"):
            score = run(d, d / "submission.csv", folds=3, library=library)
            assert (score < 1.0) if task == "regression" else (score > 0.9), (task, library, score)
        out = pd.read_csv(d / "submission.csv")
        assert len(out) == 300 and out["target"].notna().all(), task
print("ok")
