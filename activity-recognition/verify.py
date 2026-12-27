from pathlib import Path
import numpy as np, pandas as pd

r = Path("results")
m = pd.read_csv(r / "metrics.csv")
a = np.load(r / "predictions.npz")
assert len(list(Path("runs").glob("*.pt"))) == 75
assert len(m) == 4500 and not m.isna().any().any()
assert len(pd.read_csv(r / "learning.csv")) == 1125
assert len(pd.read_csv(r / "paired.csv")) == 19
assert len(pd.read_csv(r / "latency.csv")) == 5000
for row in m[m.subject == 0].itertuples():
    y = a["y"]
    p = a[f"{row.sensor}_{row.seed}_{row.model}_{row.condition}"]
    assert len(y) == len(p) == 2947 and np.isclose((y == p).mean(), row.accuracy)
    assert np.isclose(
        np.mean(
            [
                2 * ((p == k) & (y == k)).sum() / ((p == k).sum() + (y == k).sum())
                for k in range(6)
            ]
        ),
        row.f1,
    )
assert (np.load(r / "confusion.npy").sum((1, 2)) == 5 * 2947).all()
print("All 450 prediction vectors match the reported accuracies and macro F1 scores.")
