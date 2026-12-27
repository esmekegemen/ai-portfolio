from pathlib import Path
import pandas as pd
import numpy as np
import gzip
import os

D = Path(os.environ.get("FLUENCY_WORK", Path(__file__).resolve().parent / "work"))
D.mkdir(exist_ok=True, parents=True)
t = pd.concat([pd.read_csv(D / x) for x in ["participants_clean.csv", "raters_clean.csv"]])
need = {s.replace(" ", "_"): s for s in set(t.a) | set(t.b)}
out = {}
with gzip.open(D / "numberbatch.gz", "rb") as f:
    print("header", next(f).decode().strip())
    for row in f:
        w, _, v = row.partition(b" ")
        w = w.decode().removeprefix("/c/en/")
        if w in need:
            out[need[w]] = np.fromstring(v.decode(), sep=" ")
np.savez_compressed(D / "number_vectors.npz", **out)
print(len(out))
