"""Refit the final classifiers without corpus downloads; check every test probability."""

from pathlib import Path
import pandas as pd
import numpy as np
from final_analysis import fit, features, models, inference
import json

import os
P = Path(os.environ.get("FLUENCY_WORK", Path(__file__).parent / "work")) / "results"
if not (P / "expanded_participants_oof.csv").exists():
    raise SystemExit("Run python run_project.py full first to build local features.")
for ds in ("participants", "raters"):
    tr = pd.read_csv(P / f"expanded_{ds}_oof.csv")
    te = pd.read_csv(P / f"expanded_{ds}_held.csv")
    assert (
        not set(tr.subject) & set(te.subject)
        if ds == "participants"
        else not set(zip(tr.a, tr.b)) & set(zip(te.a, te.b))
    )
    pred = fit(tr, te, features)
    cols = ["p_" + m for m in models]
    diff = np.max(abs(te[cols].values - pred[cols].values))
    assert diff < 1e-5, (ds, diff)
    print(ds, "maximum probability difference:", diff)
    print(json.dumps(inference(pred, ds), indent=1))
