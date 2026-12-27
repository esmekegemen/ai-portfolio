"""Exploratory development-only check: does Gaussian distance add to Numberbatch?"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from final_analysis import O, metrics


def main():
    rows = []
    for target in ("participants", "raters"):
        d = pd.read_csv(O / f"expanded_{target}_oof.csv")
        for names in (["number"], ["number", "gauss"]):
            z = d.copy()
            for fold in sorted(d.fold.unique()):
                train = d.fold != fold
                test = ~train
                x = d.loc[train, names].to_numpy()
                avg = x.mean(0)
                sd = x.std(0)
                q = d.loc[train, "q"].to_numpy()
                x = (x - avg) / sd
                reg = LogisticRegression(C=1, solver="lbfgs", max_iter=1000)
                reg.fit(
                    np.vstack((x, x)),
                    np.r_[q * 0, q * 0 + 1],
                    sample_weight=np.r_[1 - q, q],
                )
                z.loc[test, "p_check"] = reg.predict_proba(
                    (d.loc[test, names].to_numpy() - avg) / sd
                )[:, 1]
            rows.append(
                dict(target=target, features="+".join(names), **metrics(z, target, "check"))
            )
    pd.DataFrame(rows).to_csv(O / "increment.csv", index=False)


if __name__ == "__main__":
    main()
