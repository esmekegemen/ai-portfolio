"""Fit locked comparisons on development and predict reserved observations."""

from pathlib import Path
from itertools import product
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

D = Path(os.environ.get("FLUENCY_WORK", Path(__file__).parent / "work"))
O = D / "results"
SEED = 486
features = ["point", "tied", "gauss", "number"]
models = ["prior"] + features


def archive(name):
    with np.load(D / (name + ".npz")) as z:
        return {w: z[w].astype(float) for w in z}


def cosine(a, b):
    return 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def prepare(C):
    """Estimate per-name means and shrink variances toward their within-name average."""
    C = {k: v for k, v in C.items() if len(v) >= 5}
    mean = {k: v.mean(axis=0) for k, v in C.items()}
    vs = {k: v.var(axis=0, ddof=1) for k, v in C.items()}
    var = {k: 0.75 * v + 0.25 * v.mean() + 1e-5 for k, v in vs.items()}
    return mean, var


def distances(a, b, M, V, N):
    z = [np.nan] * 4
    if a in M and b in M:
        u, v = V[a], V[b]
        m = (u + v) / 2
        delta = (M[a] - M[b]) ** 2
        z[:3] = [
            cosine(M[a], M[b]),
            delta.sum() / 8,
            (delta / (8 * m) + 0.5 * np.log(m / np.sqrt(u * v))).sum(),
        ]
    if a in N and b in N:
        z[3] = cosine(N[a], N[b])
    return z


def split(d, ds):
    """Recreate the original reserve before removing any uncovered observations."""
    groups = d.subject.unique() if ds == "participants" else d.index.to_numpy()
    idx = np.random.default_rng(SEED).choice(
        groups, int(np.ceil(0.2 * len(groups))), replace=False
    )
    return d.subject.isin(idx) if ds == "participants" else d.index.isin(idx)


def fit(train, test, features):
    """Fit one distance at a time; fractional votes enter through sample weights."""
    q = train.q.to_numpy()
    d = test.copy()
    d["p_prior"] = q.mean()
    for m in features:
        x = train[m].to_numpy()
        avg = x.mean()
        sd = max(x.std(), 1e-10)
        z = ((x - avg) / sd)[:, None]
        f = LogisticRegression(C=1, max_iter=1000, solver="lbfgs")
        f.fit(
            np.vstack((z, z)),
            np.r_[np.zeros(len(q)), np.ones(len(q))],
            sample_weight=np.r_[1 - q, q],
        )
        d["p_" + m] = f.predict_proba((test[[m]].to_numpy() - avg) / sd)[:, 1]
    return d


def oof(d, ds, features):
    folds = (
        GroupKFold(5).split(d, groups=d.subject)
        if ds == "participants"
        else KFold(5, shuffle=True, random_state=SEED).split(d)
    )
    return pd.concat(
        [
            fit(d.iloc[i], d.iloc[j], features).assign(fold=k + 1)
            for k, (i, j) in enumerate(folds)
        ]
    ).sort_index()


def metrics(d, ds, m):
    e = d if ds == "participants" else d[~np.isclose(d.q, 0.5)]
    y = (e.q > 0.5).astype(int)
    p = e["p_" + m]
    b = (p >= 0.5).astype(int)
    return dict(
        n=len(d),
        n_hard=len(e),
        positive=int(y.sum()),
        calls=int(b.sum()),
        tp=int((y * b).sum()),
        macro=f1_score(y, b, labels=[0, 1], average="macro"),
        precision=precision_score(y, b, zero_division=0),
        recall=recall_score(y, b, zero_division=0),
        auc=roc_auc_score(y, p),
        mse=((d["p_" + m] - d.q) ** 2).mean(),
    )


def conf(g, m):
    return np.bincount(
        2 * g.q.to_numpy(int) + (g["p_" + m] >= 0.5).to_numpy(int), minlength=4
    )


def macro(c):
    tn, fp, fn, tp = c.T

    def ratio(x, y):
        return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y != 0)

    return 0.5 * (ratio(2 * tp, 2 * tp + fp + fn) + ratio(2 * tn, 2 * tn + fp + fn))


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def inference(d, ds):
    """Use paired speaker clusters or rated pairs as the resampling unit."""
    rng = np.random.default_rng(487)
    R = 10000
    if ds == "participants":
        g = list(d.groupby("subject"))
        n = len(g)
        a, b = [np.stack([conf(v, m) for k, v in g]) for m in ["gauss", "point"]]
        obs = macro(a.sum(0)) - macro(b.sum(0))
        draw = rng.integers(n, size=(R, n))
        # Exact paired speaker swaps under exchangeable model predictions.
        swap = np.array(list(product([0, 1], repeat=n)))[:, :, None]
        perm = macro(np.where(swap, a, b).sum(1)) - macro(np.where(swap, b, a).sum(1))
        return dict(
            n=n,
            gain=obs,
            ci=interval(macro(a[draw].sum(1)) - macro(b[draw].sum(1))),
            p_exact=float(np.mean(np.abs(perm) >= abs(obs) - 1e-12)),
        )
    res = {}
    boot = {}
    for label, sel in [
        ("disputed", np.maximum(d.q, 1 - d.q) < 0.8),
        ("clear", np.maximum(d.q, 1 - d.q) >= 0.8),
    ]:
        e = d[sel]
        err = {m: (e["p_" + m] - e.q).to_numpy() ** 2 for m in models}
        gain = err["point"] - err["gauss"]
        base = err["prior"] - err["gauss"]
        idx = rng.integers(len(e), size=(R, len(e)))
        boot[label] = gain[idx].mean(1)
        res[label] = dict(
            n=len(e),
            mse={k: v.mean() for k, v in err.items()},
            gain=gain.mean(),
            ci=interval(boot[label]),
            prior_gain=base.mean(),
            prior_ci=interval(base[idx].mean(1)),
        )
    res["interaction"] = res["disputed"]["gain"] - res["clear"]["gain"]
    res["interaction_ci"] = interval(boot["disputed"] - boot["clear"])
    return res


def main():
    O.mkdir(exist_ok=True, parents=True)
    raw = {ds: pd.read_csv(D / (ds + "_clean.csv")) for ds in ["participants", "raters"]}
    N = archive("number_vectors")
    A = archive("vectors_a")
    B = archive("vectors_b")
    E = archive("vectors_early")
    P = {k: np.concatenate([c[k] for c in (A, B) if k in c]) for k in set(A) | set(B)}
    variants = dict(early=E, expanded=P, shard_a=A, shard_b=B)
    rows = []
    covers = []
    inf = {}
    termstats = {}
    terms = set.union(*[set(d.a) | set(d.b) for d in raw.values()])
    for variant, ctx in variants.items():
        M, V = prepare(ctx)
        termstats[variant] = dict(
            terms=len(M),
            common=len(M.keys() & N.keys()),
            contexts=sum(len(ctx[t]) for t in M),
            total_terms=len(terms),
        )
        for ds, d0 in raw.items():
            d = d0.copy()
            d["hold"] = split(d, ds)
            d[features] = [distances(a, b, M, V, N) for a, b in zip(d.a, d.b)]
            common = d.dropna(subset=features)
            dev = common[~common.hold]
            test = common[common.hold]
            covers.append(
                dict(
                    variant=variant,
                    target=ds,
                    raw=len(d),
                    bert=int(d.point.notna().sum()),
                    number=int(d.number.notna().sum()),
                    common=len(common),
                    dev=len(dev),
                    test=len(test),
                )
            )

            def record(z, stage, ff):
                for m in ["prior"] + ff:
                    rows.append(
                        dict(
                            variant=variant,
                            target=ds,
                            stage=stage,
                            model=m,
                            **metrics(z, ds, m),
                        )
                    )

            # Compare the two disjoint text sources only on identical development rows.
            if variant.startswith("shard"):
                both = {k for k in A.keys() & B.keys() if len(A[k]) >= 5 and len(B[k]) >= 5}
                dev = dev[dev.a.isin(both) & dev.b.isin(both)]
                record(oof(dev, ds, features), "matched_oof", features)
                continue
            pred = oof(dev, ds, features)
            record(pred, "oof", features)
            pred.to_csv(O / f"{variant}_{ds}_oof.csv", index=False)
            held = fit(dev, test, features)
            record(held, "held", features)
            held.to_csv(O / f"{variant}_{ds}_held.csv", index=False)
            inf[variant + "_" + ds] = inference(held, ds)
            if variant == "expanded":
                # Same early eligible TEST rows; full expanded development training retained.
                M0, _ = prepare(E)
                old = held.a.isin(M0) & held.b.isin(M0)
                for tag, sel in [("original_rows", old), ("added_rows", ~old)]:
                    if sel.any():
                        record(held[sel], tag, features)
                # Single-representation coverage is reported separately from the head-to-head score.
                for tag, ff in [("bert_only", features[:3]), ("number_only", ["number"])]:
                    x = d.dropna(subset=ff)
                    record(fit(x[~x.hold], x[x.hold], ff), tag, ff)
    pd.DataFrame(rows).to_csv(O / "scores.csv", index=False)
    pd.DataFrame(covers).to_csv(O / "coverage.csv", index=False)
    (O / "inference.json").write_text(json.dumps(inf, indent=2))
    (O / "vocabulary.json").write_text(json.dumps(termstats, indent=2))
    cw = pd.DataFrame({"term": sorted(terms)})
    for k, c in variants.items():
        cw[k] = cw.term.map({t: len(v) for t, v in c.items()}).fillna(0).astype(int)
    cw["numberbatch"] = cw.term.isin(N)
    cw.to_csv(O / "term_coverage.csv", index=False)


if __name__ == "__main__":
    main()
