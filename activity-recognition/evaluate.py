from train import *
import pandas as pd, platform, json

x, y = get("test")
ids = np.load("test.npz")["s"]
out = Path("results")
out.mkdir(exist_ok=True)
rows = []
curves = []
preds = {}


def record(p, condition):
    preds[f"{sensor}_{seed}_{name}_{condition}"] = p
    for subject in [0, *np.unique(ids)]:
        use = (ids == subject) if subject else np.ones(len(ids), bool)
        cm = np.bincount(6 * y.numpy()[use] + p[use], minlength=36).reshape(6, 6)
        d = cm.diagonal()
        rows.append(
            dict(
                model=name,
                seed=seed,
                sensor=sensor,
                condition=condition,
                subject=subject,
                accuracy=d.sum() / cm.sum(),
                precision=(d / cm.sum(0).clip(1)).mean(),
                recall=(d / cm.sum(1)).mean(),
                f1=(2 * d / (cm.sum(0) + cm.sum(1))).mean(),
                epoch=ck["epoch"],
                seconds=ck["seconds"],
            )
        )


@t.inference_mode()
def predict(a):
    return t.cat([m(z) for z in a.split(256)]).argmax(1).numpy()


for sensor, seed, name in jobs:
    ck = t.load(f"runs/{sensor}_{seed}_{name}.pt", weights_only=True)
    curves.extend([[sensor, seed, name, *r] for r in ck["history"]])
    a = x[:, :, sensors[sensor]].contiguous()
    m = Net(name, a.size(-1)).eval()
    m.load_state_dict(ck["weights"])
    record(predict(a), "clean")
    if sensor == "both":
        noise = t.randn(x.shape, generator=t.Generator().manual_seed(10000 + seed))
        for sigma in [0.1, 0.25, 0.5, 1.0]:
            record(predict(x + noise * sigma), f"n{sigma}")
        for label, k in [
            ("noAcc", slice(6)),
            ("noGyro", slice(6, None)),
            *[(f"ch{i}", i) for i in range(9)],
        ]:
            z = x.clone()
            z[:, :, k] = 0
            record(predict(z), label)
df = pd.DataFrame(rows)
df.to_csv(out / "metrics.csv", index=False)
pd.DataFrame(
    curves, columns=["sensor", "seed", "model", "epoch", "loss", "val_f1"]
).to_csv(out / "learning.csv", index=False)
np.savez_compressed(out / "predictions.npz", **preds, y=y.numpy(), subjects=ids)
print(
    df.query('subject==0 and condition=="clean"')
    .groupby(["sensor", "model"])
    .f1.agg(["mean", "std"])
)
# Exact paired sign flips over nine participants after averaging seeds.
q = (
    df.query('subject>0 and sensor=="both"')
    .groupby(["model", "condition", "subject"])
    .f1.mean()
)
signs = np.array(list(itertools.product([-1, 1], repeat=9)))
tests = []
for name in models:
    for ref, condition in [
        ("CNN", "clean"),
        (name, "noGyro"),
        (name, "noAcc"),
        (name, "n1.0"),
    ]:
        if name == ref and condition == "clean":
            continue
        delta = (q[name, "clean"] - q[ref, condition]).to_numpy() * 100
        p = (abs(signs @ delta) >= abs(delta.sum()) - 1e-10).mean()
        tests.append(
            [name, ref, condition, delta.mean(), delta.mean() / delta.std(ddof=1), p]
        )
stats = pd.DataFrame(
    tests, columns=["model", "ref", "condition", "difference_pp", "dz", "p"]
).sort_values("p")
stats["holm"] = (stats.p * np.arange(len(stats), 0, -1)).cummax().clip(upper=1)
stats.to_csv(out / "paired.csv", index=False)
print(stats.round(4))
# Benchmark one contiguous window, one CPU thread, warm cache.
times = []
with t.inference_mode():
    for name in models:
        m = Net(name, 9).eval()
        m.load_state_dict(
            t.load(f"runs/both_42_{name}.pt", weights_only=True)["weights"]
        )
        for _ in range(100):
            m(x[:1])
        for i in range(1000):
            start = time.perf_counter_ns()
            m(x[:1])
            elapsed = time.perf_counter_ns() - start
            times.append(
                [
                    name,
                    sum(p.numel() for p in m.parameters()),
                    sum(p.numel() * p.element_size() for p in m.state_dict().values()),
                    elapsed / 1e6,
                ]
            )
pd.DataFrame(times, columns=["model", "parameters", "state_bytes", "ms"]).to_csv(
    out / "latency.csv", index=False
)
print(pd.DataFrame(times).groupby(0).median())
