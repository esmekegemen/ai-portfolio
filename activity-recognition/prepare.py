from pathlib import Path
import numpy as np, urllib.request, zipfile, hashlib, io

root = Path("data")
if not root.exists():
    raw = urllib.request.urlopen(
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
    ).read()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
    )
    z = zipfile.ZipFile(
        io.BytesIO(zipfile.ZipFile(io.BytesIO(raw)).read("UCI HAR Dataset.zip"))
    )
    z.extractall(members=[n for n in z.namelist() if n.startswith("UCI HAR Dataset/")])
    Path("UCI HAR Dataset").rename(root)


def read(part):
    p = root / part
    x = np.stack(
        [
            np.loadtxt(
                p / "Inertial Signals" / f"{sensor}_{axis}_{part}.txt", dtype="f"
            )
            for sensor in ["total_acc", "body_acc", "body_gyro"]
            for axis in "xyz"
        ],
        axis=-1,
    )
    return (
        x,
        np.loadtxt(p / f"y_{part}.txt", int) - 1,
        np.loadtxt(p / f"subject_{part}.txt", int),
    )


x, y, s = read("train")
a, b, c = read("test")
assert x.shape == (7352, 128, 9) and a.shape == (2947, 128, 9)
v = np.isin(s, [5, 11, 19, 23, 30])
assert not set(s) & set(c) and len(set(s[v])) == 5
mu = x[~v].mean((0, 1), dtype=float).astype("f")
sd = x[~v].std((0, 1), dtype=float).astype("f")
np.savez("scale.npz", mean=mu, std=sd)
for name, X, Y, S in [
    ("train", x[~v], y[~v], s[~v]),
    ("val", x[v], y[v], s[v]),
    ("test", a, b, c),
]:
    print(name, np.unique(S), len(Y), np.bincount(Y))
    assert np.isfinite(X).all() and all(len(set(Y[S == i])) == 6 for i in set(S))
    np.savez(name + ".npz", x=(X - mu) / sd, y=Y, s=S)
