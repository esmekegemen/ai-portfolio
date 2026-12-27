import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

p = Path("results")
data = pd.read_csv(p / "metrics.csv")
models = ["CNN", "ResNet", "BiLSTM", "Hybrid", "Transformer"]
pal = ["#185488", "#d26830", "#007d70", "#97539e", "#374151"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#aabacc",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.labelcolor": "black",
    }
)


def save(name):
    plt.tight_layout()
    plt.savefig(p / (name + ".png"), dpi=210, bbox_inches="tight")
    plt.close()


d = data.query('subject==0 and sensor=="both"')
clean = d.query('condition=="clean"')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
for a, col in zip(
    ax,
    [
        ["accuracy", "precision", "recall", "f1"],
        ["clean", "n0.1", "n0.25", "n0.5", "n1.0"],
    ],
):
    for j, (m, c) in enumerate(zip(models, pal)):
        q = d[d.model == m]
        if len(col) == 4:
            y = clean[clean.model == m][col] * 100
            a.errorbar(
                np.arange(4) + (j - 2) * 0.13,
                y.mean(),
                yerr=y.std(),
                fmt="o",
                color=c,
                capsize=2,
                label=m,
            )
            a.set_xticks(range(4), ["Accuracy", "Precision", "Recall", "F1"])
        else:
            y = q.groupby("condition").f1.mean()[col] * 100
            a.plot([0, 0.1, 0.25, 0.5, 1], y, "o-", color=c, label=m, ms=4)
            a.set_xlabel("Added noise SD (training SD units)")
    a.grid(axis="y", alpha=0.2)
ax[0].set_ylabel("Test score (%)")
ax[1].set_ylabel("Test macro F1 (%)")
ax[1].legend(fontsize=8, ncol=2, frameon=False)
save("performance")


def heat(ax, z, xs, ys, fmt=".1f", lim=100):
    ax.imshow(z, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("light",["white","#98bcd4"]), vmin=0, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(xs)), xs)
    ax.set_yticks(range(len(ys)), ys)
    for (i, j), v in np.ndenumerate(z):
        ax.text(
            j,
            i,
            format(v, fmt),
            ha="center",
            va="center",
            color="black",
            fontsize=8,
        )
    for s in ax.spines.values():
        s.set_visible(False)


z = np.load(p / "predictions.npz")
fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
labels = ["Walk", "Up", "Down", "Sit", "Stand", "Lie"]
cms = []
for a, m in zip(axes.flat, models):
    cm = sum(
        np.bincount(z["y"] * 6 + z[f"both_{s}_{m}_clean"], minlength=36).reshape(6, 6)
        for s in [42, 123, 2026, 7, 99]
    )
    cms.append(cm)
    heat(a, 100 * cm / cm.sum(1, keepdims=True), labels, labels)
    a.set_title(m)
axes.flat[-1].axis("off")
np.save(p / "confusion.npy", cms)
save("confusion")
fig, a = plt.subplots(figsize=(10, 2.65))
w = d.groupby(["model", "condition"]).f1.mean().unstack().loc[models] * 100
heat(
    a,
    w.clean.to_numpy()[:, None] - w[[f"ch{i}" for i in range(9)]].values,
    [t + k for t in ["Total ", "Body ", "Gyro "] for k in "xyz"],
    models,
    lim=25,
)
save("mask")
fig, a = plt.subplots(1, 2, figsize=(10, 3.4))
l = pd.read_csv(p / "learning.csv").query('sensor=="both"')
for m, c in zip(models, pal):
    h = l[l.model == m].groupby("epoch").mean(numeric_only=True)
    a[0].plot(h.index, h.loss, color=c, label=m)
    a[1].plot(h.index, 100 * h.val_f1, color=c)
for ax in a:
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.2)
a[0].legend(frameon=False, fontsize=8)
a[0].set_ylabel("Training cross-entropy")
a[1].set_ylabel("Validation macro F1 (%)")
save("learning")
fig, a = plt.subplots(figsize=(9, 3))
h = (
    data.query('subject>0 and sensor=="both" and condition=="clean"')
    .groupby(["model", "subject"])
    .f1.mean()
    .unstack()
    .loc[models]
)
heat(a, h.values * 100, h.columns, models)
save("subjects")
