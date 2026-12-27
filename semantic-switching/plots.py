"""Plot archived or freshly computed final results."""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def draw(src, dest):
    dest.mkdir(exist_ok=True, parents=True)
    fn = (
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist)
        else None
    )
    if fn:
        plt.rcParams["font.family"] = "Times New Roman"
    else:
        plt.rcParams["font.family"] = "serif"
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 210,
            "axes.axisbelow": True,
        }
    )
    blue = "#235678"
    rust = "#a45330"
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7, 2.22))
    ax.set(xlim=(0, 10), ylim=(0, 4))
    ax.axis("off")

    def box(x, y, w, h, txt):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.055",
                facecolor="#eef3f5",
                edgecolor=blue,
                lw=0.9,
            )
        )
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10)

    def arrow(x, y, X, Y):
        ax.annotate(
            "",
            xy=(X, Y),
            xytext=(x, y),
            arrowprops=dict(arrowstyle="->", color=blue, lw=0.9),
        )

    box(0.13, 2.35, 2.15, 0.95, "Passages containing\nthe animal name")
    box(3, 2.35, 2.05, 0.95, "Frozen BERT\none vector per use")
    box(
        5.75,
        2.35,
        3.75,
        0.95,
        "Paired means or diagonal Gaussians\none distance per transition",
    )
    box(0.13, 0.32, 2.15, 0.95, "Animal names in\na fluency transition")
    box(3, 0.32, 2.05, 0.95, "Numberbatch\none vector per name")
    box(
        5.75,
        0.32,
        3.75,
        0.95,
        "Separate logistic fits for speakers and raters\npredicted switch probability",
    )
    arrow(2.35, 2.82, 2.94, 2.82)
    arrow(5.12, 2.82, 5.69, 2.82)
    arrow(7.62, 2.28, 7.62, 1.36)
    arrow(2.35, 0.8, 2.94, 0.8)
    arrow(5.12, 0.8, 5.69, 0.8)
    fig.tight_layout(pad=0.15)
    fig.savefig(dest / "architecture.png", bbox_inches="tight")
    plt.close(fig)
    x = pd.read_csv(src / "scores.csv").query("variant=='expanded' and stage=='held'")
    mod = ["prior", "point", "tied", "gauss", "number"]
    names = ["Prevalence", "BERT mean", "Equal variance", "BERT Gaussian", "Numberbatch"]
    fig, ax = plt.subplots(figsize=(6.5, 2.55))
    yy = np.arange(5)
    for ds, offset, marker, color, lab in [
        ("participants", -0.14, "o", blue, "Speaker"),
        ("raters", 0.14, "s", rust, "Rater majority"),
    ]:
        s = x[x.target == ds].set_index("model").loc[mod]
        ax.scatter(s.macro, yy + offset, marker=marker, c=color, label=lab, s=35)
    ax.set(yticks=yy, yticklabels=names, xlim=(0, 1), xlabel="Held-out macro-F1")
    ax.invert_yaxis()
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.53, 1.24))
    ax.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    fig.savefig(dest / "classification.png", bbox_inches="tight")
    plt.close(fig)
    j = json.loads((src / "inference.json").read_text())["expanded_raters"]
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    for i, (k, label) in enumerate(
        [
            ("disputed", "Below 80% agreement"),
            ("clear", "At least 80%"),
            ("interaction", "Difference in gains"),
        ]
    ):
        v, ci = (
            (j[k]["gain"], j[k]["ci"])
            if k != "interaction"
            else (j[k], j["interaction_ci"])
        )
        ax.errorbar(
            v * 1000,
            i,
            xerr=[[1000 * (v - ci[0])], [1000 * (ci[1] - v)]],
            fmt="o",
            color=blue if i < 2 else rust,
            capsize=3,
        )
    ax.set(
        yticks=[0, 1, 2],
        yticklabels=["Below 80% agreement", "At least 80%", "Difference in gains"],
        xlabel="Point MSE minus Gaussian MSE (thousandths)",
    )
    ax.invert_yaxis()
    ax.axvline(0, color="#686868", linewidth=1)
    ax.grid(axis="x", alpha=0.17)
    fig.tight_layout()
    fig.savefig(dest / "agreement.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]), Path(sys.argv[2]))
