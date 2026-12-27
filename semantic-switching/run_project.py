"""Entry point. Run without arguments for a no-download summary."""

import argparse
import csv
import os
import sys
import subprocess
from pathlib import Path

base = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument(
    "mode", choices=["summary", "replay", "full", "figures"], nargs="?", default="summary"
)
p.add_argument("--work", type=Path, default=base / "work")
a = p.parse_args()
r = base / "results"
w = a.work.resolve()
env = dict(
    os.environ,
    FLUENCY_WORK=str(w),
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    PYTHONUTF8="1",
)


def run(*cmd):
    subprocess.run([sys.executable, *map(str, cmd)], cwd=base, env=env, check=True)


if a.mode == "full":
    w.mkdir(exist_ok=True, parents=True)
    for script in ("get_inputs.py", "prepare.py", "number.py"):
        run(script)
    for variant in ("early", "a", "b"):
        run("embed.py", variant)
    run("final_analysis.py")
    run("increment.py")
    r = w / "results"
if a.mode == "replay":
    r = w / "results"
    run("replay.py")
if a.mode in ("figures", "full"):
    run("plots.py", r, r / "figures")
with (r / "scores.csv").open(encoding="utf-8") as f:
    print("Expanded context sample, held-out predictions:")
    for row in csv.DictReader(f):
        if row["stage"] == "held" and row["variant"] == "expanded":
            print(row["target"], row["model"], "macro-F1", round(float(row["macro"]), 4))
