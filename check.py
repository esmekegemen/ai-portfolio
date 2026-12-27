"""Validate the published summary tables without downloading data."""
import csv, statistics, math
from pathlib import Path
root = Path(__file__).resolve().parent
def read(project, file):
    with (root/project/"results"/file).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
har = "activity-recognition"
nlp = "semantic-switching"
rows = read(har,"pooled.csv")
assert len({(r["model"],r["sensor"],r["seed"],r["condition"]) for r in rows}) == len(rows) == 450
def f1(model,sensor="both",condition="clean"):
    values=[float(r["f1"]) for r in rows if (r["model"],r["sensor"],r["condition"])==(model,sensor,condition)]
    assert len(values)==5
    return statistics.mean(values)*100
assert [round(x,2) for x in (f1("CNN"),f1("ResNet"),f1("CNN","acc"),f1("CNN","both","noGyro"))]==[91.36,91.48,90.15,80.56]
tests=read(har,"paired.csv")
assert len(tests)==19 and min(float(t["holm"]) for t in tests)>.05
lat=read(har,"latency.csv")
assert len(lat)==5000 and round(statistics.median(float(r["ms"]) for r in lat if r["model"]=="CNN"),3)==.185
rows=[r for r in read(nlp,"scores.csv") if r["variant"]=="expanded" and r["stage"]=="held"]
assert len(rows)==10
for row in rows:
    n,pos,calls,tp=map(int,(row[k] for k in ("n_hard","positive","calls","tp")))
    errors=pos+calls-2*tp
    tn=n-errors-tp
    macro=tp/(2*tp+errors)+tn/(2*tn+errors)
    assert math.isclose(macro,float(row["macro"]),abs_tol=1e-9)
print("450 HAR evaluations, latency, paired tests and 10 NLP macro-F1 scores checked.")

def mrpc_rows(name):
    with (root/"distilbert-mrpc"/name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))

runs = mrpc_rows("validation.csv")
test = mrpc_rows("test.csv")
assert len(runs) == 16 and len(test) == 2
for result in test:
    scores = [float(r["accuracy_pct"]) for r in runs if r["head"] == result["head"]]
    assert max(scores) == float(result["validation_pct"])
    assert round(100 * int(result["correct"]) / int(result["total"]), 2) == float(result["accuracy_pct"])
print("MRPC validation maxima and both reported test accuracies checked.")

import ast, json
with (root/"tokenizer-fairness"/"metrics.csv").open() as file:
    stats = list(csv.DictReader(file))
assert len(stats)==6
assert round(float(stats[-1]["tr_tokens"])/float(stats[0]["tr_tokens"]),2)==2.42
for notebook in root.glob("*/*.ipynb"):
    for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"]=="code":
            assert not cell["outputs"]
            ast.parse("".join(cell["source"]))
for path in root.glob("neural-networks/*.py"):
    ast.parse(path.read_text(encoding="utf-8"))
print("Tokenizer summary, notebook syntax and neural network scripts checked.")
