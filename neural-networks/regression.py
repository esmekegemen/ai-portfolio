import csv
import os
from pathlib import Path
import re
import time
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "assignment2_results"
OUT.mkdir(exist_ok=True)
# Optional quick check: ASSIGNMENT_SMOKE=1 python EEE443_Assignment2.py
SMOKE = os.environ.get("ASSIGNMENT_SMOKE") == "1"
MAX_EPOCHS = 2 if SMOKE else 1000
TARGET_EAVE = 1.0e-4
LR_DECAY_PERIOD = 50
LR_DECAY_FACTOR = 0.9
SEED = 443

def average_error(pred, actual):
  """Mean squared error (MSE), as in the course slide 8."""
  return float(np.mean((pred - actual) ** 2))

def root_mean_squared_error(pred, actual):
  return float(np.sqrt(np.mean((pred - actual) ** 2)))

class ScratchMLP:
  """Fully connected perceptron; explicit -1 threshold inputs at each layer."""

  def __init__(self, widths, hidden_activation, rng):
    assert hidden_activation in ("tanh", "sigmoid")
    self.hidden_activation = hidden_activation
    self.weights = []
    for ins, outs in zip(widths[:-1], widths[1:]):
       # Xavier-style initialization, with an additional row for the -1 bias.
       limit = np.sqrt(6.0 / (ins + outs))
       W = rng.uniform(-limit, limit, size=(ins + 1, outs))
       self.weights.append(W)

  @staticmethod
  def augment(a):
    """Append the assignment's constant -1 threshold input."""
    return np.concatenate((a, -np.ones((len(a), 1))), axis=1)

  def activation(self, x):
    if self.hidden_activation == "tanh":
       return np.tanh(x)
    # Avoid overflow in exp for large inputs.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

  def activation_derivative(self, a):
    # Both derivatives can be evaluated using activated outputs.
    if self.hidden_activation == "tanh":
       return 1.0 - a**2
    return a * (1.0 - a)
  def forward(self, X, keep_cache=False):
    a=X
    cache = [a]
    for layer, W in enumerate(self.weights):
       z = self.augment(a) @ W
       a = z if layer == len(self.weights) - 1 else self.activation(z)
       cache.append(a)
    return (a, cache) if keep_cache else a

  def train_minibatch(self, X, y, learning_rate):
    """One vectorized backward pass and one SGD/mini-batch update."""
    prediction, acts = self.forward(X, keep_cache=True)
    # d[(1/m) sum(yhat-y)^2]/dyhat = 2*(yhat-y)/m.
    delta = 2.0 * (prediction - y) / len(X)
    gradients = [None] * len(self.weights)
    for l in range(len(self.weights) - 1, -1, -1):
       # Gradient of the weight matrix including its -1 bias row.
       gradients[l] = self.augment(acts[l]).T @ delta
       if l > 0:
          # Drop the bias row before propagating to the preceding layer.
          delta = (delta @ self.weights[l][:-1, :].T) * self.activation_derivative(acts[l])
    for l in range(len(self.weights)):
       self.weights[l] -= learning_rate * gradients[l]

  def copy_weights(self):
    return [w.copy() for w in self.weights]

  def load_weights(self, copies):
    self.weights = [w.copy() for w in copies]

def train_network(Xtr, ytr, Xte, yte, widths, activation, lr, seed, batch_size):
  """Train until goal or epoch cap; restore lowest-training-error weights."""
  rng = np.random.default_rng(seed)
  net = ScratchMLP(widths, activation, rng)
  best_train = np.inf
  best_epoch = 0
  best_weights = net.copy_weights()
  train_curve = []
  reached = False
  eta = float(lr)
  started = time.perf_counter()

  for epoch in range(1, MAX_EPOCHS + 1):
    # Randomly shuffle training cases every epoch; test cases are untouched.
    indices = rng.permutation(len(Xtr))
    for start in range(0, len(indices), batch_size):
       batch = indices[start:start + batch_size]
       net.train_minibatch(Xtr[batch], ytr[batch], eta)

    err = average_error(net.forward(Xtr), ytr)
    if not np.isfinite(err):
       # Protect the complete program from numeric overflow and divergence.
       print(f" Non-finite error at epoch {epoch}; reverting to best weights.")
       break
    train_curve.append(err)
    if err < best_train:
       best_train = err
       best_epoch = epoch
       best_weights = net.copy_weights()
    if err <= TARGET_EAVE:
       reached = True
       break
    # Both requested starting learning rates are used; optional scheduled decay.
    if epoch % LR_DECAY_PERIOD == 0:
       eta *= LR_DECAY_FACTOR

  elapsed = time.perf_counter() - started
  executed_epochs = len(train_curve)
  net.load_weights(best_weights)
  train_prediction = net.forward(Xtr)
  test_prediction = net.forward(Xte)
  return {
      "net": net,
      "train_predictions": train_prediction,
      "test_predictions": test_prediction,
      "train_error": average_error(train_prediction, ytr),
      "test_error": average_error(test_prediction, yte),
      "epochs_run": executed_epochs,
      "best_epoch": best_epoch,
      "target_reached": reached,
      "final_lr": eta,
      "curve": train_curve,
      "elapsed_seconds": elapsed,
  }

def save_rows(filename, header, rows):
  with (OUT / filename).open("w", newline="", encoding="utf-8") as f:
     writer = csv.writer(f)
     writer.writerow(header)
     writer.writerows(rows)

def save_learning_plot(experiments, filename, title):
  plt.figure(figsize=(9, 5.2))
  for entry in experiments:
     r = entry["run"]
     plt.plot(range(1, len(r["curve"]) + 1), r["curve"],
           linewidth=1.2, label=entry["label"])
  plt.axhline(TARGET_EAVE, color="gray", linestyle="--", lw=1, label="target 1e-4")
  plt.yscale("log")
  plt.xlabel("Epoch")
  plt.ylabel("Training $E_{ave}$ (MSE)")
  plt.title(title)
  plt.grid(alpha=0.25)
  plt.legend(fontsize=8, ncol=2)
  plt.tight_layout()
  plt.savefig(OUT / filename, dpi=170)
  plt.close()

def run_part1():
  print("\n=== PART 1: 2D GABOR FUNCTION APPROXIMATION ===", flush=True)
  axis = np.linspace(-0.5, 0.5, 40)
  x1, x2 = np.meshgrid(axis, axis)
  X = np.column_stack((x1.ravel(), x2.ravel()))
  y = ((2.0 / np.pi) * np.exp(-2.0 * np.sum(X**2, axis=1))
     * np.cos(2.0 * np.pi * np.sum(X, axis=1))).reshape(-1, 1)
  assert X.shape == (1600, 2)

  rng = np.random.default_rng(SEED)
  perm = rng.permutation(1600)
  train_ids, test_ids = perm[:1280], perm[1280:]
  Xtr, ytr = X[train_ids], y[train_ids]
  Xte, yte = X[test_ids], y[test_ids]
  print(f"Grid: {len(X)}, train: {len(Xtr)}, test: {len(Xte)}", flush=True)

  metrics, curves, experiments = [], [], []
  best = None
  for n in (10, 20, 30):
    for lr in (0.1, 0.3):
       label = f"hidden={n}, eta={lr}"
       run = train_network(Xtr, ytr, Xte, yte,
                    widths=[2, n, 1], activation="tanh", lr=lr,
                    seed=10000 + 13 * n + int(lr * 100), batch_size=64)
       record = [n, lr, run["epochs_run"], run["best_epoch"],
              run["target_reached"], run["train_error"],
              run["test_error"], run["elapsed_seconds"]]
       metrics.append(record)
       experiments.append({"label": label, "run": run})
       curves.extend((n, lr, epoch, err) for epoch, err in enumerate(run["curve"], 1))
       print(f"{label}: epochs={run['epochs_run']}, best epoch={run['best_epoch']}, "
           f"train E={run['train_error']:.8g}, test E={run['test_error']:.8g}, "
           f"converged={run['target_reached']}", flush=True)
       if best is None or run["test_error"] < best["run"]["test_error"]:
          best = {"label": label, "run": run}
  save_rows("part1_metrics.csv", ["hidden_neurons", "initial_learning_rate",
       "epochs_executed", "best_epoch", "target_reached", "train_Eave",
       "test_Eave", "elapsed_seconds"], metrics)
  save_rows("part1_epoch_errors.csv", ["hidden_neurons", "initial_learning_rate",
       "epoch", "train_Eave"], curves)
  save_learning_plot(experiments, "part1_learning_curves.png", "Part 1: Backpropagation learning curves")

  z_pred = best["run"]["net"].forward(X).reshape(40, 40)
  z_true = y.reshape(40, 40)
  fig = plt.figure(figsize=(12, 5))
  ax1 = fig.add_subplot(121, projection="3d")
  ax2 = fig.add_subplot(122, projection="3d")
  ax1.plot_surface(x1, x2, z_true, cmap="viridis", linewidth=0)
  ax2.plot_surface(x1, x2, z_pred, cmap="viridis", linewidth=0)
  ax1.set_title("True Gabor function")
  ax2.set_title("Best-test-error NN approximation\n" + best["label"])
  for ax in (ax1, ax2):
     ax.set_xlabel("x1")
     ax.set_ylabel("x2")
     ax.set_zlabel("h(x1, x2)")
     ax.set_zlim(-0.7, 0.7)
  fig.tight_layout()
  fig.savefig(OUT / "part1_gabor_surfaces.png", dpi=170)
  plt.close(fig)
  save_rows("part1_best_surface.csv", ["x1", "x2", "true_h", "predicted_h"],
         zip(X[:, 0], X[:, 1], y.ravel(), z_pred.ravel()))
  return experiments

def read_first_sheet_from_xlsx(path):
  """Read five columns from XLSX with the Python standard library.

  XLSX is a ZIP of XML documents. No spreadsheet/ML package is needed.
  This avoids importing a neural-network toolbox or Excel ML pipeline.
  """
  ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
  with ZipFile(path) as z:
     shared = []
     if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for node in root.findall(f"{ns}si"):
           shared.append("".join(t.text or "" for t in node.iter(f"{ns}t")))
     sheet_xml = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
     rows = []
     for row in sheet_xml.iter(f"{ns}row"):
        values = [None] * 5
        for cell in row.findall(f"{ns}c"):
           ref = cell.get("r", "")
           match = re.match(r"([A-Z]+)", ref)
           if not match:
              continue
           col_letters = match.group(1)
           col_idx = 0
           for letter in col_letters:
              col_idx = col_idx * 26 + ord(letter) - ord("A") + 1
           col_idx -= 1
           if col_idx >= 5:
              continue
           value_node = cell.find(f"{ns}v")
           if value_node is None:
              continue
           raw = value_node.text
           if cell.get("t") == "s":
              values[col_idx] = shared[int(raw)]
           else:
              values[col_idx] = float(raw)
        if all(value is not None for value in values):
           rows.append(values)
  if not rows:
     raise ValueError("The XLSX first sheet was empty or unreadable")
  header = [str(c).strip().upper() for c in rows[0]]
  if sorted(header) != sorted(["AT", "V", "AP", "RH", "PE"]):
     raise ValueError(f"Unexpected XLSX headers: {header}")
  numeric = np.asarray(rows[1:], dtype=float)
  X = numeric[:, [header.index(c) for c in ["AT", "V", "AP", "RH"]]]
  y = numeric[:, [header.index("PE")]]
  return X, y

def run_part2():
  print("\n=== PART 2: COMBINED CYCLE POWER PLANT ===", flush=True)
  candidate_paths = [ROOT / "Folds5x2_pp.xlsx", Path.cwd() / "Folds5x2_pp.xlsx"]
  path = next((p for p in candidate_paths if p.is_file()), None)
  if path is None:
     print("IMPORTANT: Folds5x2_pp.xlsx not found beside this script. "
        "Upload the XLSX file to Colab and rerun. Part 2 has NOT been computed.")
     return []
  X, y = read_first_sheet_from_xlsx(path)
  assert X.shape == (9568, 4) and y.shape == (9568, 1), (X.shape, y.shape)
  rng = np.random.default_rng(SEED + 1)
  perm = rng.permutation(len(X))
  n_train = int(len(X) * 0.8)
  train_ids, test_ids = perm[:n_train], perm[n_train:]
  Xtr0, Xte0 = X[train_ids], X[test_ids]
  ytr0, yte0 = y[train_ids], y[test_ids]

  # Prevent data leakage: means/stds are calculated using training cases only.
  xm = Xtr0.mean(axis=0, keepdims=True)
  xs = Xtr0.std(axis=0, keepdims=True)
  ym = ytr0.mean(axis=0, keepdims=True)
  ys = ytr0.std(axis=0, keepdims=True)
  Xtr, Xte = (Xtr0 - xm) / xs, (Xte0 - xm) / xs
  ytr, yte = (ytr0 - ym) / ys, (yte0 - ym) / ys
  print(f"Samples: {len(X)}, train={len(Xtr)}, test={len(Xte)}. "
      "Train-only z-score normalization applied to inputs and PE.", flush=True)
  save_rows("part2_training_scaling.csv", ["feature", "train_mean", "train_standard_deviation"],
        [["AT", xm[0, 0], xs[0, 0]], ["V", xm[0, 1], xs[0, 1]],
         ["AP", xm[0, 2], xs[0, 2]], ["RH", xm[0, 3], xs[0, 3]],
         ["PE", ym[0, 0], ys[0, 0]]])

  metrics, curves, experiments = [], [], []
  best = None
  for n1, n2 in ((10, 5), (15, 10)):
    for lr in (0.1, 0.3):
       label = f"hidden={n1}-{n2}, eta={lr}"
       run = train_network(Xtr, ytr, Xte, yte,
                    widths=[4, n1, n2, 1], activation="sigmoid", lr=lr,
                    seed=20000 + 17 * n1 + 19 * n2 + int(lr * 100),
                    batch_size=128)
       pred_tr_orig = run["train_predictions"] * ys + ym
       pred_te_orig = run["test_predictions"] * ys + ym
       train_rmse = root_mean_squared_error(pred_tr_orig, ytr0)
       test_rmse = root_mean_squared_error(pred_te_orig, yte0)
       record = [n1, n2, lr, run["epochs_run"], run["best_epoch"],
              run["target_reached"], run["train_error"], run["test_error"],
              train_rmse, test_rmse, run["elapsed_seconds"]]
       metrics.append(record)
       experiments.append({"label": label, "run": run})
       curves.extend((n1, n2, lr, epoch, err)
                for epoch, err in enumerate(run["curve"], 1))
       print(f"{label}: epochs={run['epochs_run']}, best epoch={run['best_epoch']}, "
           f"train scaled E={run['train_error']:.7g}, "
           f"test scaled E={run['test_error']:.7g}, "
           f"test RMSE={test_rmse:.3f} MW, "
           f"converged={run['target_reached']}", flush=True)
       if best is None or run["test_error"] < best["run"]["test_error"]:
          best = {"label": label, "run": run}

  save_rows("part2_metrics.csv", ["hidden1", "hidden2", "initial_learning_rate",
       "epochs_executed", "best_epoch", "target_reached", "train_scaled_Eave_MSE",
       "test_scaled_Eave_MSE", "train_RMSE_MW", "test_RMSE_MW", "elapsed_seconds"], metrics)
  save_rows("part2_epoch_errors.csv", ["hidden1", "hidden2", "initial_learning_rate",
       "epoch", "train_scaled_Eave"], curves)
  save_learning_plot(experiments, "part2_learning_curves.png", "Part 2: Backpropagation learning curves (scaled PE)")

  yp = (best["run"]["test_predictions"] * ys + ym).ravel()
  yt = yte0.ravel()
  plt.figure(figsize=(6.4, 6))
  plt.scatter(yt, yp, alpha=0.32, s=8)
  bounds = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
  plt.plot(bounds, bounds, "k--", linewidth=1, label="Perfect prediction")
  plt.xlabel("Actual PE (MW)")
  plt.ylabel("Predicted PE (MW)")
  plt.title("Part 2: Test predictions, " + best["label"])
  plt.legend()
  plt.grid(alpha=0.25)
  plt.tight_layout()
  plt.savefig(OUT / "part2_actual_vs_predicted.png", dpi=170)
  plt.close()
  save_rows("part2_best_test_predictions.csv", ["actual_PE_MW", "predicted_PE_MW", "residual_MW"],
         zip(yt, yp, yp - yt))
  return experiments

def zip_results():
  archive = ROOT / "assignment2_results.zip"
  with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
     for file in sorted(OUT.iterdir()):
       if file.is_file():
          z.write(file, arcname=file.name)
  print(f"\nAll result CSVs and plots saved to: {OUT}")
  print(f"Download ZIP: {archive}")

def main():
  print("EEE 443/543 Assignment 2 -- from-scratch backpropagation (NumPy only)", flush=True)
  print("Mode:", "FAST TEST" if SMOKE else "FULL 1000-EPOCH CAP", flush=True)
  started = time.perf_counter()
  run_part1()
  run_part2()
  zip_results()
  print(f"Total elapsed: {time.perf_counter() - started:.1f} sec", flush=True)

if __name__ == "__main__":
   main()
