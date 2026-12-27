"""
EEE 443/543 - Assignment 4 : Fashion-MNIST classification with a 784-500-250-10 MLP
  hidden 1: ReLU, hidden 2: logistic sigmoid, output: softmax, loss: categorical cross entropy.
No neural-network library is used. NumPy does the matrix algebra and Numba only compiles
our own plain Python loops (needed because online learning = 50,000 updates per epoch).
Weight layout: W1[i, j] connects input i to hidden neuron j (same idea for W2, W3), so
a layer output is v = x @ W + b, where b is the threshold (bias) vector.
"""
import os
# One BLAS thread: must be set before NumPy is imported. Gives stable CPU-time figures.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import gzip
import time
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
# ----------------------------------------------------------------------------- settings
DATA_DIR = "fashion_data"          # put the four idx(.gz) files here (else downloaded)
OUT_DIR = "results"
ETAS = (0.01, 0.05)                # learning coefficients (item 6)
ALPHAS = (0.0, 0.9)                # momentum constants (item 6)
BATCH_SIZES = (20, 200)            # item 10
MAX_EPOCHS = 50                    # upper bound (item 8)
PATIENCE = 6                       # early stopping: epochs without validation improvement
MIN_DELTA = 1e-4                   # smallest change that counts as an improvement
SEED = 443
N_IN, N_H1, N_H2, N_OUT = 784, 500, 250, 10
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
# ----------------------------------------------------------------------------- data
def load_idx(name):
    """Read one IDX file (gzipped or not), downloading it if it is not present."""
    for path in (os.path.join(DATA_DIR, name), os.path.join(DATA_DIR, name + ".gz")):
        if os.path.exists(path):
            break
    else:
        os.makedirs(DATA_DIR, exist_ok=True)
        url = ("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
               "master/data/fashion/" + name + ".gz")
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]                                        # last byte of the magic number
    shape = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(shape)
def load_data():
    """Flatten, scale to [0, 1], and split the 60,000 patterns into 50,000 + 10,000."""
    def images(name):
        return (load_idx(name).reshape(-1, N_IN) / 255.0).astype(np.float32)
    X = images("train-images-idx3-ubyte")
    y = load_idx("train-labels-idx1-ubyte").astype(np.int64)
    Xte = images("t10k-images-idx3-ubyte")
    yte = load_idx("t10k-labels-idx1-ubyte").astype(np.int64)
    perm = np.random.default_rng(SEED).permutation(len(X))   # random validation set
    val, tr = perm[:10000], perm[10000:]
    return X[tr], y[tr], X[val], y[val], Xte, yte
def init_params(seed):
    """Zero-mean Gaussian weights with small standard deviation, zero thresholds.
    std = sqrt(2/fan_in) for ReLU and sqrt(2/(fan_in+fan_out)) otherwise (all <= 0.1)."""
    rng = np.random.default_rng(seed)
    def gauss(n, m, std):
        return (rng.standard_normal((n, m)) * std).astype(np.float32)
    W1 = gauss(N_IN, N_H1, np.sqrt(2.0 / N_IN))
    W2 = gauss(N_H1, N_H2, np.sqrt(2.0 / (N_H1 + N_H2)))
    W3 = gauss(N_H2, N_OUT, np.sqrt(2.0 / (N_H2 + N_OUT)))
    return [W1, W2, W3] + [np.zeros(n, np.float32) for n in (N_H1, N_H2, N_OUT)]
# ----------------------------------------------------------------------------- online BP
# Speed ideas (the mathematics is exactly standard back-propagation):
#  * every loop runs over contiguous float32 memory, so it is vectorised (SIMD);
#  * a zero input (about half of the pixels, and every inactive ReLU) contributes nothing
#    to the next layer, and without momentum its weights do not change -> skipped;
#  * with momentum, velocities that decay towards zero would become "denormal" floats,
#    which the CPU handles extremely slowly -> they are flushed to exactly 0.
TINY = np.float32(1e-20)
@njit(fastmath=True)
def add_scaled(out, a, row):
    """out += a * row"""
    for j in range(out.shape[0]):
        out[j] += a * row[j]
@njit(fastmath=True)
def dot(a, b):
    s = np.float32(0.0)
    for j in range(a.shape[0]):
        s += a[j] * b[j]
    return s
@njit(fastmath=True)
def momentum_step(w, v, alpha, a, d):
    """v = alpha*v - a*d ;  w += v   (a = eta * input, d = local gradient vector)"""
    for j in range(w.shape[0]):
        t = alpha * v[j] - a * d[j]
        t = t if abs(t) > TINY else np.float32(0.0)
        v[j] = t
        w[j] += t
@njit(fastmath=True)
def catch_up(w, v, alpha, k):
    """Apply k momentum steps that had zero gradient, all at once (closed form):
    w += v*(alpha + ... + alpha^k) ;  v *= alpha^k"""
    ak = alpha ** k
    if ak < np.float32(1e-16):
        ak = np.float32(0.0)
    s = alpha * (np.float32(1.0) - ak) / (np.float32(1.0) - alpha)
    for j in range(w.shape[0]):
        t = v[j]
        w[j] += s * t
        t *= ak
        v[j] = t if abs(t) > TINY else np.float32(0.0)
@njit
def first_layer(x, W1, b1, h1):
    """h1 = ReLU(x @ W1 + b1)"""
    h1[:] = b1
    for i in range(x.shape[0]):
        if x[i] != 0:
            add_scaled(h1, x[i], W1[i])
    for j in range(h1.shape[0]):
        h1[j] = max(h1[j], np.float32(0.0))
@njit
def upper_layers(W2, W3, b2, b3, h1, h2, p):
    """Sigmoid hidden layer and softmax output, computed from h1."""
    h2[:] = b2
    for j in range(h1.shape[0]):
        if h1[j] != 0:
            add_scaled(h2, h1[j], W2[j])
    for k in range(h2.shape[0]):
        h2[k] = 1.0 / (1.0 + np.exp(-h2[k]))                 # logistic sigmoid
    p[:] = b3
    for k in range(h2.shape[0]):
        add_scaled(p, h2[k], W3[k])
    p -= p.max()                                             # numerically safe softmax
    p[:] = np.exp(p)
    p /= p.sum()
@njit
def forward(x, W1, W2, W3, b1, b2, b3, h1, h2, p):
    """Forward pass of one pattern; results are written into h1, h2, p."""
    first_layer(x, W1, b1, h1)
    upper_layers(W2, W3, b2, b3, h1, h2, p)
@njit
def online_epoch(X, y, order, W1, W2, W3, b1, b2, b3,
                 V1, V2, V3, c1, c2, c3, eta, alpha):
    """One epoch of pattern-by-pattern back-propagation (weights updated in place)."""
    h1 = np.zeros(b1.shape[0], np.float32)
    h2 = np.zeros(b2.shape[0], np.float32)
    p = np.zeros(b3.shape[0], np.float32)
    d1 = np.zeros_like(h1)
    d2 = np.zeros_like(h2)
    # lazy momentum: last1[i] = number of patterns already applied to row i of W1
    last1 = np.zeros(W1.shape[0], np.int64)
    last2 = np.zeros(W2.shape[0], np.int64)
    for t in range(order.shape[0]):
        n = order[t]
        x = X[n]
        if alpha != 0:
            # rows that are about to be read must be up to date
            for i in range(x.shape[0]):
                if x[i] != 0 and t > last1[i]:
                    catch_up(W1[i], V1[i], alpha, t - last1[i])
                    last1[i] = t
        first_layer(x, W1, b1, h1)
        if alpha != 0:
            for j in range(h1.shape[0]):
                if h1[j] != 0 and t > last2[j]:
                    catch_up(W2[j], V2[j], alpha, t - last2[j])
                    last2[j] = t
        upper_layers(W2, W3, b2, b3, h1, h2, p)
        # backward pass: all deltas are computed with the OLD weights
        p[y[n]] -= 1.0                                       # dE/dv3 = p - target
        for k in range(h2.shape[0]):
            d2[k] = dot(W3[k], p) * h2[k] * (1.0 - h2[k])
        for j in range(h1.shape[0]):
            d1[j] = dot(W2[j], d2) if h1[j] > 0 else 0.0
        if alpha == 0:                                       # plain gradient descent
            for k in range(h2.shape[0]):
                add_scaled(W3[k], -eta * h2[k], p)
            for j in range(h1.shape[0]):
                if h1[j] != 0:
                    add_scaled(W2[j], -eta * h1[j], d2)
            for i in range(x.shape[0]):
                if x[i] != 0:
                    add_scaled(W1[i], -eta * x[i], d1)
            add_scaled(b3, -eta, p)
            add_scaled(b2, -eta, d2)
            add_scaled(b1, -eta, d1)
        else:                                                # generalised delta rule
            for k in range(h2.shape[0]):
                momentum_step(W3[k], V3[k], alpha, eta * h2[k], p)
            # rows with zero input are not touched now; catch_up() handles them later
            for j in range(h1.shape[0]):
                if h1[j] != 0:
                    momentum_step(W2[j], V2[j], alpha, eta * h1[j], d2)
                    last2[j] = t + 1
            for i in range(x.shape[0]):
                if x[i] != 0:
                    momentum_step(W1[i], V1[i], alpha, eta * x[i], d1)
                    last1[i] = t + 1
            momentum_step(b3, c3, alpha, eta, p)
            momentum_step(b2, c2, alpha, eta, d2)
            momentum_step(b1, c1, alpha, eta, d1)
    if alpha != 0:                                           # bring every row up to date
        for i in range(W1.shape[0]):
            catch_up(W1[i], V1[i], alpha, order.shape[0] - last1[i])
        for j in range(W2.shape[0]):
            catch_up(W2[j], V2[j], alpha, order.shape[0] - last2[j])
# ----------------------------------------------------------------------------- mini-batch BP
def forward_batch(X, P):
    W1, W2, W3, b1, b2, b3 = P
    h1 = np.maximum(X @ W1 + b1, 0)
    h2 = 1 / (1 + np.exp(np.minimum(-(h1 @ W2 + b2), 50)))
    z = h2 @ W3 + b3
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return h1, h2, p
def batch_epoch(X, y, order, P, V, eta, alpha, B):
    """One epoch of mini-batch learning with the gradient AVERAGED over the batch."""
    W1, W2, W3 = P[:3]
    for s in range(0, len(order), B):
        idx = order[s:s + B]
        x = X[idx]
        h1, h2, d3 = forward_batch(x, P)
        d3[np.arange(len(idx)), y[idx]] -= 1
        d3 /= len(idx)
        d2 = (d3 @ W3.T) * h2 * (1 - h2)
        d1 = (d2 @ W2.T) * (h1 > 0)
        grads = (x.T @ d1, h1.T @ d2, h2.T @ d3, d1.sum(0), d2.sum(0), d3.sum(0))
        for w, v, g in zip(P, V, grads):
            v *= alpha
            g *= eta
            v -= g
            if alpha:
                v[np.abs(v) < TINY] = 0                      # avoid denormals
            w += v
# ----------------------------------------------------------------------------- evaluation
def evaluate(X, y, P, chunk=2000):
    """Average cross entropy, success rate and misclassified count per true class."""
    loss, pred = 0.0, np.empty(len(y), np.int64)
    for s in range(0, len(y), chunk):
        p = forward_batch(X[s:s + chunk], P)[2]
        t = y[s:s + chunk]
        loss -= np.log(np.maximum(p[np.arange(len(t)), t], 1e-12)).sum()
        pred[s:s + chunk] = p.argmax(1)
    wrong = np.bincount(y[pred != y], minlength=N_OUT)
    return loss / len(y), float((pred == y).mean()), wrong
def inference_time(X, P, n=1000):
    """Average time to classify ONE pattern (forward pass + arg max)."""
    h1, h2, p = (np.zeros(m, np.float32) for m in (N_H1, N_H2, N_OUT))
    forward(X[0], *P, h1, h2, p)                             # make sure it is compiled
    t0 = time.perf_counter()
    for i in range(n):
        forward(X[i], *P, h1, h2, p)
        p.argmax()
    return (time.perf_counter() - t0) / n
# ----------------------------------------------------------------------------- training
def train(data, eta, alpha, B=1, seed=SEED, normalized=False):
    """Train one configuration with early stopping; B = 1 means online learning.
    normalized=True uses step eta*(1-alpha), i.e. dw = alpha*dw - (1-alpha)*eta*grad,
    so that the accumulated (effective) step is eta instead of eta/(1-alpha)."""
    Xtr, ytr, Xva, yva, Xte, yte = data
    P = init_params(seed)
    V = [np.zeros_like(w) for w in P]                        # momentum (velocity) terms
    rng = np.random.default_rng(seed + 1)
    hist = {"train": [], "val": [], "val_acc": [], "cpu": []}
    best, best_P, best_epoch, wait = np.inf, None, 0, 0
    name = f"eta={eta} alpha={alpha} B={B}" + (" norm" if normalized else "")
    print(f"\n=== {name} ===")
    t_start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        lr = eta * (1 - alpha if normalized else 1)
        order = rng.permutation(len(ytr))                    # reshuffle every epoch
        c0 = time.process_time()
        if B == 1:
            online_epoch(Xtr, ytr, order, *P, *V, np.float32(lr), np.float32(alpha))
        else:
            batch_epoch(Xtr, ytr, order, P, V, np.float32(lr), np.float32(alpha), B)
        cpu = time.process_time() - c0                       # training CPU time only
        tr_loss, tr_acc, _ = evaluate(Xtr, ytr, P)
        va_loss, va_acc, _ = evaluate(Xva, yva, P)
        for key, val in zip(hist, (tr_loss, va_loss, va_acc, cpu)):
            hist[key].append(val)
        print(f"epoch {epoch:3d} | train E {tr_loss:.4f} acc {100*tr_acc:.2f}% | "
              f"val E {va_loss:.4f} acc {100*va_acc:.2f}% | CPU {cpu:.1f}s", flush=True)
        if not np.isfinite(va_loss):
            print("diverged -> stop")
            break
        if va_loss < best - MIN_DELTA:
            best, best_epoch, wait = va_loss, epoch, 0
            best_P = [w.copy() for w in P]
        else:
            wait += 1
            if wait >= PATIENCE:
                print("early stopping")
                break
    total = time.perf_counter() - t_start
    P = best_P                                               # restore best weights
    tr_loss, tr_acc, tr_wrong = evaluate(Xtr, ytr, P)
    te_loss, te_acc, te_wrong = evaluate(Xte, yte, P)
    res = dict(name=name, normalized=normalized, eta=eta, alpha=alpha, B=B, hist=hist, best_epoch=best_epoch,
               epochs=len(hist["val"]), cpu_epoch=float(np.mean(hist["cpu"])), total=total,
               tr_loss=tr_loss, tr_acc=tr_acc, tr_wrong=tr_wrong,
               te_loss=te_loss, te_acc=te_acc, te_wrong=te_wrong,
               infer=inference_time(Xte, P))
    print(f"--> best epoch {best_epoch}, TEST acc {100*te_acc:.2f}%")
    return res
# ----------------------------------------------------------------------------- reporting
def report(results):
    """Print the tables asked in item 9, save them and plot the error curves."""
    lines = [f"{'configuration':28s} {'ep(best/run)':>12s} {'E_train':>8s} {'train%':>7s} "
             f"{'E_test':>8s} {'test%':>7s} {'CPU/ep[s]':>9s} {'total[s]':>9s} {'infer[ms]':>9s}"]
    for r in results:
        ep = f"{r['best_epoch']}/{r['epochs']}"
        lines.append(f"{r['name']:28s} {ep:>12s} {r['tr_loss']:8.4f} {100*r['tr_acc']:7.2f} "
                     f"{r['te_loss']:8.4f} {100*r['te_acc']:7.2f} {r['cpu_epoch']:9.2f} "
                     f"{r['total']:9.1f} {1000*r['infer']:9.3f}")
    for key, title in (("tr_wrong", "TRAINING"), ("te_wrong", "TEST")):
        lines.append(f"\nMisclassified patterns per class - {title} set")
        lines.append(f"{'class':16s}" + "".join(f"  [{i+1}]".rjust(8) for i in range(len(results))))
        for c, cname in enumerate(CLASS_NAMES):
            lines.append(f"{str(c+1)+' '+cname:16s}" +
                         "".join(f"{r[key][c]:8d}" for r in results))
        lines.append(f"{'total':16s}" + "".join(f"{r[key].sum():8d}" for r in results))
    lines.append("columns: " + "; ".join(f"[{i+1}] {r['name']}" for i, r in enumerate(results)))
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write(text + "\n")
    cols = 3
    rows = int(np.ceil(len(results) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.flat[len(results):]:
        ax.axis("off")
    for ax, r in zip(axes.flat, results):
        ep = np.arange(1, r["epochs"] + 1)
        ax.plot(ep, r["hist"]["train"], label="training")
        ax.plot(ep, r["hist"]["val"], label="validation")
        ax.axvline(r["best_epoch"], ls="--", c="gray", label="best epoch")
        ax.set(title=r["name"], xlabel="epoch", ylabel="average cross entropy")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "error_curves.png"), dpi=200)
    plt.show()
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_data()
    # compile the Numba functions once so that compilation time is not measured
    tiny = [w.copy() for w in init_params(0)]
    for a in (0.0, 0.9):
        online_epoch(data[0], data[1], np.arange(2), *tiny,
                     *[np.zeros_like(w) for w in tiny], np.float32(0.01), np.float32(a))
    # items 8-9: the four online runs, exactly as specified
    results = [train(data, eta, alpha) for alpha in ALPHAS for eta in ETAS]
    best = max(results, key=lambda r: r["te_acc"])
    # extra experiment: alpha = 0.9 multiplies the effective step by 10 and makes online
    # learning unstable, so repeat those two cases with the normalized momentum rule
    results += [train(data, eta, 0.9, normalized=True) for eta in ETAS]
    # item 10: best of the four specified configurations, repeated with mini-batches
    print("\nBest online configuration:", best["name"])
    results += [train(data, best["eta"], best["alpha"], B=B) for B in BATCH_SIZES]
    report(results)
if __name__ == "__main__":
    main()
