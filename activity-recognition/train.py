import torch as t, numpy as np, time, sys, itertools
from torch import nn
from pathlib import Path

t.set_num_threads(1)
models = ["CNN", "ResNet", "BiLSTM", "Hybrid", "Transformer"]
seeds = [42, 123, 2026, 7, 99]
sensors = {"both": slice(None), "acc": slice(6), "gyro": slice(6, None)}
jobs = list(itertools.product(sensors, seeds, models))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(32, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.BatchNorm1d(32),
        )

    def forward(self, x):
        return (x + self.layers(x)).relu()


def conv(c):
    return nn.Sequential(nn.Conv1d(c, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU())


class Net(nn.Module):
    def __init__(self, name, c):
        super().__init__()
        self.name = name
        d = c * 8
        if name == "CNN":
            self.net = nn.Sequential(conv(d), conv(32), conv(32))
        if name == "ResNet":
            self.net = nn.Sequential(conv(d), Block(), Block(), Block())
        if name == "Hybrid":
            self.net = nn.Sequential(conv(d), conv(32))
        if name in ["BiLSTM", "Hybrid"]:
            self.rnn = nn.LSTM(
                d if name == "BiLSTM" else 32,
                16,
                2,
                bidirectional=True,
                batch_first=True,
            )
        if name == "Transformer":
            self.embed = nn.Linear(d, 32)
            self.pos = nn.Parameter(t.randn(1, 16, 32) * 0.02)
            self.att = nn.Sequential(
                *[
                    nn.TransformerEncoderLayer(32, 4, 64, 0.1, batch_first=True)
                    for _ in range(2)
                ]
            )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 6))

    def forward(self, x):
        x = x.reshape(len(x), 16, -1)
        if hasattr(self, "net"):
            x = self.net(x.transpose(1, 2)).transpose(1, 2)
        if hasattr(self, "rnn"):
            x = self.rnn(x)[0]
        if hasattr(self, "att"):
            x = self.att(self.embed(x) + self.pos)
        return self.head(x.mean(1))


def get(part):
    a = np.load(part + ".npz")
    return t.from_numpy(a["x"]), t.from_numpy(a["y"])


def run(sensor, seed, name):
    path = Path(f"runs/{sensor}_{seed}_{name}.pt")
    if path.exists():
        return
    t.manual_seed(seed)
    rng = t.Generator().manual_seed(seed)
    x, y = get("train")
    v, w = get("val")
    x = x[:, :, sensors[sensor]].contiguous()
    v = v[:, :, sensors[sensor]].contiguous()
    m = Net(name, x.size(-1))
    opt = t.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.01)
    history = []
    best = -1
    start = time.perf_counter()
    for epoch in range(1, 16):
        m.train()
        total = 0
        for idx in t.randperm(len(y), generator=rng).split(256):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        m.eval()
        with t.no_grad():
            p = t.cat([m(z) for z in v.split(256)]).argmax(1)
            cm = t.bincount(6 * w + p, minlength=36).reshape(6, 6)
            score = (2 * cm.diag() / (cm.sum(0) + cm.sum(1))).mean().item()
        history.append([epoch, total / len(y), score])
        if score > best:
            best = score
            state = {k: a.clone() for k, a in m.state_dict().items()}
            chosen = epoch
    seconds = time.perf_counter() - start
    t.save(
        dict(weights=state, epoch=chosen, history=history, seconds=seconds),
        path.with_suffix(".tmp"),
    )
    path.with_suffix(".tmp").replace(path)
    print(path, round(best, 4), round(seconds, 2), flush=True)


if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    for j in jobs[int(sys.argv[1]) :: int(sys.argv[2])] if len(sys.argv) > 1 else jobs:
        run(*j)
