"""Sample passages uniformly per spelling and extract frozen BERT target vectors."""

from pathlib import Path
import re
import random
import json
import collections
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from safetensors.numpy import load_file
from scipy.special import ndtr, softmax
from tokenizers import BertWordPieceTokenizer
import os
import sys

D = Path(os.environ.get("FLUENCY_WORK", Path(__file__).resolve().parent / "work"))
mode = sys.argv[1]
assert mode in ("early", "a", "b")
cap = 24 if mode == "early" else 32
shard = 1 if mode == "b" else 0
s = pd.concat([pd.read_csv(D / f) for f in ["participants_clean.csv", "raters_clean.csv"]])
terms = sorted(set(s.a) | set(s.b))
heads = collections.defaultdict(list)
for term in terms:
    parts = tuple(re.findall(r"[a-z]+", term.lower()))
    if parts:
        heads[parts[0]].append((term, parts))
seed = {"early": 486, "a": 1491, "b": 1492}[mode]
rng = random.Random(seed)
found = collections.Counter()
samples = collections.defaultdict(list)
word = re.compile("[a-z]+", re.I)
paragraphs = 0
for batch in pq.ParquetFile(D / f"wiki{shard}.parquet").iter_batches(
    batch_size=2048, columns=["text"]
):
    for par in batch.column(0).to_pylist():
        if not par or len(par) < 100 or par.lstrip().startswith("="):
            continue
        paragraphs += 1
        matches = list(word.finditer(par))
        tokens = [m.group().lower() for m in matches]
        seen = set()
        for i, w in enumerate(tokens):
            for term, parts in heads.get(w, ()):
                k = len(parts)
                if term in seen or tuple(tokens[i : i + k]) != parts:
                    continue
                seen.add(term)
                found[term] += 1
                slot = found[term] - 1 if found[term] <= cap else rng.randrange(found[term])
                if slot >= cap:
                    continue
                start = matches[max(0, i - 10)].start()
                end = matches[min(len(tokens) - 1, i + k + 9)].end()
                e = (
                    par[start:end],
                    matches[i].start() - start,
                    matches[i + k - 1].end() - start,
                )
                if slot >= len(samples[term]):
                    samples[term].append(e)
                else:
                    samples[term][slot] = e
        if mode == "early" and paragraphs >= 100000:
            break
    if mode == "early" and paragraphs >= 100000:
        break
print(
    "paragraphs",
    paragraphs,
    "covered",
    sum(len(x) >= 5 for x in samples.values()),
    flush=True,
)
(D / f"counts_{mode}.json").write_text(
    json.dumps(
        {"paragraphs": paragraphs, "total_terms": len(terms), "counts": dict(found)},
        indent=1,
    )
)
T = BertWordPieceTokenizer(str(D / "vocab.txt"), lowercase=True)
W = load_file(D / "model.safetensors")


def normalize(x, prefix):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-12) * W[
        prefix + ".weight"
    ] + W[prefix + ".bias"]


def dense(x, prefix):
    return x @ W[prefix + ".weight"].T + W[prefix + ".bias"]


def encode(ids):
    """Two encoder layers: masked attention, residual normalization, and GELU."""
    B, L = ids.shape
    p = "bert.embeddings."
    x = normalize(
        W[p + "word_embeddings.weight"][ids]
        + W[p + "position_embeddings.weight"][:L]
        + W[p + "token_type_embeddings.weight"][0],
        p + "LayerNorm",
    )
    for i in range(2):
        p = f"bert.encoder.layer.{i}."
        q, k, v = [
            dense(x, p + "attention.self." + s).reshape(B, L, 2, 64).transpose(0, 2, 1, 3)
            for s in ["query", "key", "value"]
        ]
        attention = softmax(
            q @ k.transpose(0, 1, 3, 2) / 8
            + ((ids == 0)[:, None, None, :]) * np.float32(-1e4),
            axis=-1,
        ).astype(np.float32)
        av = (attention @ v).transpose(0, 2, 1, 3).reshape(B, L, 128)
        x = normalize(
            dense(av, p + "attention.output.dense") + x, p + "attention.output.LayerNorm"
        )
        h = dense(x, p + "intermediate.dense")
        x = normalize(dense(h * ndtr(h), p + "output.dense") + x, p + "output.LayerNorm")
    return x


# First six sampled snippets for a preselected lexical ambiguity check, without labels.
audit = {
    k: [t[0] for t in samples.get(k, [])[:6]] for k in ("bat", "crane", "seal", "jaguar")
}
(D / f"audit_{mode}.json").write_text(json.dumps(audit, indent=1))
tasks = []
for term in sorted(samples):
    if mode == "early" and len(samples[term]) < 5:
        continue
    for line, st, en in samples[term]:
        enc = T.encode(line, add_special_tokens=False)
        loc = [i for i, (a, b) in enumerate(enc.offsets) if b > st and a < en]
        assert loc
        left = max(0, loc[0] - 23)
        right = min(len(enc.ids), loc[-1] + 24)
        tasks.append(
            (term, [101] + enc.ids[left:right] + [102], [i - left + 1 for i in loc])
        )
out = collections.defaultdict(list)
for off in range(0, len(tasks), 48):
    batch = tasks[off : off + 48]
    width = max(len(ids) for _, ids, _ in batch)
    ids = np.zeros((len(batch), width), dtype=int)
    for j, (_, ii, _) in enumerate(batch):
        ids[j, : len(ii)] = ii
    x = encode(ids)
    for j, (term, _, idx) in enumerate(batch):
        out[term].append(x[j, idx].mean(0))
np.savez_compressed(D / f"vectors_{mode}.npz", **{t: np.array(v) for t, v in out.items()})
print("embedded", len(tasks), flush=True)
