"""Construct observed transitions and distinct, screened rater votes."""

from pathlib import Path
import pandas as pd
import numpy as np
import re
import json
import os

D = Path(os.environ.get("FLUENCY_WORK", Path(__file__).resolve().parent / "work"))
D.mkdir(exist_ok=True, parents=True)
p = (
    pd.read_csv(D / "participant.csv")
    .query("domain=='animals' and subject>5000")
    .sort_values(["subject", "response_number"])
    .copy()
)
assert (
    p.checked_words.notna().all()
    and (p.groupby("subject").response_number.diff().dropna() == 1).all()
)
p["b"] = p.checked_words.str.strip().str.lower()
p["a"] = p.groupby("subject").b.shift()
p["q"] = p.participant_designated_switch
v = set(p.b)
p = p[p.a.notna()].copy()
assert set(p.q) == {0, 1}
p[["subject", "response_number", "a", "b", "q"]].to_csv(
    D / "participants_clean.csv", index=False
)
canon = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
mapping = {canon(s): s for s in sorted(v)}
s = pd.read_csv(
    D / "rater.csv",
    usecols=[
        "ID",
        "sona_id",
        "type_of_trial",
        "recorded_at",
        "domain",
        "subject",
        "current_pair",
        "response",
        "cluster",
        "response_number",
    ],
    dtype=str,
)
sona = set(s.loc[s.sona_id.notna(), "ID"])
d = s[s.type_of_trial == "prolific_id"].copy()
d["key"] = (
    d.response.str.split(":", n=1)
    .str[-1]
    .str.replace(r'[\\{}"]', "", regex=True)
    .str.split("@", n=1)
    .str[0]
)
dup = (
    set(d.loc[d.recorded_at != d.groupby("key").recorded_at.transform("min"), "ID"]) - sona
)
s = s[~s.ID.isin(dup)]
c = s[s.type_of_trial == "comparison"].copy()
inc = c.groupby(["ID", "domain"]).subject.nunique()
exc = set(inc[inc != 6].index.get_level_values(0))
t = s[(s.type_of_trial == "attention") & s.response.notna()].copy()


def close(x, y):
    if abs(len(x) - len(y)) > 1:
        return False
    if len(x) == len(y):
        return sum(a != b for a, b in zip(x, y)) <= 1
    if len(x) > len(y):
        x, y = y, x
    i = 0
    while i < len(x) and x[i] == y[i]:
        i += 1
    return x[i:] == y[i + 1 :]


def att(row):
    if pd.isna(row.current_pair):
        return np.nan
    return int(
        any(
            close(row.response.lower().strip(), x.strip().lower())
            for x in row.current_pair.split(",")[:2]
        )
    )


t["ok"] = [att(r) for r in t.itertuples()]
bad = t.groupby("ID").ok.sum()
exc |= set(c.ID) - set(bad[bad >= 15].index)
# Audit the attention test as written in the authors' R notebook, retaining our locked labels.
complete_ids = set(c.ID) - set(inc[inc != 6].index.get_level_values(0))


def literal(r):
    if pd.isna(r.current_pair):
        return np.nan
    return int(any(close(r.response.lower(), x) for x in r.current_pair.split(",")[:2]))


t["literal"] = [literal(r) for r in t.itertuples()]
literal_sum = t.groupby("ID").literal.agg(lambda x: x.sum(skipna=False))
audit = {
    "complete_after_repeat_screen": len(complete_ids),
    "our_rule": len(set(c.ID) - exc),
}
for col, vals in [("literal", literal_sum), ("normalized", bad)]:
    for rule, reject in [
        ("R_rule", set(vals[(vals > 0) & (vals < 15)].index)),
        ("strict", set(c.ID) - set(vals[vals >= 15].index)),
    ]:
        audit[col + "_" + rule] = len(complete_ids - reject)
(D / "screen_audit.json").write_text(json.dumps(audit, indent=2))
c = c[~c.ID.isin(exc)]
s0 = {
    "all_domains_raters": c.ID.nunique(),
    "participant_words": len(v),
    "participant_subjects": p.subject.nunique(),
    "participant_edges": len(p),
}
c = c[(c.domain == "animals") & c.response.isin(["0", "1"])].copy()
s0["animal_raters"] = c.ID.nunique()
s0["animal_ratings"] = len(c)


def pair(z):
    a, b = z.current_pair.lower().replace("hello", str(z.cluster).lower(), 1).split(",")
    return sorted([mapping.get(canon(x), x.strip().replace("_", " ")) for x in (a, b)])


pairs = [pair(z) for z in c.itertuples()]
c[["a", "b"]] = pairs
c = c.sort_values("recorded_at", kind="stable").drop_duplicates(["ID", "a", "b"])
c["q"] = c.response.astype(int)
ag = c.groupby(["a", "b"], as_index=False).agg(q=("q", "mean"), n=("q", "size"))
ag = ag[ag.n >= 2]
ag.to_csv(D / "raters_clean.csv", index=False)
s0["distinct_votes"] = len(c)
s0["rater_pairs"] = len(ag)
(D / "qc.json").write_text(json.dumps(s0, indent=2))
print(s0)
print("extra words", sorted((set(ag.a) | set(ag.b)) - v))
