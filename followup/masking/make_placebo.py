"""Placebo masking for arm M1p (design review item B2). No model call.

Run from the Paper2 root, after mask.py:  python R1/runs/masking/make_placebo.py
For each silent narrative, the injury text stays intact and the same number of [MASKED] tokens as in its
M1 text (masked_silent.csv) are placed, by seed 20261209, on single words that are
  - not an included lexicon token, not a glued word that mask.py would mask, not an adjacency word (ADJ_WORDS, NO, STATUS),
  - not in the diagnosis clause (from the first DX on),
  - not in the leading age and sex code (the first word run), and
  - not within two words of a helmet mention.
If a narrative has fewer eligible words than needed, all eligible words are masked and the row is flagged.
Output: R1/runs/masking/placebo_silent.csv (annotation_id, head_face_flag, helmet_mention, placebo, n_target, n_placebo, capped).
"""
import hashlib
import pathlib
import re

import numpy as np
import pandas as pd

import mask as M  # same folder; loads lexicon.csv and the frame vocabulary

SEED = 20261209
HERE = pathlib.Path(__file__).resolve().parent
TOKEN = M.TOKEN
ADJ = {w.upper() for w in M.ADJ_WORDS} | {"NO", "STATUS"}
TOK_RE = re.compile(r"[A-Za-z0-9]+")


def placebo(text, k, rng):
    dx = M.DX_RE.search(text)
    limit = dx.start() if dx else len(text)
    words = [(m.start(), m.end(), m.group(0)) for m in TOK_RE.finditer(text)]
    helm = {i for i, (_, _, w) in enumerate(words) if "HELM" in w.upper()}
    near = {j for i in helm for j in range(i - 2, i + 3)}
    elig = []
    for i, (s, e, w) in enumerate(words):
        u = w.upper()
        if i == 0 or e > limit or i in near or not u.isalpha():
            continue
        if u in M.LEX or u in ADJ or M.glued(u):
            continue
        elig.append(i)
    pick = sorted(rng.choice(elig, size=min(k, len(elig)), replace=False).tolist()) if elig and k else []
    out, last = [], 0
    for i in pick:
        s, e, _ = words[i]
        out += [text[last:s], TOKEN]
        last = e
    out.append(text[last:])
    return "".join(out), len(pick), len(elig) < k


if __name__ == "__main__":
    g = pd.read_csv(M.ROOT / "release" / "data" / "helmet_gold_1500.csv", dtype=str, keep_default_na=False)
    m = pd.read_csv(HERE / "masked_silent.csv", dtype=str, keep_default_na=False)
    d = m.merge(g[["annotation_id", "Narrative_1"]], on="annotation_id", how="left").sort_values("annotation_id").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    d["n_target"] = d.masked.str.count(re.escape(TOKEN))
    res = [placebo(t, k, rng) for t, k in zip(d.Narrative_1, d.n_target)]
    d["placebo"] = [r[0] for r in res]
    d["n_placebo"] = [r[1] for r in res]
    d["capped"] = [int(r[2]) for r in res]
    hm = d.Narrative_1.map(lambda t: len(M.HELMET_RE.findall(t)))
    assert (d.placebo.map(lambda t: len(M.HELMET_RE.findall(t))) == hm).all(), "placebo removed helmet text"
    out = HERE / "placebo_silent.csv"
    d[["annotation_id", "head_face_flag", "helmet_mention", "placebo", "n_target", "n_placebo", "capped"]].to_csv(out, index=False)
    p = d[d.helmet_mention == "0"]
    print("records", len(d), "primary population", len(p), "target tokens", int(p.n_target.sum()),
          "placed", int(p.n_placebo.sum()), "capped rows", int(p.capped.sum()))
    print("mean placed per narrative by D:", p.groupby("head_face_flag").n_placebo.mean().round(3).to_dict(),
          "M1 tokens by D:", p.groupby("head_face_flag").n_target.mean().round(3).to_dict())
    print(hashlib.sha256(out.read_bytes()).hexdigest(), out.name)
