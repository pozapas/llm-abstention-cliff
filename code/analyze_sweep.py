"""analyze_sweep.py -- what the low-end sweep and the test-retest say.

Answers two referee objections with data instead of hedging:
  A. Is the abstention cliff a threshold in SIZE or in GENERATION? The main panel confounds them.
     The size-matched pairs (12B current vs 12B older; 27B older vs 27B current; 3B current vs
     3B older) break the confound.
  B. Is the gap between the regimes real, or an artifact of a convenience panel? Densely sampling
     3B-27B either fills the middle (gradient) or leaves it empty (discontinuity).
  C. Is a single temperature-0 pass reproducible?
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np, pandas as pd

_PAPER = Path(__file__).resolve().parent.parent
OUT = _PAPER / "results" / "llm_bench"
VALID = ["worn", "not_worn", "not_stated"]


def or2x2(x, y):
    m = ~(np.isnan(x) | np.isnan(y)); x, y = x[m], y[m]
    if len(np.unique(x)) < 2: return np.nan, np.nan
    a = ((x == 1) & (y == 1)).sum(); b = ((x == 1) & (y == 0)).sum()
    c = ((x == 0) & (y == 1)).sum(); d = ((x == 0) & (y == 0)).sum()
    if min(a, b, c, d) == 0: return np.nan, np.nan
    lo = math.log(a * d / (b * c)); se = math.sqrt(1/a + 1/b + 1/c + 1/d)
    return math.exp(lo), lo / se


def to01(s): return np.where(s == "worn", 1.0, np.where(s == "not_worn", 0.0, np.nan))


def kappa3(a, b):
    cats = ["worn", "not_worn", "not_stated"]
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return (po - pe) / (1 - pe)


# ---------------------------------------------------------------- main panel, for reference
raw = pd.read_csv(OUT / "raw.csv")
g = raw.drop_duplicates("annotation_id")[["annotation_id", "gold", "head"]]
head_g = g["head"].to_numpy(float); gold = g["gold"].to_numpy()
MAIN_SIZE = {"meta-llama/llama-3.2-1b-instruct": 1, "meta-llama/llama-3.2-3b-instruct": 3,
             "qwen/qwen3.5-9b": 9, "mistralai/mistral-nemo": 12, "openai/gpt-oss-20b": 20,
             "qwen/qwen3.5-27b": 27, "meta-llama/llama-3.3-70b-instruct": 70}
MAIN_GEN = {"meta-llama/llama-3.2-1b-instruct": "older",
            "meta-llama/llama-3.2-3b-instruct": "older",
            "mistralai/mistral-nemo": "older",
            "qwen/qwen3.5-9b": "current", "openai/gpt-oss-20b": "current",
            "qwen/qwen3.5-27b": "current", "meta-llama/llama-3.3-70b-instruct": "current"}


def score(df, model_col="model"):
    rows = []
    for m, gm in df.groupby(model_col):
        gm = gm[gm.pred.isin(VALID)].set_index("annotation_id").reindex(g["annotation_id"])
        pred = gm["pred"].to_numpy()
        ok = ~pd.isna(pred)
        nerr = int((~ok).sum())
        acc = (pred[ok] == gold[ok]).mean()
        k = kappa3(pred[ok], gold[ok])
        sm = (gold == "not_stated") & ok
        a = (pred[sm] != "not_stated").astype(float)
        h = head_g[sm]
        _, zA = or2x2(h, a)
        orr, zor = or2x2(to01(pred), head_g)
        rows.append(dict(model=m, n_err=nerr, acc=acc, kappa=k, halluc=a.mean(),
                         abstain=1 - a.mean(), zA=zA, OR=orr, zOR=zor))
    return pd.DataFrame(rows)


print("=" * 92)
print("A + B.  LOW-END GENERATION-MATCHED SWEEP")
print("=" * 92)
sw = pd.read_csv(OUT / "sweep.csv")
meta = sw.drop_duplicates("model").set_index("model")[["params_B", "generation"]]
s = score(sw).set_index("model").join(meta)

main = score(raw[raw.model.isin(MAIN_SIZE)]).set_index("model")
main["params_B"] = [MAIN_SIZE[m] for m in main.index]
main["generation"] = [MAIN_GEN[m] for m in main.index]
main["src"] = "main panel"
s["src"] = "new sweep"
allm = pd.concat([s, main]).sort_values("params_B")

print(f"{'model':<44}{'B':>5} {'gen':<8}{'kappa':>7}{'hall%':>7}{'OR':>7}{'err':>6}  {'src'}")
print("-" * 92)
for m, r in allm.iterrows():
    print(f"{m:<44}{r.params_B:>5.0f} {r.generation:<8}{r.kappa:>7.3f}{100*r.halluc:>7.1f}"
          f"{r.OR:>7.2f}{r.n_err:>6.0f}  {r.src}")

print("\n--- SIZE-MATCHED PAIRS: the confound the main panel could not break ---")
for b in sorted(set(allm.params_B)):
    sub = allm[allm.params_B == b]
    if sub.generation.nunique() > 1:
        print(f"\n  {b:.0f}B:")
        for m, r in sub.iterrows():
            verdict = "FABRICATES" if r.halluc > 0.2 else "abstains"
            print(f"    {r.generation:<8} {m:<42} hall={100*r.halluc:5.1f}%  "
                  f"kappa={r.kappa:.3f}  -> {verdict}")

print("\n--- IS THE MIDDLE EMPTY? (abstention rate, ascending) ---")
mid = allm.sort_values("abstain")
for m, r in mid.iterrows():
    bar = "#" * int(round(40 * r.abstain))
    print(f"  {100*r.abstain:>5.1f}% |{bar:<40}| {m} ({r.params_B:.0f}B, {r.generation})")
gap = [r.abstain for _, r in allm.iterrows() if 0.20 < r.abstain < 0.95]
print(f"\n  models landing strictly between 20% and 95% abstention: {len(gap)}")
print("  (the main panel had exactly 1: mistral-nemo at 74.9%)")

# ---------------------------------------------------------------- test-retest
print("\n" + "=" * 92)
print("C.  TEST-RETEST at temperature 0")
print("=" * 92)
rt = pd.read_csv(OUT / "retest.csv")
for m in rt.model.unique():
    base = raw[(raw.model == m) & raw.pred.isin(VALID)].set_index("annotation_id")["pred"]
    print(f"\n{m}")
    runs = {1: base}
    for r in sorted(rt.run.unique()):
        runs[r] = rt[(rt.model == m) & (rt.run == r) & rt.pred.isin(VALID)] \
                    .set_index("annotation_id")["pred"]
    ids = set.intersection(*[set(v.index) for v in runs.values()])
    ids = sorted(ids)
    print(f"  cases common to all runs: {len(ids)}")
    keys = sorted(runs)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a = runs[keys[i]].reindex(ids).to_numpy()
            b = runs[keys[j]].reindex(ids).to_numpy()
            print(f"    run{keys[i]} vs run{keys[j]}: agreement={np.mean(a==b):.4f}  "
                  f"kappa={kappa3(a,b):.4f}")
    for r in keys:
        p = runs[r].reindex(ids).to_numpy()
        sm = np.array([gold[list(g['annotation_id']).index(i)] for i in ids]) == "not_stated"
        print(f"    run{r} hallucination on silent: {100*np.mean(p[sm] != 'not_stated'):.1f}%")
