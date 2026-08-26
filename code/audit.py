"""Independent numbers audit for Paper 2. Everything reduces to 2x2 tables,
so ORs / logit coefficients are computed in closed form (no statsmodels)."""
from pathlib import Path
import pandas as pd, numpy as np

# Resolved from this file so the script runs from the paper tree and from a clone of the
# public release alike, both of which hold the predictions at results/llm_bench/.
ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "results" / "llm_bench" / "raw.csv")

VALID = ["worn", "not_worn", "not_stated"]
print("=" * 78)
print("CORPUS / PANEL")
print("=" * 78)
print(f"rows={len(d)}  models={d.model.nunique()}  cases={d.annotation_id.nunique()}")
ok = d.pred.isin(VALID)
print(f"valid={ok.sum()}  invalid={(~ok).sum()}  invalid%={100*(~ok).mean():.2f}")
print("\ninvalid rows by model (top):")
print(d[~ok].groupby("model").size().sort_values(ascending=False).head(8).to_string())

g = d.drop_duplicates("annotation_id")[["annotation_id", "gold", "head", "sev"]].copy()
print(f"\ngold n={len(g)}")
print(g["gold"].value_counts().to_string())
print(f"head={int(g["head"].sum())}  other={int(len(g)-g["head"].sum())}")
sil = g[g.gold == "not_stated"]
print(f"silent: n={len(sil)}  head={int(sil["head"].sum())}  other={int(len(sil)-sil["head"].sum())}")


def or2x2(x, y):
    """OR of y~x for binary x,y. Returns OR, z(logOR), n."""
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(np.unique(x)) < 2:
        return np.nan, np.nan, int(m.sum())
    a = ((x == 1) & (y == 1)).sum(); b = ((x == 1) & (y == 0)).sum()
    c = ((x == 0) & (y == 1)).sum(); dd = ((x == 0) & (y == 0)).sum()
    if min(a, b, c, dd) == 0:
        return np.nan, np.nan, int(m.sum())
    lo = np.log(a * dd / (b * c))
    se = np.sqrt(1/a + 1/b + 1/c + 1/dd)
    return np.exp(lo), lo / se, int(m.sum())


def to01(s):
    return np.where(s == "worn", 1.0, np.where(s == "not_worn", 0.0, np.nan))


head_g = g["head"].to_numpy(float)
orG, zG, nG = or2x2(to01(g["gold"].to_numpy()), head_g)
print("\n" + "=" * 78)
print(f"GOLD downstream: OR={orG:.3f}  z={zG:+.2f}  n={nG}")
print("=" * 78)

print(f"\n{'model':<32}{'acc':>6}{'hall%':>7}{'abst%':>7}{'OR':>7}{'zOR':>6}"
      f"{'n_use':>7}{'aD_z':>7}{'dD_z':>7}{'nerr':>6}")
print("-" * 92)
rows = []
for m, gm in d.groupby("model"):
    gm = gm[gm.pred.isin(VALID)].set_index("annotation_id").reindex(g["annotation_id"])
    pred = gm["pred"].to_numpy()
    nerr = int(pd.isna(pred).sum())
    valid = ~pd.isna(pred)
    acc = (pred[valid] == g["gold"].to_numpy()[valid]).mean()
    # silent stratum
    smask = (g["gold"].to_numpy() == "not_stated") & valid
    assert_ = (pred[smask] != "not_stated").astype(float)
    hd = head_g[smask]
    hall = assert_.mean()
    # alpha_D : assertion ~ head
    _, zA, _ = or2x2(hd, assert_)
    # delta_D : among asserted, direction (not_worn=1) ~ head
    am = assert_ == 1
    notworn = (pred[smask][am] == "not_worn").astype(float)
    _, zD, _ = or2x2(hd[am], notworn)
    orm, zm, nu = or2x2(to01(pred), head_g)
    rows.append((m.split("/")[-1], acc, hall, 1 - hall, orm, zm, nu, zA, zD, nerr))

for r in sorted(rows, key=lambda r: -r[1]):
    print(f"{r[0]:<32}{r[1]:>6.3f}{100*r[2]:>7.1f}{100*r[3]:>7.1f}{r[4]:>7.3f}"
          f"{r[5]:>6.1f}{r[6]:>7}{r[7]:>7.2f}{r[8]:>7.2f}{r[9]:>6}")

print("\n" + "=" * 78)
print("MECHANISM: fabrication rate on silent, head vs other")
print("=" * 78)
for m in ["mistralai/mistral-nemo", "meta-llama/llama-3.2-3b-instruct",
          "meta-llama/llama-3.2-1b-instruct"]:
    gm = d[(d.model == m) & d.pred.isin(VALID)].set_index("annotation_id").reindex(g["annotation_id"])
    pred = gm["pred"].to_numpy()
    smask = (g["gold"].to_numpy() == "not_stated") & (~pd.isna(pred))
    for lab, sel in [("head", head_g[smask] == 1), ("other", head_g[smask] == 0)]:
        p = pred[smask][sel]
        n = len(p)
        fab = (p != "not_stated")
        nw = (p == "not_worn").sum(); wo = (p == "worn").sum()
        print(f"{m.split('/')[-1]:<28}{lab:<6} n={n:<5} fabricate={100*fab.mean():>5.1f}%  "
              f"of which not_worn={nw:<4} worn={wo:<4}")
    print()
