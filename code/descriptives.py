"""descriptives.py -- build the study's descriptive table.

The corpus table in the paper only counted label classes. A proper descriptive table should
also test the premise the whole paper rests on: that the DOCUMENTED and SILENT strata are not
exchangeable. If documentation were missing at random, the two strata would look alike on
everything except the helmet field. If instead documentation is driven by the injury, they
will differ, and that difference is the collider made visible in the data rather than argued
from a diagram.

Reports n (%) by gold stratum, with a chi-square test of independence (or a t-test for age),
and the absolute standardized difference between documented and silent.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "helmet_gold_1500.csv"
if not GOLD.exists():
    # Paper working tree: fall back to the source gold. A clone of the public release
    # resolves this to the de-identified copy shipped at data/helmet_gold_1500.csv.
    GOLD = ROOT.parent / "Radha" / "Data" / "annotation" / "results" / "helmet_annotation_gold_final_adjudicated.csv"
M = {"helmet_worn": "worn", "helmet_not_worn": "not_worn", "helmet_unreported": "not_stated"}

d = pd.read_csv(GOLD)
d = d[d.gold_helmet_label.isin(M)].copy()
d["g"] = d.gold_helmet_label.map(M)
d["documented"] = (d.g != "not_stated").astype(int)
d["head"] = (d.head_face_flag == 1).astype(int)
d["narr_words"] = d.Narrative_1.fillna("").str.split().str.len()
print(f"n = {len(d)}   documented = {d.documented.sum()}   silent = {(1-d.documented).sum()}\n")


def chisq(tab):
    """Chi-square statistic and p for a contingency table (no scipy)."""
    tab = np.asarray(tab, float)
    if tab.min() < 0 or tab.sum() == 0: return np.nan, np.nan
    exp = tab.sum(1, keepdims=True) @ tab.sum(0, keepdims=True) / tab.sum()
    if (exp < 1).any(): return np.nan, np.nan
    chi = ((tab - exp) ** 2 / exp).sum()
    df = (tab.shape[0] - 1) * (tab.shape[1] - 1)
    # survival function of chi2 via regularized upper incomplete gamma
    def gammainc_up(s, x):
        if x < s + 1:
            # series for lower, then complement
            term, tot, n = 1.0 / s, 1.0 / s, 0
            while abs(term) > 1e-14 * abs(tot) and n < 10000:
                n += 1; term *= x / (s + n); tot += term
            return 1.0 - tot * math.exp(-x + s * math.log(x) - math.lgamma(s))
        # continued fraction for upper
        tiny = 1e-300
        b, c, dd, h = x + 1 - s, 1 / tiny, 1 / (x + 1 - s), 1 / (x + 1 - s)
        for i in range(1, 10000):
            an = -i * (i - s); b += 2
            dd = an * dd + b; dd = tiny if abs(dd) < tiny else dd
            c = b + an / c;   c = tiny if abs(c) < tiny else c
            dd = 1 / dd; de = dd * c; h *= de
            if abs(de - 1) < 1e-14: break
        return h * math.exp(-x + s * math.log(x) - math.lgamma(s))
    p = gammainc_up(df / 2, chi / 2)
    return chi, max(min(p, 1.0), 0.0)


def smd_bin(p1, p0):
    """Absolute standardized mean difference for a proportion."""
    pooled = (p1 * (1 - p1) + p0 * (1 - p0)) / 2
    return abs(p1 - p0) / math.sqrt(pooled) if pooled > 0 else 0.0


def block(var, label, order=None, top=None):
    s = d[[var, "g", "documented"]].dropna()
    cats = order or (s[var].value_counts().index.tolist()[:top] if top else sorted(s[var].unique()))
    print(f"\n--- {label} ---")
    tab = []
    for c in cats:
        row = [(s[(s[var] == c) & (s.g == k)].shape[0]) for k in ("worn", "not_worn", "not_stated")]
        tab.append(row)
        n_doc = row[0] + row[1]; n_sil = row[2]
        p_doc = n_doc / max(s.documented.sum(), 1)
        p_sil = n_sil / max((1 - s.documented).sum(), 1)
        print(f"  {str(c)[:26]:<28} worn={row[0]:>4}  not_worn={row[1]:>4}  silent={row[2]:>5}   "
              f"doc%={100*p_doc:>5.1f}  sil%={100*p_sil:>5.1f}  SMD={smd_bin(p_doc,p_sil):.3f}")
    chi, p = chisq(tab)
    print(f"  chi2 across gold strata: {chi:.1f}  p = {p:.2e}" if chi == chi else "  chi2: n/a")


block("Sex_cat", "Sex")
block("head", "Head or face injury", order=[1, 0])
block("severity_label", "Severity / disposition", top=6)
block("Body_Part_cat", "Body part (top 6)", top=6)
block("Location_cat", "Location (top 5)", top=5)
block("Year", "Year")

print("\n--- Age (years) ---")
for k in ("worn", "not_worn", "not_stated"):
    a = d.loc[d.g == k, "Prsn_Age"] if "Prsn_Age" in d else d.loc[d.g == k, "Age"]
    print(f"  {k:<12} n={a.notna().sum():>5}  mean={a.mean():>5.1f}  sd={a.std():>5.1f}  median={a.median():>5.1f}")
a1 = d.loc[d.documented == 1, "Age"].dropna(); a0 = d.loc[d.documented == 0, "Age"].dropna()
sp = math.sqrt((a1.var() + a0.var()) / 2)
t = (a1.mean() - a0.mean()) / (sp * math.sqrt(1 / len(a1) + 1 / len(a0)))
print(f"  documented mean={a1.mean():.1f} vs silent mean={a0.mean():.1f}   "
      f"t={t:+.2f}   SMD={abs(a1.mean()-a0.mean())/sp:.3f}")

print("\n--- Narrative length (words) ---")
for k in ("worn", "not_worn", "not_stated"):
    w = d.loc[d.g == k, "narr_words"]
    print(f"  {k:<12} mean={w.mean():>5.1f}  sd={w.std():>4.1f}  median={w.median():>5.1f}")
w1 = d.loc[d.documented == 1, "narr_words"]; w0 = d.loc[d.documented == 0, "narr_words"]
sp = math.sqrt((w1.var() + w0.var()) / 2)
print(f"  documented mean={w1.mean():.1f} vs silent mean={w0.mean():.1f}   "
      f"SMD={abs(w1.mean()-w0.mean())/sp:.3f}")
