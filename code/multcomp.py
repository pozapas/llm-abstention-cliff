"""Multiple-comparison analysis of the outcome-dependence tests.

21 models x 2 channels = 42 tests. At alpha=0.05 the expected number of false positives is
~2.1, and the paper reports exactly 2 significant results. A referee will say the central
empirical claim is multiple-testing noise. Settle it: exact p-values, Bonferroni, and
Benjamini-Hochberg FDR.
"""
import pandas as pd, numpy as np, math

ROOT = r"C:\Users\nib37\OneDrive - Texas State University\AIT\Papers\TRB2027\NEISS Bicycle\Paper2_LLM_Abstention_Cliff"
d = pd.read_csv(ROOT + r"\results\llm_bench\raw.csv")
VALID = ["worn", "not_worn", "not_stated"]
g = d.drop_duplicates("annotation_id")[["annotation_id", "gold", "head"]]
head_g = g["head"].to_numpy(float); gold = g["gold"].to_numpy()


def or2x2(x, y):
    m = ~(np.isnan(x) | np.isnan(y)); x, y = x[m], y[m]
    if len(np.unique(x)) < 2: return np.nan, np.nan
    a = ((x == 1) & (y == 1)).sum(); b = ((x == 1) & (y == 0)).sum()
    c = ((x == 0) & (y == 1)).sum(); dd = ((x == 0) & (y == 0)).sum()
    if min(a, b, c, dd) == 0: return np.nan, np.nan
    lo = np.log(a * dd / (b * c)); se = math.sqrt(1/a + 1/b + 1/c + 1/dd)
    return lo, lo / se


def norm_sf(z):  # two-sided p from standard normal
    return math.erfc(abs(z) / math.sqrt(2))


tests = []
for m, gm in d.groupby("model"):
    gm = gm[gm.pred.isin(VALID)].set_index("annotation_id").reindex(g["annotation_id"])
    pred = gm["pred"].to_numpy()
    sm = (gold == "not_stated") & (~pd.isna(pred))
    p = pred[sm]; h = head_g[sm]
    a = (p != "not_stated").astype(float)
    _, zA = or2x2(h, a)
    am = a == 1
    nw = (p[am] == "not_worn").astype(float)
    _, zD = or2x2(h[am], nw)
    name = m.split("/")[-1]
    for chan, z in (("alpha_D", zA), ("delta_D", zD)):
        if np.isfinite(z):
            tests.append((name, chan, z, norm_sf(z)))

tests_sorted = sorted(tests, key=lambda t: t[3])
n = len(tests)
print(f"total tests actually estimable: {n} (21 models x 2 channels, minus undefined cells)")
print(f"expected false positives at alpha=0.05: {0.05*n:.1f}")
print(f"Bonferroni threshold: alpha = {0.05/n:.5f}  -> |z| > {2.807:.2f} approx")
print()
print(f"{'model':<32}{'channel':<9}{'z':>7}{'p':>12}{'BH crit':>10}  {'survives'}")
print("-" * 82)
bh_sig = set()
for i, (name, chan, z, p) in enumerate(tests_sorted, 1):
    crit = 0.05 * i / n
    if p <= crit:
        bh_sig.add((name, chan))
for i, (name, chan, z, p) in enumerate(tests_sorted[:8], 1):
    crit = 0.05 * i / n
    flags = []
    if p < 0.05: flags.append("raw")
    if p < 0.05 / n: flags.append("BONFERRONI")
    if (name, chan) in bh_sig: flags.append("BH-FDR")
    print(f"{name:<32}{chan:<9}{z:>7.2f}{p:>12.2e}{crit:>10.4f}  {', '.join(flags) or '-'}")

print()
print("Bonferroni survivors:", [(n_, c) for n_, c, z, p in tests if p < 0.05 / len(tests)])
print("BH-FDR survivors    :", sorted(bh_sig))
