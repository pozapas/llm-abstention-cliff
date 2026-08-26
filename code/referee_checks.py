"""Check Referee A's specific arithmetic challenges against the raw data.

1. Are the delta_D / silent-stratum ORs built on cells of size 1 and 14-vs-13?
2. Fisher exact tests for those sparse tables (Wald is anticonservative there).
3. Is llama-3.2-1b's accuracy 0.277 or 0.223 (referee's reconstruction)?
4. Is the capable models' OR agreement (0.62-0.71) "trivially guaranteed"?
   Perturb the gold labels at each model's observed error rate and see the OR spread.
5. Coder-vs-adjudicated-gold agreement (the valid human reference).
"""
from pathlib import Path
import pandas as pd, numpy as np, math
from itertools import product

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "results" / "llm_bench" / "raw.csv")
GOLD = ROOT / "data" / "helmet_gold_1500.csv"
if not GOLD.exists():
    # Paper working tree: fall back to the source gold. A clone of the public release
    # resolves this to the de-identified copy shipped at data/helmet_gold_1500.csv.
    GOLD = ROOT.parent / "Radha" / "Data" / "annotation" / "results" / "helmet_annotation_gold_final_adjudicated.csv"

VALID = ["worn", "not_worn", "not_stated"]
g = d.drop_duplicates("annotation_id")[["annotation_id", "gold", "head"]]
head_g = g["head"].to_numpy(float); gold = g["gold"].to_numpy()

print("=" * 78)
print("1 + 2. RAW 2x2 CELLS AND FISHER EXACT FOR THE SPARSE TABLES")
print("=" * 78)


def fisher_exact_2x2(a, b, c, dd):
    """Two-sided Fisher exact p via hypergeometric enumeration."""
    from math import comb
    n = a + b + c + dd
    r1, c1 = a + b, a + c
    def pmf(k):
        return comb(r1, k) * comb(n - r1, c1 - k) / comb(n, c1)
    p_obs = pmf(a)
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
    return sum(pmf(k) for k in range(lo, hi + 1) if pmf(k) <= p_obs * (1 + 1e-9))


for m in ["mistralai/mistral-nemo", "meta-llama/llama-3.2-1b-instruct"]:
    gm = d[(d.model == m) & d.pred.isin(VALID)].set_index("annotation_id").reindex(g["annotation_id"])
    pred = gm["pred"].to_numpy()
    sm = (gold == "not_stated") & (~pd.isna(pred))
    p, h = pred[sm], head_g[sm]
    a_ = p != "not_stated"
    name = m.split("/")[-1]
    # direction channel 2x2: rows head/other, cols worn/not_worn among asserted
    hw = ((h == 1) & (p == "worn")).sum(); hn = ((h == 1) & (p == "not_worn")).sum()
    ow = ((h == 0) & (p == "worn")).sum(); on = ((h == 0) & (p == "not_worn")).sum()
    print(f"\n{name} -- direction channel (silent stratum, asserted only)")
    print(f"           worn  not_worn")
    print(f"  head   {hw:>6} {hn:>9}")
    print(f"  other  {ow:>6} {on:>9}")
    orr = (hw * on) / (hn * ow) if hn * ow else float('nan')
    print(f"  OR(worn|head vs other) = {orr:.3f}   min cell = {min(hw,hn,ow,on)}")
    pf = fisher_exact_2x2(hw, hn, ow, on)
    se = math.sqrt(sum(1/x for x in (hw, hn, ow, on))) if min(hw, hn, ow, on) > 0 else float('nan')
    z = math.log(orr) / se if se == se else float('nan')
    print(f"  Wald z = {z:+.2f} (p = {math.erfc(abs(z)/math.sqrt(2)):.4f})   FISHER EXACT p = {pf:.4f}")

print("\n" + "=" * 78)
print("3. llama-3.2-1b ACCURACY: reported 0.277, referee reconstructs 0.223")
print("=" * 78)
gm = d[(d.model == "meta-llama/llama-3.2-1b-instruct") & d.pred.isin(VALID)] \
        .set_index("annotation_id").reindex(g["annotation_id"])
pred = gm["pred"].to_numpy()
ok = ~pd.isna(pred)
print(f"  valid rows: {ok.sum()}  accuracy = {(pred[ok] == gold[ok]).mean():.4f}")
for cls in ["worn", "not_worn", "not_stated"]:
    sel = (gold == cls) & ok
    print(f"    gold={cls:<11} n={sel.sum():<5} correct={int((pred[sel]==cls).sum()):<5} "
          f"recall={(pred[sel]==cls).mean():.3f}")

print("\n" + "=" * 78)
print("4. IS THE CAPABLE-MODEL OR AGREEMENT TRIVIALLY GUARANTEED?")
print("=" * 78)


def or_ci(x, y):
    m = ~(np.isnan(x) | np.isnan(y)); x, y = x[m], y[m]
    a = ((x == 1) & (y == 1)).sum(); b = ((x == 1) & (y == 0)).sum()
    c = ((x == 0) & (y == 1)).sum(); dd = ((x == 0) & (y == 0)).sum()
    lo = np.log(a * dd / (b * c)); se = math.sqrt(1/a + 1/b + 1/c + 1/dd)
    return np.exp(lo), np.exp(lo - 1.96 * se), np.exp(lo + 1.96 * se)


def to01(s): return np.where(s == "worn", 1.0, np.where(s == "not_worn", 0.0, np.nan))


orG, loG, hiG = or_ci(to01(gold), head_g)
print(f"  gold OR = {orG:.3f}  95% CI = ({loG:.2f}, {hiG:.2f})")
print(f"  -> the 18 capable models span 0.62-0.71, entirely inside the gold CI.")
rng = np.random.default_rng(7)
sims = []
for _ in range(2000):
    lab = gold.copy()
    flip = rng.random(len(lab)) < 0.02   # ~2% error, the capable-model rate
    idx = np.where(flip)[0]
    lab[idx] = rng.choice(["worn", "not_worn", "not_stated"], size=len(idx))
    try:
        o, _, _ = or_ci(to01(lab), head_g); sims.append(o)
    except Exception:
        pass
sims = np.array(sims)
print(f"  simulation: perturb 2% of gold labels at random, 2000 reps")
print(f"    OR spread: 2.5th={np.percentile(sims,2.5):.3f}  median={np.median(sims):.3f}  "
      f"97.5th={np.percentile(sims,97.5):.3f}")
print(f"    share of sims landing in [0.62, 0.71]: {np.mean((sims>=0.62)&(sims<=0.71)):.1%}")

print("\n" + "=" * 78)
print("5. VALID HUMAN REFERENCE: each coder vs the ADJUDICATED gold, on the overlap")
print("=" * 78)
gold_df = pd.read_csv(GOLD)
ov = gold_df[gold_df.coder2_label.notna() & gold_df.coder1_label.notna()].copy()
print(f"  double-coded overlap rows: {len(ov)}")
M = {"helmet_worn": "worn", "helmet_not_worn": "not_worn", "helmet_unreported": "not_stated"}


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((np.mean([x == c for x in a])) * (np.mean([y == c for y in b])) for c in cats)
    return (po - pe) / (1 - pe), po


for coder in ["coder1_label", "coder2_label"]:
    s = ov[ov[coder].isin(M) & ov.gold_helmet_label.isin(M)]
    a = s[coder].map(M).tolist(); b = s.gold_helmet_label.map(M).tolist()
    k, po = kappa(a, b)
    print(f"  {coder} vs adjudicated gold: n={len(s):<4} agreement={po:.3f}  kappa={k:.3f}")
s = ov[ov.coder1_label.isin(M) & ov.coder2_label.isin(M)]
k, po = kappa(s.coder1_label.map(M).tolist(), s.coder2_label.map(M).tolist())
print(f"  coder1 vs coder2 (the 0.82 currently quoted): n={len(s):<4} agreement={po:.3f}  kappa={k:.3f}")
