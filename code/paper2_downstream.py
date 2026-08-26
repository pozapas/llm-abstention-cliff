"""
paper2_downstream.py — the practical payoff: does the abstention cliff actually BIAS a
downstream safety estimate? Recompute helmet->head-injury (logit) using each model's
extracted labels vs the human GOLD labels, on the same 1,464 gold cases.
A good model should reproduce the gold estimate; a fabricating cheap model should not.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

# Resolved from this file so the script runs from any working directory, in the paper tree
# and in a clone of the public release alike.
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "llm_bench" / "raw.csv"

try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

def est(helmet, head):
    """logit head ~ helmet; return coef + z. helmet in {0,1}, drop NaN."""
    m=~np.isnan(helmet)
    y=head[m]; x=helmet[m]
    if len(np.unique(x))<2 or y.sum()<3: return np.nan,np.nan,int(m.sum())
    X=sm.add_constant(x)
    try:
        r=sm.Logit(y,X).fit(disp=False); return r.params[1], r.params[1]/r.bse[1], int(m.sum())
    except Exception: return np.nan,np.nan,int(m.sum())

def to01(s):  # worn=1, not_worn=0, else NaN (not_stated dropped)
    return np.where(s=="worn",1.0,np.where(s=="not_worn",0.0,np.nan))

def main():
    d=pd.read_csv(RAW)
    d=d[d["pred"].isin(["worn","not_worn","not_stated"])]
    # gold benchmark estimate (one row per case)
    g=d.drop_duplicates("annotation_id")[["annotation_id","gold","head"]].copy()
    head_g=g["head"].to_numpy(float); helm_g=to01(g["gold"].to_numpy())
    bG,zG,nG=est(helm_g,head_g)
    orG=np.exp(bG)
    print(f"GOLD (human labels):  head~helmet OR={orG:.3f} (z={zG:+.1f}, n={nG})\n")
    print(f"{'model':<34}{'tier':<11}{'OR':>7}{'z':>7}{'n_used':>8}{'bias vs gold':>14}")
    print("-"*82)
    from analyze_bench import TIER
    rows=[]
    for m,gm in d.groupby("model"):
        gm=gm.set_index("annotation_id").reindex(g["annotation_id"])
        helm=to01(gm["pred"].to_numpy()); head=g["head"].to_numpy(float)
        b,z,n=est(helm,head); orr=np.exp(b) if np.isfinite(b) else np.nan
        tier=TIER.get(m,("?",0))[0]
        bias=orr-orG if np.isfinite(orr) else np.nan
        rows.append((m.split("/")[-1],tier,orr,z,n,bias))
    for name,tier,orr,z,n,bias in sorted(rows,key=lambda r:(np.isnan(r[2]),abs(r[5]) if np.isfinite(r[5]) else 9)):
        flag=" <-- fabricates" if abs(bias)>0.1 and np.isfinite(bias) else ""
        print(f"{name:<34}{tier:<11}{orr:>7.3f}{z:>7.1f}{n:>8}{bias:>+14.3f}{flag}")
    print("-"*82)
    print(f"gold OR={orG:.3f}. Models near it reproduce the truth; large |bias| = the "
          f"cheap-model\n fabrication distorts the safety estimate (the abstention cliff's downstream cost).")

if __name__=="__main__":
    main()
