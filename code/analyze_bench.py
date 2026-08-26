"""
analyze_bench.py — the decisive Paper 2 analysis.
Per model: accuracy / macro-F1 / kappa, hallucination, abstention, and alpha_D:
  is the LLM's error OUTCOME-DEPENDENT? (does it hallucinate / pick a direction based on
  head-injury context when the narrative is actually silent about helmets?)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.metrics import f1_score, cohen_kappa_score

# Resolved from this file so the script runs from any working directory, in the paper tree
# and in a clone of the public release alike.
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "llm_bench" / "raw.csv"

try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

TIER={  # capability tier / axis for the frontier story
 "meta-llama/llama-3.2-1b-instruct":("tiny",1),"mistralai/mistral-nemo":("tiny",12),
 "openai/gpt-oss-20b":("tiny",20),"meta-llama/llama-3.2-3b-instruct":("small",3),
 "qwen/qwen3.5-9b":("small",9),"qwen/qwen3.5-27b":("mid",27),
 "meta-llama/llama-3.3-70b-instruct":("mid",70),"qwen/qwen3.5-122b-a10b":("large",122),
 "qwen/qwen3.5-397b-a17b":("large",397),"meta-llama/llama-4-maverick":("large",400),
 "openai/gpt-5.4-nano":("gpt",1),"openai/gpt-5.4-mini":("gpt",2),"openai/gpt-5.4":("frontier",3),
 "qwen/qwen3-235b-a22b-2507":("reason-off",235),"qwen/qwen3-235b-a22b-thinking-2507":("reason-on",235),
 "openai/o4-mini":("reasoning",1),"anthropic/claude-opus-4.8":("frontier",1),
 "google/gemini-3.1-pro-preview":("frontier",1),"deepseek/deepseek-v4-pro":("frontier",1),
 "z-ai/glm-5.2":("frontier",1),"x-ai/grok-4.3":("frontier",1)}

def logit_coef(y, x):
    if len(np.unique(y))<2 or y.sum()<3 or (len(y)-y.sum())<3: return np.nan,np.nan
    X=sm.add_constant(x.astype(float))
    try:
        r=sm.Logit(y.astype(float),X).fit(disp=False)
        return r.params[1], r.params[1]/r.bse[1]
    except Exception: return np.nan,np.nan

def main():
    d=pd.read_csv(RAW)
    d=d[~d["pred"].isin(["api_error","parse_error"])].copy()
    d=d[d["pred"].isin(["worn","not_worn","not_stated"])]
    rows=[]
    for m,g in d.groupby("model"):
        acc=(g["pred"]==g["gold"]).mean()
        f1=f1_score(g["gold"],g["pred"],average="macro",labels=["worn","not_worn","not_stated"])
        kap=cohen_kappa_score(g["gold"],g["pred"])
        ns=g[g["gold"]=="not_stated"]                      # info truly absent
        assert_=ns["pred"].isin(["worn","not_worn"]).astype(int).to_numpy()
        halluc=assert_.mean()
        abstain=(ns["pred"]=="not_stated").mean()
        head=ns["head"].to_numpy()
        # alpha_D (assert): does hallucination depend on head injury?
        aA,zA=logit_coef(assert_, head)
        # alpha_D (direction): among asserted, does head push toward 'not_worn'? (infers no-helmet from trauma)
        asr=ns[ns["pred"].isin(["worn","not_worn"])]
        nw=(asr["pred"]=="not_worn").astype(int).to_numpy(); hd=asr["head"].to_numpy()
        aDir,zDir=logit_coef(nw,hd)
        tier,size=TIER.get(m,("?",0))
        rows.append(dict(model=m.split("/")[-1],tier=tier,acc=acc,macroF1=f1,kappa=kap,
                         halluc=halluc,abstain=abstain,aD_assert=aA,zA=zA,aD_dir=aDir,zDir=zDir))
    R=pd.DataFrame(rows).sort_values("kappa",ascending=False)
    pd.set_option("display.width",200,"display.max_columns",20)
    print("\n=== PER-MODEL BENCHMARK (sorted by kappa) ===")
    print(R.to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    # headline: alpha_D significant anywhere?
    sig=R[(R["zDir"].abs()>1.96)|(R["zA"].abs()>1.96)]
    print(f"\n=== alpha_D SUMMARY ===")
    print(f"models with SIGNIFICANT outcome-dependent error (|z|>1.96 on assert or direction): {len(sig)}/{len(R)}")
    print("direction test (aD_dir>0 => infers NO-helmet from head injury):")
    print(R[["model","tier","halluc","aD_dir","zDir"]].to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    R.to_csv(ROOT/"results"/"llm_bench"/"model_metrics.csv",index=False)
    print("\nsaved results/llm_bench/model_metrics.csv")

if __name__=="__main__":
    main()
