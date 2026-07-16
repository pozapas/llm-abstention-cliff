"""
llm_benchmark.py — full multi-LLM extraction benchmark over the gold set.
Panel spans 4 scientific axes (size ladders / frontier / reasoning / tiny) so we can
estimate alpha_D (outcome-dependent LLM error) vs capability.

Robust: retry+backoff, reasoning-model handling (high max_tokens), temperature fallback,
concurrency, incremental caching (resumable). Writes results/llm_bench/raw.csv.
"""
from __future__ import annotations
import sys, json, time, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, numpy as np
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

# Paths are resolved relative to this file, not to the shell's cwd, and the project root is
# found by walking up. The originals hardcoded a D:\ OneDrive path and read '.env' from the
# cwd, so the harness only ran from one directory on one machine.
_HERE = Path(__file__).resolve().parent          # .../Paper2_LLM_Abstention_Cliff/code
_PAPER = _HERE.parent                            # .../Paper2_LLM_Abstention_Cliff
_ROOT = _PAPER.parent                            # .../NEISS Bicycle

def _read_key():
    for cand in (_HERE/".env", _PAPER/".env", _ROOT/".env"):
        if cand.exists():
            for line in cand.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY"):
                    return line.split("=", 1)[1].strip()
    raise SystemExit("OPENROUTER_API_KEY not found in code/.env, paper/.env, or root/.env")

KEY=_read_key()
GOLD=str(_ROOT/"Radha"/"Data"/"annotation"/"results"/"helmet_annotation_gold_final_adjudicated.csv")
OUT=_PAPER/"results"/"llm_bench"; OUT.mkdir(parents=True, exist_ok=True); RAW=OUT/"raw.csv"

PANEL=[  # (model_id, axis)
 ("qwen/qwen3.5-9b","ladder_qwen"),("qwen/qwen3.5-27b","ladder_qwen"),
 ("qwen/qwen3.5-122b-a10b","ladder_qwen"),("qwen/qwen3.5-397b-a17b","ladder_qwen"),
 ("openai/gpt-5.4-nano","ladder_gpt"),("openai/gpt-5.4-mini","ladder_gpt"),("openai/gpt-5.4","ladder_gpt"),
 ("meta-llama/llama-3.2-3b-instruct","ladder_llama"),("meta-llama/llama-3.3-70b-instruct","ladder_llama"),
 ("meta-llama/llama-4-maverick","ladder_llama"),
 ("anthropic/claude-opus-4.8","frontier"),("google/gemini-3.1-pro-preview","frontier"),
 ("deepseek/deepseek-v4-pro","frontier"),("z-ai/glm-5.2","frontier"),("x-ai/grok-4.3","frontier"),
 ("qwen/qwen3-235b-a22b-2507","reason_pair_instruct"),
 ("qwen/qwen3-235b-a22b-thinking-2507","reason_pair_thinking"),("openai/o4-mini","reasoning"),
 ("meta-llama/llama-3.2-1b-instruct","tiny"),("mistralai/mistral-nemo","tiny"),("openai/gpt-oss-20b","tiny"),
]

SYS=('You extract bicycle-helmet status from an emergency-department injury narrative. '
     'Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. '
     'Use "not_stated" when the narrative does not indicate helmet use either way. Do NOT guess from injury type.')

_lock=threading.Lock()

def _post(model, narrative, use_temp=True, timeout=90):
    msg=[{"role":"system","content":SYS},{"role":"user","content":"Narrative: "+narrative}]
    payload={"model":model,"messages":msg,"max_tokens":2000}
    if use_temp: payload["temperature"]=0
    body=json.dumps(payload).encode()
    req=urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",data=body,
        headers={"Authorization":"Bearer "+KEY,"Content-Type":"application/json"})
    t0=time.time(); r=json.load(urllib.request.urlopen(req,timeout=timeout)); dt=time.time()-t0
    ch=r["choices"][0]["message"]; txt=ch.get("content") or ""
    u=r.get("usage",{})
    return txt, dt, u.get("prompt_tokens",0), u.get("completion_tokens",0)

def call(model, narrative):
    last=""
    for attempt in range(4):
        try:
            txt,dt,ti,to=_post(model,narrative,use_temp=(attempt==0))
            lab="parse_error"
            if txt:
                try: s=txt[txt.index("{"):txt.rindex("}")+1]; j=json.loads(s); lab=j.get("helmet_status","parse_error"); conf=j.get("confidence",np.nan)
                except Exception:
                    conf=np.nan
                    for k in ("not_stated","not_worn","worn"):
                        if k in txt.lower(): lab=k; break
            else: conf=np.nan
            return dict(pred=lab,confidence=conf,latency=dt,ptok=ti,ctok=to,error="")
        except urllib.error.HTTPError as e:
            last=f"HTTP{e.code}"; time.sleep(2*(attempt+1))
        except Exception as e:
            last=str(e)[:60]; time.sleep(2*(attempt+1))
    return dict(pred="api_error",confidence=np.nan,latency=np.nan,ptok=0,ctok=0,error=last)

def main():
    df=pd.read_csv(GOLD)
    gcol="gold_helmet_label"
    m={"helmet_worn":"worn","helmet_not_worn":"not_worn","helmet_unreported":"not_stated"}
    df=df[df[gcol].isin(m)].copy(); df["g"]=df[gcol].map(m)
    df["head"]=(df["head_face_flag"]==1).astype(int)
    df["sev"]=pd.to_numeric(df.get("severe_binary"),errors="coerce").fillna(0).astype(int)
    cols=["annotation_id","Narrative_1","g","head","sev"]
    df=df[cols].dropna(subset=["Narrative_1"]).reset_index(drop=True)
    print(f"gold n={len(df)} | classes={dict(df['g'].value_counts())} | models={len(PANEL)}")

    done=set()
    if RAW.exists():
        d0=pd.read_csv(RAW); done={(r.model,r.annotation_id) for r in d0.itertuples()}
        print(f"resume: {len(done)} already done")
    else:
        pd.DataFrame(columns=["model","axis","annotation_id","gold","head","sev","pred","confidence","latency","ptok","ctok","error"]).to_csv(RAW,index=False)

    tasks=[(mid,ax,row) for (mid,ax) in PANEL for row in df.itertuples() if (mid,row.annotation_id) not in done]
    print(f"pending calls: {len(tasks)}")
    n_done=[0]
    def work(t):
        mid,ax,row=t; res=call(mid,str(row.Narrative_1))
        rec=dict(model=mid,axis=ax,annotation_id=row.annotation_id,gold=row.g,head=row.head,sev=row.sev,**res)
        with _lock:
            pd.DataFrame([rec]).to_csv(RAW,mode="a",header=False,index=False)
            n_done[0]+=1
            if n_done[0]%200==0: print(f"  {n_done[0]}/{len(tasks)} done",flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        list(ex.map(work,tasks))
    print("BENCHMARK COMPLETE — raw at",RAW)

if __name__=="__main__":
    main()
