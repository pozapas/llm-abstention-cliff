"""llm_sweep.py -- two referee-demanded follow-ups, sharing llm_benchmark's prompt and parser.

(1) LOW-END GENERATION-MATCHED SWEEP. The main panel confounds size with generation: its only
    evidence for "capability, not scale" is a 9B current-generation model beating a 12B older one,
    which crosses family, generation, and size at once. This sweep dissociates them by pairing
    models of the SAME size from DIFFERENT generations, and by densely sampling 3B-27B, the region
    where the main panel is empty and where the "cliff" may really be a gradient.

    The decisive pairs:
      3B   ministral-3b-2512 (current)  vs  llama-3.2-3b   (2024, CLIFF)  [already run]
      8B   qwen3-8b / ministral-8b / granite-4.1-8b (current) vs llama-3.1-8b, qwen-2.5-7b (2024)
      12B  gemma-3-12b-it (current)     vs  mistral-nemo   (2024, CLIFF)  [already run]  <-- key
      27B  gemma-2-27b-it (2024)        vs  qwen3.5-27b    (current)      [already run]

(2) TEST-RETEST. Two extra passes over the three cliff models. Temperature 0 does not guarantee
    determinism, especially for MoE-routed endpoints, and burford2024 reported test-retest
    kappa = 0.91 on this very task, which we cite as motivation and never checked ourselves.

Writes results/llm_bench/sweep.csv and retest.csv. Does NOT touch raw.csv. Resumable.
"""
from __future__ import annotations
import sys, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
import pandas as pd

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bm", _HERE / "llm_benchmark.py")
bm = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm)
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

# (model_id, size_B, generation)  generation is the axis the main panel confounds with size
SWEEP = [
    ("mistralai/ministral-3b-2512",              3,  "current"),
    ("google/gemma-3-4b-it",                     4,  "current"),
    ("qwen/qwen-2.5-7b-instruct",                7,  "older"),
    ("meta-llama/llama-3.1-8b-instruct",         8,  "older"),
    ("qwen/qwen3-8b",                            8,  "current"),
    ("mistralai/ministral-8b-2512",              8,  "current"),
    ("ibm-granite/granite-4.1-8b",               8,  "current"),
    ("google/gemma-3-12b-it",                   12,  "current"),   # size-matched to mistral-nemo
    ("qwen/qwen3-14b",                          14,  "current"),
    ("mistralai/ministral-14b-2512",            14,  "current"),
    ("mistralai/mistral-small-24b-instruct-2501", 24, "current"),
    ("google/gemma-2-27b-it",                   27,  "older"),     # old generation, but large
]

RETEST = ["mistralai/mistral-nemo",
          "meta-llama/llama-3.2-1b-instruct",
          "meta-llama/llama-3.2-3b-instruct"]

_lock = threading.Lock()


def load_gold() -> pd.DataFrame:
    df = pd.read_csv(bm.GOLD)
    m = {"helmet_worn": "worn", "helmet_not_worn": "not_worn", "helmet_unreported": "not_stated"}
    df = df[df["gold_helmet_label"].isin(m)].copy()
    df["g"] = df["gold_helmet_label"].map(m)
    df["head"] = (df["head_face_flag"] == 1).astype(int)
    df["sev"] = pd.to_numeric(df.get("severe_binary"), errors="coerce").fillna(0).astype(int)
    return df[["annotation_id", "Narrative_1", "g", "head", "sev"]].dropna(
        subset=["Narrative_1"]).reset_index(drop=True)


def run(tasks, out_path, cols, make_rec):
    if out_path.exists():
        done = {tuple(r) for r in pd.read_csv(out_path)[cols[:2]].itertuples(index=False)}
        print(f"resume: {len(done)} rows already in {out_path.name}")
    else:
        pd.DataFrame(columns=cols).to_csv(out_path, index=False)
        done = set()
    todo = [t for t in tasks if (t[0], t[2].annotation_id) not in done]
    print(f"pending calls: {len(todo)}")
    n = [0]

    def work(t):
        mid, meta, row = t
        res = bm.call(mid, str(row.Narrative_1))
        rec = make_rec(mid, meta, row, res)
        with _lock:
            pd.DataFrame([rec]).to_csv(out_path, mode="a", header=False, index=False)
            n[0] += 1
            if n[0] % 250 == 0:
                print(f"  {n[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=10) as ex:
        list(ex.map(work, todo))


def main():
    df = load_gold()
    print(f"gold n={len(df)}")

    which = sys.argv[1] if len(sys.argv) > 1 else "both"

    if which in ("sweep", "both"):
        print("\n=== LOW-END GENERATION-MATCHED SWEEP ===")
        cols = ["model", "annotation_id", "params_B", "generation", "gold", "head", "sev",
                "pred", "confidence", "latency", "ptok", "ctok", "error"]
        tasks = [(mid, (b, gen), row) for (mid, b, gen) in SWEEP for row in df.itertuples()]
        run(tasks, bm.OUT / "sweep.csv", cols,
            lambda mid, meta, row, res: dict(model=mid, annotation_id=row.annotation_id,
                                             params_B=meta[0], generation=meta[1],
                                             gold=row.g, head=row.head, sev=row.sev, **res))

    if which in ("retest", "both"):
        print("\n=== TEST-RETEST (2 extra passes over the cliff models) ===")
        cols = ["model", "annotation_id", "run", "gold", "head", "sev",
                "pred", "confidence", "latency", "ptok", "ctok", "error"]
        tasks = [(mid, (r,), row) for mid in RETEST for r in (2, 3) for row in df.itertuples()]
        # resume key must include run index, so dedupe on (model, annotation_id, run)
        p = bm.OUT / "retest.csv"
        if p.exists():
            prev = pd.read_csv(p)
            done = {(r.model, r.annotation_id, r.run) for r in prev.itertuples()}
            tasks = [t for t in tasks if (t[0], t[2].annotation_id, t[1][0]) not in done]
            print(f"resume: {len(prev)} rows present")
        else:
            pd.DataFrame(columns=cols).to_csv(p, index=False)
        print(f"pending calls: {len(tasks)}")
        n = [0]

        def work(t):
            mid, meta, row = t
            res = bm.call(mid, str(row.Narrative_1))
            rec = dict(model=mid, annotation_id=row.annotation_id, run=meta[0],
                       gold=row.g, head=row.head, sev=row.sev, **res)
            with _lock:
                pd.DataFrame([rec]).to_csv(p, mode="a", header=False, index=False)
                n[0] += 1
                if n[0] % 250 == 0:
                    print(f"  {n[0]}/{len(tasks)}", flush=True)

        with ThreadPoolExecutor(max_workers=10) as ex:
            list(ex.map(work, tasks))

    print("\nSWEEP COMPLETE")


if __name__ == "__main__":
    main()
