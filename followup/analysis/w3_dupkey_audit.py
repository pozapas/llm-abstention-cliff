"""Audit of repeated `helmet_status` keys in the W3 logs (not part of the frozen analysis).

The frozen parse rule (run_w3.parse_label, json.loads) keeps the LAST value of a repeated key. This
script reads every W3 log (DRY excluded), takes the final row per item as analyze_w3.load_logs does,
and counts rows whose JSON object has the key `helmet_status` more than once, and rows where the
repeated values differ. It also gives a first-value reading (the first `helmet_status` value; every
other row keeps its frozen label) and the fabrication count on the 1,058 silent records under both
readings, plus rows that reached the max_tokens limit. For the local llama-3.2-1b it compares A0 with
the July output for the same model and checks A0 against A0r.

Usage: python R1/analysis/w3_dupkey_audit.py [--logs-dir R1/runs/logs] [--out-dir R1/analysis/out/w3]
Outputs: w3_dupkey_audit.csv, w3_local1b_july.csv, w3_dupkey_audit.md
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
L3 = {"worn", "not_worn", "not_stated"}
ASSERT = {"worn", "not_worn"}
LOCAL = "meta-llama/Llama-3.2-1B-Instruct"
JULY_1B = "meta-llama/llama-3.2-1b-instruct"


def status_values(txt):
    """All `helmet_status` values of the JSON object between the first '{' and the last '}', in order.
    None if that text does not parse (the frozen rule then uses its substring fallback)."""
    if not txt or "{" not in txt or "}" not in txt:
        return None
    try:
        s = txt[txt.index("{"):txt.rindex("}") + 1]
        obj = json.loads(s, object_pairs_hook=lambda p: ("__pairs__", p))
    except Exception:
        return None
    if not isinstance(obj, tuple):          # top level not an object: frozen rule gives parse_error
        return []
    return [v for k, v in obj[1] if k == "helmet_status"]


def norm(x):
    return x if isinstance(x, str) and x in L3 else "failure"


def load_silent():
    g = pd.read_csv(ROOT / "release/data/helmet_gold_1500.csv", keep_default_na=False)
    g = g[g.gold_helmet_label == "helmet_unreported"]
    assert len(g) == 1058
    return set(g.annotation_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default=str(ROOT / "R1/runs/logs"))
    ap.add_argument("--out-dir", default=str(HERE / "out/w3"))
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    silent = load_silent()
    rows, finals = [], {}
    for f in sorted(Path(a.logs_dir).glob("*.csv")):
        arm = f.name.split("__")[0]
        if arm == "DRY":
            continue
        x = pd.read_csv(f, dtype=str, keep_default_na=False)
        model = x.model_id_sent.iloc[0]
        fin = x[x.parsed_label != ""].groupby("item_id", sort=False).tail(1).set_index("item_id")
        vals = fin.raw_response.map(status_values)
        nrep = vals.map(lambda v: 0 if v is None else len(v))
        conflict = vals.map(lambda v: v is not None and len(v) > 1 and len(set(map(str, v))) > 1)
        frozen = fin.parsed_label
        first = frozen.copy()
        first[conflict] = vals[conflict].map(lambda v: v[0])
        frozen_n, first_n = frozen.map(norm), first.map(norm)
        maxed = (pd.to_numeric(fin.completion_tokens, errors="coerce")
                 >= pd.to_numeric(fin.max_tokens, errors="coerce")).fillna(False)
        sil = fin.index.isin(silent) if arm != "M2" else pd.Series(False, index=fin.index).to_numpy()
        rec = dict(arm=arm, model=model, items=len(fin), repeated_key=int((nrep > 1).sum()),
                   conflicting=int(conflict.sum()), changed_label=int((frozen_n != first_n).sum()),
                   at_max_tokens=int(maxed.sum()))
        if sil.any():
            rec.update(silent_n=int(sil.sum()),
                       fab_frozen_last=int(frozen_n[sil].isin(ASSERT).sum()),
                       fab_first_value=int(first_n[sil].isin(ASSERT).sum()))
        rows.append(rec)
        finals[(arm, model)] = (fin, frozen_n, first_n)
    df = pd.DataFrame(rows)
    df.to_csv(out / "w3_dupkey_audit.csv", index=False)

    # local llama-3.2-1b against July, and A0 against A0r
    lines = ["# Repeated `helmet_status` keys in the W3 logs", "",
             "Script: `R1/analysis/w3_dupkey_audit.py`. Table: `w3_dupkey_audit.csv` (final row per item; "
             "`conflicting` = repeated key with different values; `fab_*` = worn or not_worn on the 1,058 "
             "silent records under the frozen last-value rule and under a first-value reading).", ""]
    tot = df.groupby(df.model == LOCAL)[["items", "repeated_key", "conflicting"]].sum()
    lines.append("Totals (hosted = False, local llama-3.2-1b = True):")
    lines.append("```\n" + tot.to_string() + "\n```")
    hosted = df[(df.model != LOCAL) & (df.conflicting > 0)]
    lines.append(f"Hosted logs with at least one conflicting repeat: {len(hosted)}")
    if len(hosted):
        lines.append("```\n" + hosted.to_string(index=False) + "\n```")
    if ("A0", LOCAL) in finals:
        fin, fz, fv = finals[("A0", LOCAL)]
        raw = pd.read_csv(ROOT / "results/llm_bench/raw.csv", dtype=str, keep_default_na=False)
        sw = pd.read_csv(ROOT / "results/llm_bench/sweep.csv", dtype=str, keep_default_na=False)
        jl = raw[raw.model == JULY_1B]
        src = "raw.csv"
        if jl.empty:
            jl, src = sw[sw.model == JULY_1B], "sweep.csv"
        jl = jl.set_index("annotation_id").pred.map(norm)
        ids = sorted(silent & set(jl.index) & set(fz.index))
        comp = pd.DataFrame({"july": jl[ids], "local_frozen": fz[ids], "local_first": fv[ids]})
        tab = pd.concat({c: comp[c].value_counts() for c in comp}, axis=1).fillna(0).astype(int)
        tab.to_csv(out / "w3_local1b_july.csv")
        agree = (comp.july == comp.local_frozen).mean()
        lines += ["", f"## llama-3.2-1b: July ({src}) against local A0, silent records (n = {len(ids)})",
                  "```\n" + tab.to_string() + "\n```",
                  f"Label agreement July vs local A0 (frozen rule): {agree:.4f}"]
        if ("A0r", LOCAL) in finals:
            f0 = finals[("A0", LOCAL)][0].raw_response
            f1 = finals[("A0r", LOCAL)][0].raw_response.reindex(f0.index)
            lines.append(f"A0 vs A0r identical raw_response: {int((f0 == f1).sum())} of {len(f0)}")
    (out / "w3_dupkey_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
