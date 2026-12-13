"""Holm adjustment of M1 and M2 over the pre-specified four-model family, with the local model id mapped.

analyze_w3.py (frozen, sha256 100396458...) lists the family as mistral-nemo, llama-3.2-3b, gemma-3-4b and
`meta-llama/llama-3.2-1b-instruct`. The local run logs `model_id_sent = meta-llama/Llama-3.2-1B-Instruct`
(the Hugging Face id), so the frozen script entered that model with p = 1 (amendment 2, "not run") although its
result exists. This script reads the frozen outputs, maps the id, and applies the same `holm` function of
analyze_w3.py. It changes no p-value, only the family membership the spec already fixes.

Usage: python R1/analysis/w3_holm_family.py   Output: R1/analysis/out/w3/w3_holm_family.csv
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_w3 import CONFIRM, holm  # noqa: E402

LOCAL = {"meta-llama/Llama-3.2-1B-Instruct": "meta-llama/llama-3.2-1b-instruct"}
out = HERE / "out/w3"
m = pd.read_csv(out / "w3_masking.csv"); m2 = pd.read_csv(out / "w3_m2.csv")
m["model"] = m.model.replace(LOCAL); m2["model"] = m2.model.replace(LOCAL)
rows = []
for pop in ["primary_1033", "all_1058", "cuefree"]:
    s = m[(m.population == pop) & m.model.isin(CONFIRM)].set_index("model").M1_perm_p.to_dict()
    adj = holm(s)
    rows += [dict(arm="M1", population=pop, model=k, p=s[k], p_holm=adj[k]) for k in CONFIRM]
s = m2[m2.model.isin(CONFIRM)].set_index("model").perm_p.to_dict(); adj = holm(s)
rows += [dict(arm="M2", population="m2_items", model=k, p=s[k], p_holm=adj[k]) for k in CONFIRM]
df = pd.DataFrame(rows); df.to_csv(out / "w3_holm_family.csv", index=False); print(df.to_string(index=False))
