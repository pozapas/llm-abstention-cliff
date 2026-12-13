"""Select the six A2 few-shot examples from Author A's HE-2 labels by the rule fixed before coding (plan Part WH,
RUN_SPEC section 4). No model call.

Run from the Paper2 root:  python R1/runs/harness/make_a2_examples.py
Inputs: R1/gold_audit/returned/he2_authorA_2026-12-09.csv (item_id, coder_id, label, note; coded_at removed by the
reader on purpose), R1/gold_audit/fewshot_items_blind.csv (candidate_id, narrative), and only the column
head_face_flag of R1/gold_audit/fewshot_key_DO_NOT_SHARE.csv (needed by the rule; nothing else is read or copied).
Rule: in candidate-id order, the first two coded worn, the first two coded not worn, the first coded unreported
with a head or face injury, and the first coded unreported with another injury; a candidate coded uncertain is
skipped. If a cell cannot be filled, the script stops (the plan then prescribes a redraw with the next seed).
Output: R1/runs/harness/a2_examples.csv (candidate_id, narrative, label) with label in worn | not_worn |
not_stated, sorted by candidate_id (the harness order), and a selection log a2_examples_selection.md.
"""
import hashlib
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[3]
GA = ROOT / "R1" / "gold_audit"
HERE = pathlib.Path(__file__).resolve().parent
LABEL = {"helmet_worn": "worn", "helmet_not_worn": "not_worn", "helmet_unreported": "not_stated"}

lab = pd.read_csv(GA / "returned" / "he2_authorA_2026-12-09.csv", dtype=str, keep_default_na=False)
assert list(lab.columns) in (["item_id", "coder_id", "label", "note"], ["item_id", "coder_id", "label", "note", "coded_at"]), list(lab.columns)
items = pd.read_csv(GA / "fewshot_items_blind.csv", dtype=str, keep_default_na=False)
flag = pd.read_csv(GA / "fewshot_key_DO_NOT_SHARE.csv", dtype=str, keep_default_na=False, usecols=["candidate_id", "head_face_flag"])
d = items.merge(lab[["item_id", "label"]], left_on="candidate_id", right_on="item_id", how="left").merge(flag, on="candidate_id", how="left")
d = d.sort_values("candidate_id").reset_index(drop=True)
assert len(d) == 30 and d.label.notna().all() and (d.label != "").all(), "HE-2 not complete"
print("HE-2 label counts:", d.label.value_counts().to_dict())

cells = [("worn", 2, lambda r: r.label == "helmet_worn"),
         ("not worn", 2, lambda r: r.label == "helmet_not_worn"),
         ("unreported, head or face", 1, lambda r: r.label == "helmet_unreported" and r.head_face_flag == "1"),
         ("unreported, other injury", 1, lambda r: r.label == "helmet_unreported" and r.head_face_flag == "0")]
chosen, log = [], []
for name, k, cond in cells:
    hit = [r for r in d.itertuples() if cond(r)][:k]
    if len(hit) < k:
        sys.exit(f"cell '{name}' cannot be filled ({len(hit)} of {k}); plan: redraw 30 candidates with the next seed")
    chosen += hit
    log.append(f"| {name} | {', '.join(r.candidate_id for r in hit)} |")
out = pd.DataFrame([{"candidate_id": r.candidate_id, "narrative": r.narrative, "label": LABEL[r.label]} for r in chosen]).sort_values("candidate_id")
p = HERE / "a2_examples.csv"
out.to_csv(p, index=False)
sha = hashlib.sha256(p.read_bytes()).hexdigest()
md = ["# A2 examples: selection", "", "Source: `R1/runs/harness/make_a2_examples.py` on `R1/gold_audit/returned/he2_authorA_2026-12-09.csv`.", "",
      "HE-2 label counts: " + ", ".join(f"{k} {v}" for k, v in d.label.value_counts().items()), "",
      "| Cell | Candidates (first in candidate-id order) |", "|---|---|"] + log + ["",
      f"`a2_examples.csv` sha256 {sha}; order in the prompt: candidate id."]
(HERE / "a2_examples_selection.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
