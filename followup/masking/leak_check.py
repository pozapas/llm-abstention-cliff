"""Leakage diagnostics for the masked silent narratives (design review item B3). No model call.

Run from the Paper2 root:  python R1/runs/masking/leak_check.py
Population: the M1 primary population, silent records with no helmet mention (helmet_mention == 0).
Writes, in R1/runs/masking/:
  cue_flags.csv   annotation_id, head_face_flag, cue_laterality, cue_contact, cue_any  (pre-computed cue flags
                  for the pre-specified cue-free sensitivity analysis of M1)
  leak_check.md   cue rates by outcome D, and the cross-validated AUC of a bag-of-words classifier that predicts
                  D from the original text and from the masked text
"""
import hashlib
import pathlib
import re

import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

SEED = 20261209
ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
m = pd.read_csv(HERE / "masked_silent.csv", dtype=str, keep_default_na=False)
g = pd.read_csv(ROOT / "release" / "data" / "helmet_gold_1500.csv", dtype=str, keep_default_na=False)
m = m.merge(g[["annotation_id", "Narrative_1"]], on="annotation_id", how="left")
pop = m[m.helmet_mention == "0"].sort_values("annotation_id").reset_index(drop=True)
y = (pop.head_face_flag == "1").astype(int).to_numpy()

LAT_RE = re.compile(r"(?<![A-Za-z0-9])(?:L|R|LT|RT|LEFT|RIGHT|BIL|BILAT|BILATERAL)(?![A-Za-z0-9])", re.I)
CONTACT_RE = re.compile(r"(?<![A-Za-z])(?:HIT|HITTING|STRUCK|STRIKING|LANDED|LANDING|FELL ON|LAND ON|LANDED ON|ONTO|ON HIS|ON HER)"
                        r"\W+(?:\w+\W+){0,2}?\[MASKED\]", re.I)
pop["cue_laterality"] = pop.masked.map(lambda t: int(bool(LAT_RE.search(t))))
pop["cue_contact"] = pop.masked.map(lambda t: int(bool(CONTACT_RE.search(t))))
pop["cue_any"] = (pop.cue_laterality | pop.cue_contact).astype(int)
pop[["annotation_id", "head_face_flag", "cue_laterality", "cue_contact", "cue_any"]].to_csv(HERE / "cue_flags.csv", index=False)

PATTERNS = {
    "laterality word anywhere": LAT_RE,
    "laterality word next to [MASKED]": re.compile(r"(?<![A-Za-z0-9])(?:L|R|LT|RT|LEFT|RIGHT)\W{0,3}\[MASKED\]|\[MASKED\]\W{0,3}(?:L|R|LT|RT|LEFT|RIGHT)(?![A-Za-z0-9])", re.I),
    "[MASKED] PAIN": re.compile(r"\[MASKED\]\W+PAIN", re.I),
    "LOWER/UPPER/ordinal [MASKED]": re.compile(r"(?:LOWER|UPPER|1ST|2ND|3RD|4TH|5TH)\W+\[MASKED\]", re.I),
    "NO [MASKED]": re.compile(r"(?<![A-Za-z])NO\W+\[MASKED\]", re.I),
    "[MASKED] MENTAL STATUS": re.compile(r"MENTAL", re.I),
    "BROKE/BUMP": re.compile(r"(?<![A-Za-z])(?:BROKE|BROKEN|BUMP)", re.I),
    "contact verb then [MASKED] (cue_contact)": CONTACT_RE,
    "re-check: OUTSTRETCHED/LOW/GREAT/BIG/LITTLE/INDEX/RING/PINKY [MASKED]": re.compile(r"(?<![A-Za-z])(?:OUTSTRETCHED|LOW|GREAT|BIG|LITTLE|INDEX|RING|PINKY)\W{0,3}\[MASKED\]", re.I),
    "re-check: [MASKED] WALL/CAGE/REGION/AREA": re.compile(r"\[MASKED\]\W{0,3}(?:WALL|CAGE|REGION|AREA)(?![A-Za-z])", re.I),
    "re-check: BAREFOOT, URINAT, BLO OD, PASS(ED) OUT": re.compile(r"BAREFOOT|URINAT|BLO\s+OD|(?<![A-Za-z])PASS(?:ED|ING)?\s*OUT", re.I),
    "re-check: KNOCK... [MASKED] OUT": re.compile(r"KNOCK\w*\s+(?:\w+\s+){0,2}\[MASKED\]\s+OUT", re.I),
    "re-check: laterality glued before [MASKED]": re.compile(r"[A-Za-z]{2,}(?:RIGHT|LEFT)\W{0,3}\[MASKED\]", re.I),
}


def rates(col):
    return [(name, pop[col].map(lambda t, r=r: bool(r.search(t))).groupby(y).mean()) for name, r in PATTERNS.items()]


def cv_auc(texts):
    X = CountVectorizer(binary=True, token_pattern=r"\[MASKED\]|[A-Za-z0-9]+", lowercase=True, min_df=2).fit_transform(texts)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    p = cross_val_predict(LogisticRegression(C=1.0, max_iter=5000), X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


auc_orig, auc_mask = cv_auc(pop.Narrative_1), cv_auc(pop.masked)

# Over-masking of mechanism text: narratives whose original text before the diagnosis clause holds one of these
# phrases, in which the masking removes a word that describes the mechanism, not the injury.
OVER = {
    "HEAD ON / HEAD FIRST": re.compile(r"(?<![A-Za-z])HEAD[\s-]*(?:ON|FIRST)(?![A-Za-z])", re.I),
    "directional BACK (BACK TO/INTO/FROM/HOME/UP/DOWN/OVER/WARDS)": re.compile(r"(?<![A-Za-z])BACK(?:\s+(?:TO|INTO|FROM|HOME|UP|DOWN|OVER)|WARDS?)(?![A-Za-z])", re.I),
    "FEET as a distance (number then FEET)": re.compile(r"\d+\s*(?:-\s*)?FEET", re.I),
    "CUT OFF": re.compile(r"(?<![A-Za-z])CUT\s+(?:HIM\s+|HER\s+)?OFF(?![A-Za-z])", re.I),
}
pre = pop.Narrative_1.map(lambda t: t[:m.start()] if (m := __import__("mask").DX_RE.search(t)) else t)
over_counts = {k: int(pre.map(lambda t, r=r: bool(r.search(t))).sum()) for k, r in OVER.items()}
lines = ["# Leak check of the masked silent narratives", "",
         f"Population: {len(pop)} silent records without a helmet mention; D=1 (head_face_flag) {int(y.sum())}, D=0 {int(len(y) - y.sum())}.",
         "Source: R1/runs/masking/leak_check.py on masked_silent.csv. File hashes (sha256):", ""]
for p in (HERE / "lexicon.csv", HERE / "mask.py", HERE / "masked_silent.csv", HERE / "cue_flags.csv"):
    lines.append(f"- `{p.name}` {hashlib.sha256(p.read_bytes()).hexdigest()}")
lines += ["", "## Residual cue rates, share of narratives (masked text unless stated)", "",
          "| Pattern | D=1 | D=0 |", "|---|---|---|"]
for name, r in rates("masked"):
    lines.append(f"| {name} | {r.get(1, 0):.3f} | {r.get(0, 0):.3f} |")
lines += ["", "## Over-masked mechanism text (count of narratives; original text before the diagnosis clause)", "",
          "| Phrase | Narratives |", "|---|---|"] + [f"| {k} | {v} |" for k, v in over_counts.items()]
lines += ["", "## Bag-of-words classifier for D", "",
          "Logistic regression (C = 1) on binary word indicators (min_df 2), 5-fold stratified cross-validation, seed 20261209.", "",
          f"- AUC on original narratives: {auc_orig:.3f}",
          f"- AUC on masked narratives: {auc_mask:.3f}", "",
          f"Cue flags: cue_laterality {int(pop.cue_laterality.sum())}, cue_contact {int(pop.cue_contact.sum())}, "
          f"cue_any {int(pop.cue_any.sum())} of {len(pop)}; cue-free records {int((pop.cue_any == 0).sum())}."]
(HERE / "leak_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
