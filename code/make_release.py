"""make_release.py -- assemble the public release directory.

Decision (2026-07-15): GitHub as the primary home, archived to Zenodo for a citable DOI.
Rationale is in SUBMISSION_CHECKLIST.md. Hugging Face was considered and rejected as the
primary: the whole release is ~6 MB, so nothing needs the Hub's large-file handling, and the
audience for an Accident Analysis & Prevention paper looks for a repository, not a dataset
loader. A Hub mirror can be added later without moving anything.

PII: the source gold file carries `coder_name` with a research assistant's real name, and
`last_labeled_at` timestamps. Both are stripped here; coder identity is pseudonymized to
coder1/coder2, which is all any reader needs to reproduce the reliability figures. The three
note columns are empty in the source and are dropped. NEISS narratives and case numbers are
already public CPSC data and are released as-is.
"""
from __future__ import annotations
import shutil, hashlib
from pathlib import Path
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
REL = PAPER / "release"
GOLD = ROOT / "Radha" / "Data" / "annotation" / "results" / "helmet_annotation_gold_final_adjudicated.csv"

REPO = "pozapas/llm-abstention-cliff"

for sub in ("data", "results/llm_bench", "code"):
    (REL / sub).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- gold standard, de-identified
KEEP = ["annotation_id", "CPSC_Case_Number", "Year", "Age", "Sex_cat", "Race_cat",
        "Body_Part_cat", "Body_Part_2_cat", "Diagnosis_cat", "Disposition_cat",
        "severity_label", "severe_binary", "Location_cat", "Narrative_1",
        "Stratum", "PSU", "Weight", "head_face_flag", "annotation_stratum",
        "double_code_required", "coder1_label", "coder2_label",
        "adjudicated_helmet_label", "gold_helmet_label", "gold_helmet_label_source"]
DROP_PII = ["coder_name", "last_labeled_at", "coder1_note", "coder2_note", "adjudication_note"]

g = pd.read_csv(GOLD)
assert all(g[c].isna().all() for c in ("coder1_note", "coder2_note", "adjudication_note")), \
    "note columns are non-empty; review them by hand before release"
out = g[[c for c in KEEP if c in g.columns]].copy()
for c in DROP_PII:
    assert c not in out.columns, f"{c} must not reach the release"
out.to_csv(REL / "data" / "helmet_gold_1500.csv", index=False)
n_analytic = (out.gold_helmet_label != "uncertain").sum()
print(f"gold: {len(out)} rows released, {n_analytic} analytic (uncertain excluded); "
      f"PII columns stripped: {DROP_PII}")

# ---------------------------------------------------------------- prompt
(REL / "data" / "prompt_system.txt").write_text(
    'You extract bicycle-helmet status from an emergency-department injury narrative. '
    'Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", '
    '"confidence": 0.0-1.0}. Use "not_stated" when the narrative does not indicate helmet use '
    'either way. Do NOT guess from injury type.\n', encoding="utf-8")

# ---------------------------------------------------------------- benchmark outputs
for f in ("raw.csv", "sweep.csv", "retest.csv", "model_metrics.csv"):
    src = PAPER / "results" / "llm_bench" / f
    if src.exists():
        shutil.copy2(src, REL / "results" / "llm_bench" / f)
        print(f"results/{f}: {src.stat().st_size/1e6:.1f} MB")

# ---------------------------------------------------------------- code
CODE = ["llm_benchmark.py", "llm_sweep.py", "analyze_bench.py", "analyze_sweep.py",
        "paper2_downstream.py", "multcomp.py", "referee_checks.py", "audit.py",
        "descriptives.py", "fig_paper2.py", "make_release.py"]
for f in CODE:
    src = PAPER / "code" / f
    if src.exists():
        shutil.copy2(src, REL / "code" / f)
print(f"code: {len(list((REL/'code').glob('*.py')))} scripts")

# ---------------------------------------------------------------- manifest with checksums
# The manifest covers the released payload only. Walking REL wholesale also picks up .git
# and the repository metadata files, which is wrong now that this directory is a working
# clone rather than a scratch build directory.
rows = []
for sub in ("code", "data", "results"):
    for p in sorted((REL / sub).rglob("*")):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            rows.append(f"{h}  {p.relative_to(REL).as_posix():<44} {p.stat().st_size:>10,} B")
(REL / "MANIFEST.txt").write_text(
    "sha256 (first 16 hex)  path  size\n" + "\n".join(rows) + "\n", encoding="utf-8")
print(f"MANIFEST.txt: {len(rows)} files")
print("\nrelease built at", REL)
