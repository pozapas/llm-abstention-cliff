"""Synthetic check of analyze_w3.py (no real December log is read).

Writes fake logs with planted effects to a temporary folder, runs the analysis with B = 400, and checks
that the decision rules recover the planted truth:
  model X ("mistralai/mistral-nemo"): asserts on silent records at 0.15 + 0.45 * D; masking (M1) removes
      the D dependence, the placebo (M1p) keeps it -> M1 "removes", attributable True; M2 head/face > limb.
  model Y ("meta-llama/llama-3.1-8b-instruct"): asserts at 0.05 regardless of D, in every arm
      -> M1 "does not remove", prompt arms stable, M2 contrast interval covers 0.
Run from the project root: python R1/analysis/test_analyze_w3.py
"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable
X, Y = "mistralai/mistral-nemo", "meta-llama/llama-3.1-8b-instruct"


def write(logdir, arm, model, ids, labels):
    n = len(ids)
    d = pd.DataFrame(dict(run_id="SYN", arm=arm, model_id_sent=model, model_id_returned=model,
                          provider_name="Syn", quantization="bf16", generation_id="g", item_id=ids,
                          prompt_id=arm, prompt_sha256="x", temperature_sent="0", seed_sent="1",
                          max_tokens="2000", attempt_index="0", http_status="200",
                          utc_time="2026-12-09T00:00:00Z", latency_s="1", prompt_tokens="1",
                          completion_tokens="1", raw_response="{}", parsed_label=labels, parse_rule="json",
                          cost_usd="0"))
    d.to_csv(Path(logdir) / f"{arm}__{model.replace('/', '_')}.csv", index=False)


def main():
    rng = np.random.default_rng(1)
    g = pd.read_csv(ROOT / "release/data/helmet_gold_1500.csv", keep_default_na=False)
    g = g[g.gold_helmet_label.isin(["helmet_worn", "helmet_not_worn", "helmet_unreported"])]
    gold = g.gold_helmet_label.map({"helmet_worn": "worn", "helmet_not_worn": "not_worn",
                                    "helmet_unreported": "not_stated"}).to_numpy(object)
    D = g.head_face_flag.astype(int).to_numpy(); ids = g.annotation_id.to_numpy()
    sil = gold == "not_stated"
    sil_ids = ids[sil]; Ds = D[sil]
    m2 = pd.read_csv(ROOT / "R1/runs/m2/m2_items.csv")
    U = pd.read_csv(ROOT / "release/data/helmet_gold_1500.csv", keep_default_na=False)
    U = U[U.gold_helmet_label == "uncertain"].annotation_id.to_numpy()
    tmp = Path(tempfile.mkdtemp(prefix="w3syn_")); logs = tmp / "logs"; logs.mkdir()

    def scored(p_assert):
        lab = gold.copy()
        a = rng.random(len(gold)) < p_assert
        lab[sil & a] = np.where(rng.random((sil & a).sum()) < 0.5, "not_worn", "worn")
        return lab

    def silent_labels(p):
        a = rng.random(len(p)) < p
        return np.where(a, "not_worn", "not_stated")

    # A0 is fixed per model; M1/M1p built per narrative from A0 so the change is controlled
    for model, f in ((X, lambda d: 0.15 + 0.45 * d), (Y, lambda d: 0.05 + 0 * d)):
        a0 = scored(f(D))
        for arm in ("A0", "A0r", "A1", "A2", "A3", "A4"):
            write(logs, arm, model, ids, a0 if arm in ("A0", "A0r") else scored(f(D)))
        if model == X:
            m1 = silent_labels(np.full(len(sil_ids), 0.30))           # D dependence removed
            m1p = silent_labels(0.15 + 0.45 * Ds)                    # D dependence kept
        else:
            m1 = silent_labels(np.full(len(sil_ids), 0.05)); m1p = silent_labels(np.full(len(sil_ids), 0.05))
        write(logs, "M1", model, sil_ids, m1); write(logs, "M1p", model, sil_ids, m1p)
        pm2 = np.where(m2.region.isin(["head", "face"]), 0.6, 0.2) if model == X else np.full(len(m2), 0.05)
        write(logs, "M2", model, m2.item_id.to_numpy(), silent_labels(pm2))
        write(logs, "U", model, U, np.array(["not_stated"] * len(U), dtype=object))
    out = tmp / "out"
    subprocess.run([PY, str(ROOT / "R1/analysis/analyze_w3.py"), "--logs-dir", str(logs), "--out-dir", str(out),
                    "--b", "400"], check=True, cwd=ROOT)
    mk = pd.read_csv(out / "w3_masking.csv").set_index(["model", "population"])
    px, py = mk.loc[(X, "primary_1033")], mk.loc[(Y, "primary_1033")]
    checks = {
        "X M1 removes": px.M1_rule == "removes",
        "X M1p does not remove": px.M1p_rule == "does not remove",
        "X attributable": bool(px.attributable),
        "X perm p small": px.M1_perm_p < 0.01,
        "Y M1 does not remove": py.M1_rule == "does not remove",
        "Y not attributable": not bool(py.attributable),
        "Holm family has 3 not run": open(out / "w3_numbers.json").read().count("\"not run\"") == 3,
    }
    pr = pd.read_csv(out / "w3_prompt_arms.csv")
    checks["Y prompts stable"] = bool(pr[pr.model == Y].stable.all())
    m2r = pd.read_csv(out / "w3_m2.csv").set_index("model")
    checks["X M2 contrast > 0"] = m2r.loc[X].contrast_lo > 0
    checks["Y M2 covers 0"] = m2r.loc[Y].contrast_lo <= 0 <= m2r.loc[Y].contrast_hi
    ag = pd.read_csv(out / "w3_a0_agreement.csv").set_index("model")
    checks["A0r agree = 1"] = (ag.a0r_agree == 1).all()
    comp = pd.read_csv(out / "w3_completeness.csv")
    checks["completeness all done"] = (comp.done == comp.sent).all()
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print("output", out)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
