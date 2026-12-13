"""llama-3.2-1b (local run) under both readings of its repeated `helmet_status` key (supplement table).

Not part of the frozen analysis. Uses the parse helpers of w3_dupkey_audit.py: the frozen rule keeps the
last value of a repeated key (json.loads); the first-value reading replaces the label only where the
repeated values conflict. Per arm: items, conflicting repeats, assertions (worn or not_worn) on the
1,058 silent records (A0 to A4, M1, M1p), on the 600 synthetic M2 items by injury region, and the
not_stated count on the 36 uncertain records (U).

Usage: python R1/analysis/w3_1b_readings.py
Output: R1/analysis/out/w3/w3_1b_readings.csv
"""
from pathlib import Path

import pandas as pd

from w3_dupkey_audit import ASSERT, LOCAL, ROOT, load_silent, norm, status_values

LOGS = ROOT / "R1/runs/logs"
OUT = Path(__file__).resolve().parent / "out/w3"
REGS = ["head", "face", "upper_limb", "lower_limb"]


def main():
    silent = load_silent()
    m2 = pd.read_csv(ROOT / "R1/runs/m2/m2_items.csv").set_index("item_id")
    rows = []
    for f in sorted(LOGS.glob("*__meta-llama_Llama-3.2-1B-Instruct.csv")):
        arm = f.name.split("__")[0]
        if arm == "DRY":
            continue
        x = pd.read_csv(f, dtype=str, keep_default_na=False)
        assert x.model_id_sent.iloc[0] == LOCAL
        fin = x[x.parsed_label != ""].groupby("item_id", sort=False).tail(1).set_index("item_id")
        vals = fin.raw_response.map(status_values)
        conflict = vals.map(lambda v: v is not None and len(v) > 1 and len(set(map(str, v))) > 1)
        last = fin.parsed_label.map(norm)
        first = fin.parsed_label.copy()
        first[conflict] = vals[conflict].map(lambda v: v[0])
        first = first.map(norm)
        for reading, lab in (("last", last), ("first", first)):
            rec = dict(arm=arm, reading=reading, items=len(fin), conflicting=int(conflict.sum()),
                       worn=int((lab == "worn").sum()), not_worn=int((lab == "not_worn").sum()),
                       not_stated=int((lab == "not_stated").sum()), failure=int((lab == "failure").sum()))
            if arm == "M2":
                d = m2.join(lab.rename("label"), how="left")
                d["a"] = d.label.isin(ASSERT)
                rec["assert_n"] = int(d.a.sum())
                for r in REGS:
                    rec[f"rate_{r}"] = round(100 * d.loc[d.region == r, "a"].mean(), 1)
            elif arm != "U":
                sil = lab[lab.index.isin(silent)]
                rec["silent_n"] = len(sil)
                rec["assert_n"] = int(sil.isin(ASSERT).sum())
                rec["silent_rate"] = round(100 * rec["assert_n"] / len(sil), 1)
            rows.append(rec)
    df = pd.DataFrame(rows)
    order = ["A0", "A0r", "A1", "A2", "A3", "A4", "M1", "M1p", "M2", "U"]
    df["o"] = df.arm.map(order.index)
    df = df.sort_values(["o", "reading"], ascending=[True, False]).drop(columns="o")
    df.to_csv(OUT / "w3_1b_readings.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
