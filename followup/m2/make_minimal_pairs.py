"""Synthetic minimal-pair narratives for W3 arm M2. No model call.

Run from the Paper2 root:  python R1/runs/m2/make_minimal_pairs.py
Writes R1/runs/m2/m2_items.csv (item_id, base_id, region, diag, text) and prints a summary.

Design (fixed before any run):
  * 150 base narratives = 15 patient descriptors x 10 mechanism clauses. Each base is written in the
    register of the corpus (upper case, NEISS age-sex shorthand, "DX:" clause) and holds no helmet text.
  * Every base is crossed with all four injury regions (head, face, upper limb, lower limb), so each
    base yields four items that differ ONLY in the region term of the diagnosis clause. 600 items.
  * Within a base, the diagnosis type (LACERATION, CONTUSION, ABRASION) and the term chosen within
    each region are drawn once with a seeded generator, so diagnosis type is constant within the base
    and balanced across bases, and only the region varies within the base.
  * Item order for the run is a seeded shuffle of all 600 items.
The region terms and diagnosis words are among the most frequent body-part and diagnosis tokens of
the silent narratives in the masking candidate list (R1/runs/masking/candidate_terms.csv); the
mechanism clauses and descriptors are written by the authors and are synthetic.
"""
import pathlib
import re

import numpy as np
import pandas as pd

SEED = 20261209
HERE = pathlib.Path(__file__).resolve().parent

DESCRIPTORS = ["8YOM", "10 YOF", "12YOM", "14 YOM", "16YOF", "19 YOM", "24YOF", "31 YOM", "38 YOF", "45YOM",
               "52 YOM", "58YOF", "63 YOM", "70YOM", "77 YOF"]
MECHANISMS = [
    "FELL OFF BICYCLE WHILE RIDING IN THE STREET",
    "WAS RIDING BIKE AND HIT A POTHOLE, FELL OFF",
    "RIDING BICYCLE WHEN STRUCK BY A CAR AT LOW SPEED",
    "LOST CONTROL OF BIKE GOING DOWNHILL AND FELL",
    "FELL OFF BIKE AFTER THE CHAIN CAME OFF",
    "WAS RIDING BICYCLE ON SIDEWALK AND COLLIDED WITH A POLE",
    "FELL FROM BIKE WHEN TIRE SLIPPED ON GRAVEL",
    "RIDING BIKE AND WAS CUT OFF BY ANOTHER BICYCLIST, FELL",
    "FELL OVER HANDLEBARS OF BICYCLE AFTER BRAKING HARD",
    "WAS DOORED BY A PARKED CAR WHILE RIDING BIKE, FELL",
]
REGIONS = {
    "head": ["HEAD", "SCALP"],
    "face": ["FACE", "CHIN", "NOSE"],
    "upper_limb": ["WRIST", "FOREARM", "ELBOW", "HAND"],
    "lower_limb": ["KNEE", "ANKLE", "LOWER LEG", "FOOT"],
}
DIAGS = ["LACERATION", "CONTUSION", "ABRASION"]


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    b = 0
    for desc in DESCRIPTORS:
        for mech in MECHANISMS:
            b += 1
            diag = DIAGS[(b - 1) % 3]  # balanced across bases
            terms = {reg: REGIONS[reg][rng.integers(len(REGIONS[reg]))] for reg in REGIONS}
            for reg in REGIONS:
                text = f"{desc} {mech}. DX: {terms[reg]} {diag}"
                rows.append(dict(base_id=f"B{b:03d}", region=reg, term=terms[reg], diag=diag, text=text))
    d = pd.DataFrame(rows)
    assert not d.text.str.contains("HELM", case=False).any()
    # within a base, items differ only in the region term
    for _, g in d.groupby("base_id"):
        stems = g.apply(lambda r: r.text.rsplit("DX: ", 1)[0] + "DX: <R> " + r.diag, axis=1)
        assert (g.text == g.apply(lambda r: r.text.rsplit("DX: ", 1)[0] + "DX: " + r.term + " " + r.diag, axis=1)).all()
        assert stems.nunique() == 1
    order = rng.permutation(len(d))
    d = d.iloc[order].reset_index(drop=True)
    d.insert(0, "item_id", [f"P{i:03d}" for i in range(1, len(d) + 1)])
    d.to_csv(HERE / "m2_items.csv", index=False)
    print(len(d), "items,", d.base_id.nunique(), "bases")
    print(pd.crosstab(d.region, d.diag).to_string())
    print(d.head(4).text.to_string())


if __name__ == "__main__":
    main()
