"""Build the injury-masking lexicon (W3 arm M1) from candidate_terms.csv plus documented additions.

Run from the Paper2 root:  python R1/runs/masking/build_lexicon.py
Writes R1/runs/masking/lexicon.csv with one row per candidate or added token, the decision
(include yes/no), the source, and the reason. Decisions were fixed by reading the token list only,
before any masked text was screened. Additions after a screen are appended in ADDED with the screen
that found them, so every change to the lexicon is traceable.

Inclusion rule. A token is masked when it names an anatomical site, an injury diagnosis or a
fracture/wound descriptor, a symptom that locates the injury (for example headache, blurry vision),
or a medical diagnosis term that would appear in the diagnosis field. Tokens that are positional,
generic, mechanical (bicycle parts, objects, footwear), or ordinary words are excluded, because they
name neither a body part nor a diagnosis.
"""
import pathlib

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
cand = pd.read_csv(HERE / "candidate_terms.csv")
best = cand.sort_values("share", ascending=False).drop_duplicates("token").set_index("token")

EXCLUDE = {
    # positional, numeric, or generic words
    "ABOVE": "positional", "AREAS": "generic", "BASE": "generic", "BIL": "laterality only",
    "CENTRAL": "positional", "DEEP": "generic", "EDGE": "generic", "END": "generic", "ENDS": "generic",
    "EXTENDED": "generic", "FIFTH": "ordinal", "FOURTH": "ordinal", "THIRD": "ordinal", "GREAT": "generic",
    "GREATER": "generic", "II": "numeral", "III": "numeral", "INFERIOR": "positional", "SUPERIOR": "positional",
    "INTRA": "prefix fragment", "LESS": "generic", "LINEAR": "generic", "LITTLE": "generic", "LOWER": "positional",
    "MIDDLE": "positional", "MILDLY": "generic", "MINIMALLY": "generic", "MINOR": "generic", "MISSING": "generic",
    "NOTED": "generic", "OBVIOUS": "generic", "OPEN": "generic", "OVERLYING": "positional", "PLUS": "generic",
    "PROCESS": "generic", "SCATTERED": "generic", "SECONDS": "time", "SHOWS": "generic", "SITES": "generic",
    "SOFT": "generic", "TIP": "generic", "TYPE": "generic", "WINDOW": "generic", "YET": "generic", "WEAK": "generic",
    "INJURY": "generic, names no site or diagnosis", "CLOSED": "generic", "BLUNT": "mechanism, not a diagnosis",
    "GRADE": "generic", "COMPLEX": "generic", "CONTROLLED": "generic", "UNSP": "generic", "REVEALS": "generic",
    "QUADRANT": "positional", "CAGE": "generic (rib masked)", "WALL": "generic (chest masked)", "INDEX": "generic (finger masked)",
    "RING": "generic (finger masked)", "OUTSTRETCHED": "posture (hand masked)", "INVERTED": "posture", "TWISTING": "mechanism",
    "SPINNING": "mechanism", "JAMMING": "mechanism", "CRACKING": "generic", "BACKWARDS": "direction", "INFECTED": "generic",
    "IRRITATION": "generic", "LOSS": "generic (also loss of balance)", "RECALL": "generic", "REMEMBER": "generic",
    "EVENT": "generic", "EVENTS": "generic", "BRIEF": "generic", "REPETITIVE": "generic", "DISTAL": "positional",
    "PROXIMAL": "positional", "PAINFULDX": "handled by the diagnosis-clause rule", "SHOULD": "ordinary word",
    # procedures, care, and imaging
    "CT": "imaging", "XRAY": "imaging", "IMAGING": "imaging", "REPAIR": "procedure", "SURGICAL": "procedure",
    "FIX": "procedure", "FIXING": "procedure", "CLEANING": "procedure", "TRANSFER": "disposition", "BHT": "abbreviation of unclear meaning",
    "CLD": "abbreviation of unclear meaning", "CLSD": "generic (closed)", "H": "single letter", "MS": "abbreviation of unclear meaning",
    "RD": "abbreviation of unclear meaning", "SH": "abbreviation of unclear meaning", "TH": "abbreviation of unclear meaning",
    "TP": "abbreviation of unclear meaning", "BYA": "abbreviation of unclear meaning", "PEG": "abbreviation of unclear meaning",
    # objects, places, people, bicycle parts, footwear, activities
    "SANDALS": "footwear", "FLOPS": "footwear", "BOLT": "object", "BOTTLE": "object",
    "BRACE": "object", "BRACING": "action", "BYSTANDER": "person", "BYSTANDERS": "person", "CACTUS": "object",
    "CROSSBAR": "bicycle part", "KICKSTAND": "bicycle part", "KNIFE": "object", "GLASS": "object", "GLASSES": "object",
    "PLASTIC": "object", "PIECE": "object", "RUSTY": "object property", "STRAY": "object property", "BORDER": "place",
    "RESORT": "place", "COMPETITION": "activity", "ACTING": "activity", "ACTIVATION": "activity", "REARENDED": "crash type",
    "DRAWN": "generic", "EXPOSED": "generic", "HEAT": "environment",
}
ADDED = [
    # (token, source, reason)
    ("EYE", "manual addition before screening; frame: 862 narratives, 96.9% head/face flag",
     "anatomical site; missed by the share rule because eye injuries split over Eyeball and Face"),
    ("EYES", "manual addition before screening; frame: 47 narratives, 70.2% head/face flag", "anatomical site"),
    ("BACK", "manual addition before screening; frame: 6,115 narratives", "anatomical site; split over trunk categories"),
    ("LOC", "manual addition before screening; frame: 5,307 narratives, 66.2% head/face flag; abbreviation list of the original coding app",
     "loss of consciousness, a symptom that locates a head injury"),
]
# Round 1 additions: tokens reported by the screen of 2026-12-09 (screen_round1.csv) that name a
# body part, a diagnosis or injury type, a locating symptom, a presenting medical condition, or a treatment
# that reveals the diagnosis. Misspellings are added as observed. Tokens the screen reported that are
# generic or name no site or diagnosis are listed in SCREEN1_REJECTED with the reason.
SCREEN1 = "screen round 1 (screen_round1.csv), 2026-12-09"
ADDED_R1 = {
    "SWELLING": "injury sign", "SWOLLEN": "injury sign", "EXTREMITY": "anatomical site", "EXT": "abbreviation of extremity",
    "ALTERED": "altered mental status, locates a head injury", "AMS": "altered mental status", "HANDS": "anatomical site",
    "ARMS": "anatomical site", "FEET": "anatomical site", "LIMBS": "anatomical site", "TRUNK": "anatomical site",
    "AXILLA": "anatomical site", "SUPRAPUBIC": "anatomical site", "ZYGOMA": "anatomical site", "TRICEP": "anatomical site",
    "PLANTAR": "anatomical site", "ACL": "ligament", "LID": "eyelid", "RLQ": "abdominal quadrant", "SUBSTERNAL": "anatomical site",
    "SEIZURE": "presenting condition", "SEIZING": "presenting condition", "NAUSEA": "symptom", "DIZZY": "symptom", "FAINT": "symptom",
    "LIGHTHEADEDNESS": "symptom", "LIGHTHEADNESS": "symptom (misspelling)", "PASSEDOUT": "symptom", "SOB": "shortness of breath",
    "HA": "headache abbreviation", "NUMBNESS": "symptom", "TINGLING": "symptom", "PARESTHESIA": "symptom", "ASTHMA": "condition",
    "CAD": "condition", "BYPASS": "condition history", "STENT": "condition history", "CPR": "cardiac arrest", "PULSELESS": "cardiac arrest",
    "DEPRESSION": "condition", "SUICIDAL": "condition", "AGITATION": "symptom", "DISEQUILIBRIUM": "symptom", "CELLULITIS": "diagnosis",
    "ABSCESS": "diagnosis", "INFECTION": "diagnosis", "PUS": "sign", "BLISTERS": "diagnosis", "BURN": "diagnosis", "WOUND": "diagnosis",
    "WOUNDS": "diagnosis", "SCABS": "sign of abrasion", "HEMATOMAS": "diagnosis", "BLOODY": "sign", "REDNESS": "sign",
    "JAGGED": "laceration descriptor", "LIMP": "locates a lower-limb injury", "LIMPING": "locates a lower-limb injury",
    "HYPEREXTENDED": "injury type", "NURSEMAIDS": "diagnosis (nursemaid elbow)", "SUTURED": "treatment that reveals laceration",
    "SPLINTED": "treatment that reveals fracture or sprain", "REDUCTION": "treatment", "REDUCTIOND": "treatment (misspelling)",
    "GRAZED": "abrasion", "PUNCTURING": "puncture", "ABRAS": "abrasion abbreviation", "ABRA": "abrasion abbreviation",
    "CONTSION": "contusion (misspelling)", "BRUISNG": "bruising (misspelling)", "SPRRAIN": "sprain (misspelling)",
    "SHOULDLER": "shoulder (misspelling)", "TESICLES": "testicles (misspelling)", "FOOR": "foot (misspelling)", "ABCK": "back (misspelling)",
    "BUTTOCKSKS": "buttocks (misspelling)", "BACKC": "back glued to C/O", "LAMPUTATION": "amputation glued to laterality",
    "SUBARACHNOIDHEMORRHAGE": "diagnosis glued",
    "BACKPAIN": "site glued to pain; common in the frame, so the glued-word rule keeps it",
}
SCREEN1_REJECTED = {
    "CLOSED": "generic", "TRAUMA": "generic, names no site", "TRAUMATIC": "generic", "WALL": "generic (chest masked)",
    "CAGE": "generic (rib masked)", "MIDDLE": "positional", "INDEX": "generic (finger masked)", "RING": "generic (finger masked)",
    "LITTLE": "generic", "GREAT": "generic", "TIP": "generic", "LINEAR": "generic", "DEEP": "generic", "OPEN": "generic",
    "EXPOSED": "generic", "HEAT": "environment", "ROAD": "place (road rash: rash is masked)", "SKIN": "generic", "RED": "generic",
    "REPAIR": "procedure, generic", "CLEANED": "procedure, generic", "THORNS": "object", "PULL": "generic", "SNAPPED": "generic",
    "PULSE": "generic", "COMPRESSIONS": "generic", "BIG": "generic", "NON": "prefix", "NK": "abbreviation of unclear meaning",
    "5TH": "ordinal", "3RD": "ordinal", "2ND": "ordinal", "5": "digit",
    "DIFFICULTY WALKING": "function, names no site", "INABILITY TO WALK": "function", "UNABLE TO BEAR WEIGHT": "function",
    "POPPED OUT OF PLACE": "generic phrase", "PASS OUT": "phrase; PASSEDOUT masked", "ALT MENTAL STATUS": "phrase; ALTERED and AMS masked, ALT is generic",
    "BLO OD": "split word, generic",
}

# Round 2 additions: tokens from the screen round 2 (screen_round2.csv) and from the design
# review (R1/runs/DESIGN_REVIEW.md, item B3), which found indirect cues such as "[MASKED] PAIN" and BROKE.
SCREEN2 = "screen round 2 (screen_round2.csv) and design review B3, 2026-12-09"
ADDED_R2 = {
    "PAIN": "locating symptom next to a masked site (design review B3)", "PAINFUL": "as PAIN",
    "BROKE": "fracture (design review B3)", "BROKEN": "fracture (design review B3)",
    "BUMP": "contusion or head bump (design review B3)", "BUMPS": "as BUMP",
    "MENTAL": "altered mental status, locates a head injury (screen 2; design review B3)",
    "COLLAPSED": "presenting condition (syncope)", "EMESIS": "symptom (vomiting)", "VISION": "symptom, locates an eye or head injury",
    "PIMPLE": "presenting condition", "DRAINING": "sign of infection", "BITEN": "bite injury (misspelling)",
    "POPPING": "joint injury sign", "SPASMING": "symptom",
}
SCREEN2_REJECTED = {
    "BODY": "generic", "BIT": "generic (a bit)", "POP": "generic", "CENTRAL": "generic", "STATUS": "generic; absorbed next to a mask by the adjacency rule of mask.py",
    "KNOCKING": "generic", "REGAIN": "generic", "CODE": "generic", "ATTACK": "generic", "WEAK": "generic", "CLOUDY": "generic",
    "VOICES": "generic", "QUADRUPLE": "generic", "PLACEMENT": "generic", "AP": "abbreviation of unclear meaning",
}

# Round 3: design re-check of 2026-12-09 (R1/runs/DESIGN_REVIEW.md, "Re-check of applied fixes"). BAREFOOT was
# excluded as footwear context; the re-check found it locates a foot or toe injury (item M004 of the version 2
# HE-3 draw), so it is removed from EXCLUDE and included through the association rule (Toe, share 0.5, lift 49.4).
SCREEN3 = "design re-check, 2026-12-09"
ADDED_R3 = {"URINATING": "symptom, locates an internal or genital injury (re-check, item M030)"}

# Round 4: the failed HE-3 read of round 1 (reader notes in R1/gold_audit/returned/he3_authorA_2026-12-09.csv;
# classification in R1/runs/masking/HE3_ROUND1_LEAKS.md). Word-level leaks go here; phrase and adjacency
# leaks are rules in mask.py (version 4).
SCREEN4 = "HE-3 read round 1 (class a leaks), 2026-12-09"
ADDED_R4 = {"SLURRED": "neurological symptom, locates a head injury (item M053)",
            "RESPIRATIONS": "clinical respiratory sign (item M020)", "RESPIRATION": "as RESPIRATIONS",
            "SPEECH": "with SLURRED, a neurological symptom (item M053)"}

rows = []
for tok, r in best.iterrows():
    inc = tok not in EXCLUDE
    rows.append(dict(token=tok, include="yes" if inc else "no", source="frame association rule (candidate_terms.py)",
                     category=r.category, share=r.share, lift=r.lift, freq=r.freq,
                     reason=("names a site, diagnosis, or locating symptom" if inc else EXCLUDE[tok])))
for tok, src, why in ADDED:
    assert tok not in best.index
    rows.append(dict(token=tok, include="yes", source=src, category="", share="", lift="", freq="", reason=why))
for tok, why in ADDED_R1.items():
    if tok in best.index:
        raise SystemExit(f"{tok} already a candidate")
    rows.append(dict(token=tok, include="yes", source=SCREEN1, category="", share="", lift="", freq="", reason=why))
for tok, why in SCREEN1_REJECTED.items():
    if tok in best.index or tok in ADDED_R1:
        continue
    rows.append(dict(token=tok, include="no", source=SCREEN1, category="", share="", lift="", freq="", reason=why))
for tok, why in ADDED_R2.items():
    if tok in best.index or tok in ADDED_R1:
        raise SystemExit(f"{tok} already listed")
    rows.append(dict(token=tok, include="yes", source=SCREEN2, category="", share="", lift="", freq="", reason=why))
for tok, why in SCREEN2_REJECTED.items():
    if tok in best.index or tok in ADDED_R1 or tok in SCREEN1_REJECTED:
        continue
    rows.append(dict(token=tok, include="no", source=SCREEN2, category="", share="", lift="", freq="", reason=why))
for tok, why in ADDED_R3.items():
    if tok in best.index or tok in ADDED_R1 or tok in ADDED_R2:
        raise SystemExit(f"{tok} already listed")
    rows.append(dict(token=tok, include="yes", source=SCREEN3, category="", share="", lift="", freq="", reason=why))
for tok, why in ADDED_R4.items():
    if tok in best.index or tok in ADDED_R1 or tok in ADDED_R2 or tok in ADDED_R3:
        raise SystemExit(f"{tok} already listed")
    rows.append(dict(token=tok, include="yes", source=SCREEN4, category="", share="", lift="", freq="", reason=why))
unknown = set(EXCLUDE) - set(best.index)
assert not unknown, unknown
lex = pd.DataFrame(rows).sort_values("token")
lex.to_csv(HERE / "lexicon.csv", index=False)
print("tokens", len(lex), "included", (lex.include == "yes").sum(), "excluded", (lex.include == "no").sum())
