"""Mask injury content in the silent narratives (W3 arm M1). No model call.

Run from the Paper2 root:  python R1/runs/masking/mask.py
Input: release/data/helmet_gold_1500.csv (records with gold helmet_unreported, the silent stratum),
       R1/runs/masking/lexicon.csv (include == yes).
Output: R1/runs/masking/masked_silent.csv (annotation_id, head_face_flag, helmet_mention, masked, n_masked_spans, dx_clause).

Rules, applied in order (version 4, after the failed HE-3 read of round 1, 2026-12-09; version 3 is kept
in v3_round1/):
 1. Diagnosis clause. The first "DX" that is followed by a non-letter (also when glued to the end of a
    word, as in "BACKDX"), or the first ">>" (a diagnosis delimiter used by some hospitals), starts the
    diagnosis clause. Everything from it to the end of the narrative is
    replaced by " DX: [MASKED]".
 2. Vertebra codes (C4, T4-6, and similar) become [MASKED].
 3. Phrases: PASS OUT, PASSED OUT, PASSING OUT (syncope), the split word "BLO OD", and INABILITY TO or
    UNABLE TO followed by WALK, AMBULATE, or BEAR WEIGHT become [MASKED].
 4. Lexicon. Every maximal run of letters whose upper-case form is an included lexicon token is replaced
    by [MASKED].
 5. Glued words. A letter run that is not a token, has at least four letters, occurs in fewer than 30
    frame narratives, contains no HELM, is not in GLUE_EXCEPT, and splits into two parts that are each a
    token or a common frame word (at least 200 narratives, or L and R), at least one a token, becomes [MASKED].
 6. Adjacent [MASKED] tokens separated only by spaces, commas, slashes, or hyphens collapse into one.
 7. Adjacency, repeated until nothing changes, then rule 6 again:
    - a word of ADJ_WORDS (laterality, position, ordinal, digit names such as GREAT, RING, posture
      OUTSTRETCHED, and from version 4 severity and pain-quality words such as MINOR, DEEP, STABBING,
      TRAUMATIC) directly before or after a [MASKED] token, NO directly before it, the phrases LOSS OF,
      FRONT OF, SIDE OF, BOTH OF, BACK OF (optionally followed by HIS, HER, THE, THEIR) and PULL, PULLED,
      PULLING (optionally followed by IN, TO, ON) directly before it, and STATUS, WALL, CAGE, REGION, AREA,
      INJURY, INJURIES, or the sign # directly after it, are absorbed into the token;
    - a laterality word glued to the end of another word before a token ("HERRIGHT [MASKED]") is split
      off and absorbed ("HER [MASKED]");
    - KNOCK, KNOCKED, KNOCKING, KNOCKS, up to two words, a token, and OUT become one token (a tooth knocked out).
    "Directly" allows only spaces, commas, periods, slashes, or hyphens in between (as in "RT. [MASKED]").
Helmet text is never masked. 25 of the 1,058 silent records do mention a helmet (found on 2026-12-09, see
R1/open_questions.md); the script asserts that masking keeps every helmet mention, and writes the column
helmet_mention so the analysis can exclude those records.
"""
import pathlib
import re

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
TOKEN = "[MASKED]"
lex = pd.read_csv(HERE / "lexicon.csv", dtype=str)
LEX = set(lex.loc[lex.include == "yes", "token"])
DX_RE = re.compile(r"DX(?![A-Za-z])|(?<![A-Za-z])DX|>>", re.I)
WORD_RE = re.compile(r"[A-Za-z]+")
VERT_RE = re.compile(r"(?<![A-Za-z0-9])[CTLS]\d{1,2}(?:-\d{1,2})?(?![A-Za-z0-9])", re.I)
COLLAPSE_RE = re.compile(re.escape(TOKEN) + r"(?:[\s,/\-]+" + re.escape(TOKEN) + r")+")
HELMET_RE = re.compile(r"helm", re.I)
ADJ_WORDS = ["L", "R", "LT", "RT", "LEFT", "RIGHT", "BIL", "BILAT", "BILATERAL", "BOTH", "LOWER", "UPPER", "MID",
             "MIDDLE", "DISTAL", "PROXIMAL", "ANTERIOR", "POSTERIOR", "INNER", "OUTER", "LATERAL", "MEDIAL",
             "1ST", "2ND", "3RD", "4TH", "5TH", "FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH",
             "GREAT", "BIG", "LITTLE", "INDEX", "RING", "PINKY", "LOW", "OUTSTRETCHED",
             "DEEP", "MINOR", "MILD", "SEVERE", "STABBING", "SHARP", "THROBBING", "ACHING", "BURNING", "TRAUMATIC", "SHALLOW"]
ADJ_PHRASES_BEFORE = r"(?:(?:LOSS|FRONT|SIDE|BOTH|BACK)\s+OF(?:\s+(?:HIS|HER|THE|THEIR))?|PULL(?:ED|ING)?(?:\s+(?:IN|TO|ON))?)"
_SEP = r"[\s,./\-]*"
_ADJ = r"(?:" + "|".join(ADJ_WORDS) + r")"
ADJ_BEFORE_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + _ADJ + r"|NO|" + ADJ_PHRASES_BEFORE + r")" + _SEP + re.escape(TOKEN), re.I)
ADJ_AFTER_RE = re.compile(re.escape(TOKEN) + _SEP + r"(?:" + _ADJ + r"|STATUS|WALL|CAGE|REGION|AREA|INJURY|INJURIES)(?![A-Za-z0-9])|" + re.escape(TOKEN) + r"\s*#", re.I)
GLUED_LAT_RE = re.compile(r"(?<![A-Za-z])([A-Za-z]{2,}?)(?:RIGHT|LEFT)" + _SEP + re.escape(TOKEN), re.I)
KNOCK_RE = re.compile(r"(?<![A-Za-z])KNOCK(?:ED|ING|S)?\s+(?:[A-Za-z]+\s+){0,2}?" + re.escape(TOKEN) + r"\s+OUT(?![A-Za-z])", re.I)
PHRASE_RE = re.compile(r"(?<![A-Za-z])(?:PASS(?:ED|ING)?\s*OUT|BLO\s+OD|(?:INABILITY|UNABLE)\s+TO\s+(?:WALK|AMBULATE|BEAR\s+WEIGHT))(?![A-Za-z])", re.I)


def absorb(t):
    while True:
        u = GLUED_LAT_RE.sub(lambda m: m.group(1) + " " + TOKEN, t)
        u = KNOCK_RE.sub(TOKEN, u)
        u = ADJ_AFTER_RE.sub(TOKEN, ADJ_BEFORE_RE.sub(TOKEN, u))
        if u == t:
            return COLLAPSE_RE.sub(TOKEN, t)
        t = u

# Glued-word rule (added after screen round 1). A letter run that is not itself a lexicon token, is rare
# in the sampling frame (fewer than 30 narratives contain it), and splits into two parts that are each a
# lexicon token or a common frame word (in at least 200 narratives, at least two letters; or the
# laterality letters L and R), with at least one part a lexicon token, is a glued typo such as
# SCRAPEDFOREHEAD or BACKPAIN, and is masked whole. Real words such as HANDLEBARS are common and are kept.
VOCAB_FILE = HERE / "frame_vocab.csv"


def _vocab():
    if not VOCAB_FILE.exists():
        frame = ROOT.parent / "data_collection" / "_internal_data_collection" / "processed" / "analysis_bicycle_caselevel.csv"
        t = pd.read_csv(frame, usecols=["Narrative_1"], dtype=str, keep_default_na=False).Narrative_1.str.upper()
        v = t.map(lambda x: set(WORD_RE.findall(x))).explode().value_counts()
        v.rename_axis("token").rename("n_narratives").to_csv(VOCAB_FILE)
    return pd.read_csv(VOCAB_FILE, keep_default_na=False).set_index("token").n_narratives.to_dict()


VOCAB = _vocab()
COMMON = {w for w, c in VOCAB.items() if c >= 200 and len(w) >= 2} | {"L", "R"}


# Words the rule would split but that are ordinary words in context (audited after round 1).
GLUE_EXCEPT = {"ARRESTED", "SOBER", "ACHE"}


def glued(w):
    if w in GLUE_EXCEPT:
        return False
    if len(w) < 4 or VOCAB.get(w, 0) >= 30 or "HELM" in w:
        return False
    for i in range(1, len(w)):
        a, b = w[:i], w[i:]
        if (a in LEX and (b in LEX or b in COMMON)) or (b in LEX and (a in LEX or a in COMMON)):
            return True
    return False


def mask(text):
    dx = DX_RE.search(text)
    if dx:
        text = text[:dx.start()].rstrip() + " DX: " + TOKEN
    n = 0

    def rep(m):
        nonlocal n
        w = m.group(0).upper()
        if w in LEX or glued(w):
            n += 1
            return TOKEN
        return m.group(0)
    body, tail = (text[:-len(" DX: " + TOKEN)], " DX: " + TOKEN) if dx else (text, "")
    body = VERT_RE.sub(TOKEN, body)
    body = PHRASE_RE.sub(TOKEN, body)
    body = WORD_RE.sub(rep, body)
    out = absorb(COLLAPSE_RE.sub(TOKEN, body + tail))
    return out, n, bool(dx)


if __name__ == "__main__":
    g = pd.read_csv(ROOT / "release" / "data" / "helmet_gold_1500.csv", dtype=str, keep_default_na=False)
    s = g[g.gold_helmet_label == "helmet_unreported"].copy()
    assert len(s) == 1058, len(s)
    s["helmet_mention"] = s.Narrative_1.map(lambda t: len(HELMET_RE.findall(t)))
    res = s.Narrative_1.map(mask)
    s["masked"] = res.str[0]
    s["n_masked_spans"] = res.str[1]
    s["dx_clause"] = res.str[2]
    assert (s.masked.map(lambda t: len(HELMET_RE.findall(t))) == s.helmet_mention).all(), "masking removed helmet text"
    s["helmet_mention"] = (s.helmet_mention > 0).astype(int)
    s[["annotation_id", "head_face_flag", "helmet_mention", "masked", "n_masked_spans", "dx_clause"]].to_csv(HERE / "masked_silent.csv", index=False)
    print("silent narratives", len(s), "with DX clause", int(s.dx_clause.sum()),
          "with no masked span and no DX clause", int(((s.n_masked_spans == 0) & ~s.dx_clause).sum()))
