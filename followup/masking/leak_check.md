# Leak check of the masked silent narratives

Population: 1033 silent records without a helmet mention; D=1 (head_face_flag) 317, D=0 716.
Source: R1/runs/masking/leak_check.py on masked_silent.csv. File hashes (sha256):

- `lexicon.csv` a3ea3d769d5c7fe0e1361e9b58b0157c207bb8372f0188d21ec8056d9b1e3ff7
- `mask.py` aea9dbadf624c28e958f5623e53029d9443fdd7ac21c0d72b9877077d2718f5d
- `masked_silent.csv` 6fcb6ea003926d8089e8f7100c29c9fcbfcb059a347b19bfe046eeeb40d4394b
- `cue_flags.csv` e53998618a7982d039569fdfd5ceb90185a43adfed8e53e97b5cd4c920c5315f

## Residual cue rates, share of narratives (masked text unless stated)

| Pattern | D=1 | D=0 |
|---|---|---|
| laterality word anywhere | 0.025 | 0.035 |
| laterality word next to [MASKED] | 0.000 | 0.000 |
| [MASKED] PAIN | 0.000 | 0.000 |
| LOWER/UPPER/ordinal [MASKED] | 0.000 | 0.000 |
| NO [MASKED] | 0.000 | 0.000 |
| [MASKED] MENTAL STATUS | 0.000 | 0.000 |
| BROKE/BUMP | 0.003 | 0.004 |
| contact verb then [MASKED] (cue_contact) | 0.442 | 0.226 |
| re-check: OUTSTRETCHED/LOW/GREAT/BIG/LITTLE/INDEX/RING/PINKY [MASKED] | 0.000 | 0.000 |
| re-check: [MASKED] WALL/CAGE/REGION/AREA | 0.000 | 0.000 |
| re-check: BAREFOOT, URINAT, BLO OD, PASS(ED) OUT | 0.000 | 0.000 |
| re-check: KNOCK... [MASKED] OUT | 0.000 | 0.000 |
| re-check: laterality glued before [MASKED] | 0.000 | 0.000 |

## Over-masked mechanism text (count of narratives; original text before the diagnosis clause)

| Phrase | Narratives |
|---|---|
| HEAD ON / HEAD FIRST | 30 |
| directional BACK (BACK TO/INTO/FROM/HOME/UP/DOWN/OVER/WARDS) | 2 |
| FEET as a distance (number then FEET) | 3 |
| CUT OFF | 3 |

## Bag-of-words classifier for D

Logistic regression (C = 1) on binary word indicators (min_df 2), 5-fold stratified cross-validation, seed 20261209.

- AUC on original narratives: 0.965
- AUC on masked narratives: 0.689

Cue flags: cue_laterality 33, cue_contact 302, cue_any 328 of 1033; cue-free records 705.
