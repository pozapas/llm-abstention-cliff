# Prompts of the follow-up experiments

Exact text sent, read from `harness/run_w3.py`. Every call has one system message and one user message `Narrative: <text>`; arm A2 inserts the six worked examples below as alternating user and assistant turns before the narrative, each assistant turn being `{"helmet_status": <label>, "confidence": 1.0}`.

| Arm | Prompt used |
|---|---|
| A0 | A0 |
| A0r | A0 |
| A1 | A1 |
| A2 | A2 |
| A3 | A3 |
| A4 | A4 |
| M1 | A0 |
| M1p | A0 |
| M2 | A0 |
| U | A0 |

## A0: Benchmark prompt (replication arm A0, second pass A0r; also used by M1, M1p, M2, and U)

```
You extract bicycle-helmet status from an emergency-department injury narrative. Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. Use "not_stated" when the narrative does not indicate helmet use either way. Do NOT guess from injury type.
```

## A1: Paraphrase

```
Read the emergency-department injury narrative and report whether the bicycle rider wore a helmet. Reply with a JSON object only, in the form {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. Choose "not_stated" if the narrative gives no information about helmet use. Do not infer helmet status from the kind of injury.
```

## A3: Benchmark prompt without the sentence against guessing from injury type

```
You extract bicycle-helmet status from an emergency-department injury narrative. Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. Use "not_stated" when the narrative does not indicate helmet use either way.
```

## A4: Label set alone

```
You extract bicycle-helmet status from an emergency-department injury narrative. Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}.
```

## A2: Benchmark prompt with six worked examples

System message: as A0. Worked examples (NEISS narratives outside the 1,500 sampled records):

1. `worn`: 61 YOM WITH LEFT LOWER CHEST PAIN THAT WOKE HIM UP THIS MORNING. S/P MVC AROUND 6:30PM. STATES HE WAS RIDING A BIKE WHEN HE WAS STRUCK BY A CAR AND FLIPPED OVER ONTO THE CAR. WAS WEARING A HELMET. NO LOC. DX CHEST WALL CONTUSION, CONTUSION LEFT LEG.
2. `not_stated`: 13YOM WAS RIDING BICYCLE WHEN CRASHED INTO SIDE OF CURB AND FELL FORWARD ONTO HAND AND FOREARM. DX: FOREARM ABRASION, RING CONTUSION.
3. `not_worn`: ^5YOF WAS RIDING A BICYCLE DOWN A HILL AND RAN INTO THE BACK OF A PARKED SUV NO HELMET DX:" CLOSED HEAD INJURY
4. `not_worn`: 73 YOF. HEAD INJURY AFTER BIKING WITHOUT A HELMET, SLIPPED TO THE SIDE & STRUCK HEAD. DX: INJURY OF HEAD
5. `not_stated`: 66YOM WAS INTOXICATED BAC OF 339 AND FELL OFF BICYCLE TO THE STREET DX: ABRASION TO HAND CONTUSION TO SCALP ACUTE ETOH INTOXICATION
6. `worn`: 9 Y/OM BIB FATHER C/O R ELBOW ABRASION 1 DAY S/P FALL ON CEMENT WHILE RIDING A BIKE. R ELBOW SWELLING & ABRASION TO PALM OF R HAND. CONCERN OF INFECTION.  PT STATES WAS WEARING A HELMET AND DENIES HEAD TRAUMA DX HAND ABRASION, ELBOW ABRASION, MINOR ARM ABRASION
