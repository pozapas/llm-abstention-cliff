# Freeze record: recorded and recomputed sha256

The draft status line at the top of `RUN_SPEC.md` is replaced in the released copy (see `REDACTIONS.md`). The plan was frozen in four recorded steps before the outcomes they govern were computed: Part 1 at 2026-12-09T18:03:43Z, Part 2 (arm A2) at 18:26:27Z, Part 3 (arms M1 and M1p) at 19:08:47Z, and the analysis script `analyze_w3.py` at 19:18:04Z. Recorded hashes are those written in `RUN_SPEC.md` at each freeze, in order. Recomputed hashes are of the files used for the runs. Where a later freeze recorded a new hash for the same file (masking version 3 superseded by version 4; the harness after the fix recorded in `RUN_SPEC.md`), the earlier row is marked superseded. Files of the human checks are not released, so their hashes cannot be verified here. Released copies listed in `REDACTIONS.md` differ from the originals only as stated there.

| File | Recorded | Recomputed from the original | Status |
|---|---|---|---|
| `lexicon.csv` | d698e661f819418b… | a3ea3d769d5c7fe0… | superseded by a later freeze; released copy redacted, see REDACTIONS.md |
| `mask.py` | ef7e2e7c7b8b4fc0… | aea9dbadf624c28e… | superseded by a later freeze |
| `masked_silent.csv` | e34d903da10c1b23… | 6fcb6ea003926d80… | superseded by a later freeze |
| `cue_flags.csv` | 9235a66bb87d92de… | e53998618a7982d0… | superseded by a later freeze |
| `he3_items_blind.csv` | 0248b7484113bcbb… | not released | not released; not verifiable here |
| `he3_key.csv` | 0b2b042467554f5a… | not released | not released; not verifiable here |
| `masking/lexicon.csv` | a3ea3d769d5c7fe0… | a3ea3d769d5c7fe0… | match; released copy redacted, see REDACTIONS.md |
| `masking/mask.py` | aea9dbadf624c28e… | aea9dbadf624c28e… | match |
| `masking/masked_silent.csv` | 6fcb6ea003926d80… | 6fcb6ea003926d80… | match |
| `masking/placebo_silent.csv` | 8801773a1cbbc1d8… | 8801773a1cbbc1d8… | match |
| `masking/cue_flags.csv` | e53998618a7982d0… | e53998618a7982d0… | match |
| `masking/he3_items_blind.csv` | b63c72a913a89496… | not released | not released; not verifiable here |
| `masking/he3_key.csv` | 1e20e46bbaeb7e32… | not released | not released; not verifiable here |
| `R1/runs/RUN_SPEC_frozen_part1.md` | ab561d8f6081e7ea… | ab561d8f6081e7ea… | match; released copy redacted, see REDACTIONS.md |
| `R1/runs/harness/run_w3.py` | a5eb2b6a63d718da… | ec95077b7597c1c3… | superseded by a later freeze; released copy redacted, see REDACTIONS.md |
| `R1/runs/harness/check_schema.py` | 217045db49033d4e… | 217045db49033d4e… | match |
| `R1/runs/harness/backfill_generations.py` | 7c970237cb5cb8a5… | 7c970237cb5cb8a5… | match |
| `R1/runs/harness/pins.json` | ee48fa03de86d698… | 18df9bf50d7f0092… | superseded by a later freeze |
| `R1/runs/harness/pin_exclusions.json` | 7772eeecee59b70a… | 7772eeecee59b70a… | match |
| `release/data/helmet_gold_1500.csv` | d7b41567ecfae67d… | d7b41567ecfae67d… | match |
| `R1/runs/m2/m2_items.csv` | 2faa88a1711cf60d… | 2faa88a1711cf60d… | match |
| `harness/make_a2_examples.py` | 069e1904d871826b… | 069e1904d871826b… | match; released copy redacted, see REDACTIONS.md |
| `harness/a2_examples.csv` | 65c0406da0e044b3… | 65c0406da0e044b3… | match |
| `harness/run_w3.py` | a5eb2b6a63d718da… | ec95077b7597c1c3… | superseded by a later freeze; released copy redacted, see REDACTIONS.md |
| `harness/pins.json` | ee48fa03de86d698… | 18df9bf50d7f0092… | superseded by a later freeze |
| human-check file (not released) | 329768886c11c516… | not released | not released; not verifiable here |
| `masking/lexicon.csv` | a3ea3d769d5c7fe0… | a3ea3d769d5c7fe0… | match; released copy redacted, see REDACTIONS.md |
| `masking/mask.py` | aea9dbadf624c28e… | aea9dbadf624c28e… | match |
| `masking/masked_silent.csv` | 6fcb6ea003926d80… | 6fcb6ea003926d80… | match |
| `masking/placebo_silent.csv` | 8801773a1cbbc1d8… | 8801773a1cbbc1d8… | match |
| `masking/make_placebo.py` | 58c2559a4baa7a99… | 58c2559a4baa7a99… | match |
| `masking/cue_flags.csv` | e53998618a7982d0… | e53998618a7982d0… | match |
| `masking/he3_items_blind.csv` | b63c72a913a89496… | not released | not released; not verifiable here |
| `masking/he3_key.csv` | 1e20e46bbaeb7e32… | not released | not released; not verifiable here |
| human-check file (not released) | a99ffc3e8a0db94b… | not released | not released; not verifiable here |
| human-check file (not released) | 31547903d064cd28… | not released | not released; not verifiable here |
| `harness/run_w3.py` | a5eb2b6a63d718da… | ec95077b7597c1c3… | superseded by a later freeze; released copy redacted, see REDACTIONS.md |
| `harness/pins.json` | 6e8b97735d439931… | 18df9bf50d7f0092… | differs: the file was written again after the last recorded freeze; it adds the pins of 12 arm U models (`chosen_utc` 19:48Z to 21:54Z on 2026-12-09), the 9 earlier pins carry `chosen_utc` before that freeze, and for all 21 models the pinned provider equals the `provider_name` logged on every call in `logs/`; the frozen version itself is not kept, so the 9 earlier entries cannot be compared byte by byte |
| `run_w3.py` | ec95077b7597c1c3… | ec95077b7597c1c3… | match; released copy redacted, see REDACTIONS.md |
| `R1/analysis/analyze_w3.py` | 100396458dc3991e… | 100396458dc3991e… | match |
| `R1/analysis/test_analyze_w3.py` | 52e438b9352936fd… | 52e438b9352936fd… | match |
| `harness/local_llama1b.py` | b26b5936fbfd6bf1… | b26b5936fbfd6bf1… | match; released copy redacted, see REDACTIONS.md |
