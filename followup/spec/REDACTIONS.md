# Redactions in the released copies

The name of the author who coded the HE-2 and HE-3 checks is replaced by `Author A` (`authorA` in identifiers and file names), and absolute paths of the authors' working tree by `<working tree>`, in the released copies of the files below. In `spec/RUN_SPEC.md` and `spec/RUN_SPEC_frozen_part1.md` one clause on who added a field to the coding app is removed; the date of the change is kept. In `masking/build_lexicon.py` and `masking/lexicon.csv` the name of the screen that proposed tokens is shortened to "screen". In the two specification files the draft status line is replaced by a pointer to the freeze record. In `harness/run_w3.py` and `harness/README.md` a note on who took a design decision is removed and the date is kept. References to a local setup guide that is not released are removed from `harness/local_llama1b.py` and `harness/README.md`, and a mention of the authors' file-sync folder is removed from `spec/W3_RUN_REPORT.md` and from `code/llm_benchmark.py`. In `code/make_release.py`, the earlier builder of `data/`, `results/`, and `code/`, the source folder of the gold file is replaced by a placeholder and a note on the choice of host is removed, and the same folder is replaced by the placeholder in the fallback path of `code/descriptives.py`, `code/llm_benchmark.py`, and `code/referee_checks.py`. Paths starting with `code/` are from the repository root; the others are under `followup/`. Nothing else is changed. The sources are unchanged, so a recorded freeze hash of a file listed here is the hash of the unredacted original.

| File | Substitutions |
|---|---|
| `analysis/out/w3_summary.md` | 1 |
| `harness/make_a2_examples.py` | 4 |
| `masking/build_lexicon.py` | 4 |
| `spec/RUN_SPEC.md` | 16 |
| `spec/RUN_SPEC_frozen_part1.md` | 8 |
| `spec/W3_RUN_REPORT.md` | 2 |
| `masking/lexicon.csv` | 105 |
| `harness/run_w3.py` | 1 |
| `harness/README.md` | 2 |
| `harness/local_llama1b.py` | 1 |
| `code/llm_benchmark.py` | 2 |
| `code/descriptives.py` | 1 |
| `code/referee_checks.py` | 1 |
| `code/make_release.py` | 2 (source folder replaced; one docstring paragraph removed) |
