# Do language models invent the safety data they cannot find?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21387779.svg)](https://doi.org/10.5281/zenodo.21387779)

Benchmark, gold standard, and audit harness for the paper *"Benchmarking abstention and fabrication in large language model
extraction from injury narratives"* (Rafe & Das).

**The question.** When an injury narrative says nothing about a helmet, does the extraction model say
so, or does it invent one? In this corpus 72% of narratives are silent, so that choice is the modal
case a model meets in deployment, and a fabricated value is indistinguishable from a measured one once
it becomes a column.

**The short answer.** Most models abstain correctly and match human coders. A minority invent a status
for narratives containing none, and what they invent can track the injury outcome, which distorts the
recovered helmet–injury association. Parameter count is informative but does not settle which is
which, and for small models the rate depends on the prompt, so abstention has to be measured with the
prompt that will be deployed.

## What is here

```
data/
  helmet_gold_1500.csv     1,500 adjudicated NEISS bicycle narratives; 1,464 analytic
                           (36 labeled "uncertain" are retained but excluded in the paper)
  prompt_system.txt        the exact system prompt given to every model
results/llm_bench/
  raw.csv                  30,744 predictions: 21 models x 1,464 cases, with latency and tokens
  sweep.csv                17,568 predictions: the 12-model generation-matched low-end sweep
  retest.csv               8,784 predictions: 2 extra passes over the 3 fabricating models
  model_metrics.csv        derived per-model metrics
code/
  llm_benchmark.py         the 21-model panel (OpenRouter; resumable)
  llm_sweep.py             the generation-matched sweep and the test-retest
  analyze_bench.py         per-model metrics
  analyze_sweep.py         size-vs-generation analysis and test-retest agreement
  paper2_downstream.py     recovered odds ratios per model
  descriptives.py          Table 2, characteristics by documentation stratum
  multcomp.py              Bonferroni and Benjamini-Hochberg over the 41 tests
  referee_checks.py        exact tests on sparse tables; parser-confound check
  audit.py                 recomputes every headline number from raw.csv
  fig_paper2.py            earlier figure script; the figures of the paper are drawn by
                           followup/reanalysis/fig_paper2.py
requirements.txt           dependencies
followup/                  the follow-up experiments on eight models (prompt variants, masking,
                           synthetic narratives, the uncertain records): prompts of every arm,
                           run specification with freeze hashes, harness, call logs, analysis
                           scripts and outputs, and provenance tables; the reanalysis of the
                           benchmark (end-to-end scores, paired distortion ratios, size
                           association) and the blind re-reading of 280 gold labels in
                           followup/reanalysis/; see followup/README.md
MANIFEST.txt               first 16 hex digits of the sha256 and the size of every file under
                           code/, data/, results/, and followup/
```

## Reproducing

Every number in the paper is recomputable from `results/llm_bench/raw.csv` without an API
key. Each script resolves its own paths, so it runs from any working directory:

```bash
python code/audit.py            # every headline statistic, recomputed from raw predictions
python code/multcomp.py         # multiplicity: only 1 of 41 tests survives correction
python code/analyze_sweep.py    # size vs generation; test-retest
python code/descriptives.py     # Table 2
```

Re-running the benchmark itself needs an OpenRouter key in `.env` as
`OPENROUTER_API_KEY=...`. One full 21-model pass over 1,464 narratives cost about US$26 at the
list prices in the paper's Table 3.

```bash
python code/llm_benchmark.py    # 21-model panel (resumable; safe to interrupt)
python code/llm_sweep.py both   # sweep + test-retest
```

A logistic regression of a binary outcome on a single binary regressor is exactly the log odds ratio
of the corresponding 2x2 table, so the four scripts above compute odds ratios, Wald z, and Fisher
exact tests in closed form and need only `pandas` and `numpy`. `analyze_bench.py` and
`paper2_downstream.py` compute the same quantities through `statsmodels` and `scikit-learn`.

## Requirements

Python 3.9 or newer. `pip install -r requirements.txt` covers everything, though only `pandas`
and `numpy` are needed for the four scripts above; `statsmodels` and `scikit-learn` are used by
`analyze_bench.py` and `paper2_downstream.py`, and `matplotlib` by `fig_paper2.py`. The benchmark
scripts reach OpenRouter through the standard library and add no dependency of their own.

## The audit, in one paragraph

If you are running an extraction pipeline of your own, the check this paper argues for is short. Build
a gold standard with **three** states, not two: `worn`, `not_worn`, and `not_stated`. A two-state
scheme cannot express the failure and will score a fabrication as an ordinary misclassification.
Then compute, on the cases where the gold label is `not_stated`, the share on which your model
asserted anything. That is the fabrication rate, it is conditional on a stratum no standard
classification report isolates, and it needs only the three-state validation sample an extraction
study already requires. If your model asserts, also check whether it asserts more often when the outcome is
severe, which is one logistic regression of assertion on the outcome indicator.

## Data notes and provenance

The narratives are public CPSC National Electronic Injury Surveillance System (NEISS) records.
Helmet labels were produced for this study by one trained coder, who labeled all 1,500 narratives,
and a second, who independently labeled a seeded random overlap of 225 (four-class Cohen's kappa =
0.816); disagreements on the overlap were adjudicated to a single gold label. The coding screen also
showed case fields and the keyword-based preliminary label used to stratify the sample (Section 3.2 of
the paper). A blind re-reading of 280 records, made with only the narrative on screen, is in
`followup/reanalysis/out/w2_*.csv`.

The gold label certifies **what the narrative says, not what the rider did**. For the 1,058 silent
cases it carries no information about that rider's actual helmet use, and none is recoverable from the
text at any price. This is the point of the design, not a limitation of the coding.

Coder identities are pseudonymized to `coder1_label` / `coder2_label`; coder names and labeling
timestamps are not released.

## Licenses

- **Code** (`code/`): MIT, see `LICENSE-CODE`.
- **Data** (`data/`, `results/`): CC BY 4.0, see `LICENSE-DATA`. The underlying NEISS narratives are
  public U.S. government data.

## Citation

Archived at [10.5281/zenodo.21387779](https://doi.org/10.5281/zenodo.21387779) (concept DOI: always
resolves to the latest release). See `CITATION.cff`. Please cite the paper rather than this
repository alone.
