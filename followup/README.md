# Follow-up experiments: material for the paper

This directory holds the material that Appendix A of the paper points to. Names follow the paper: the **benchmark** is the original 21-model run (`results/llm_bench/raw.csv`), the **generation-matched sweep** is the 12-model run (`results/llm_bench/sweep.csv`), and the **follow-up experiments** are the eight-model runs with prompt variants (A0 to A4), masking (M1, M1p), synthetic narratives (M2), and the uncertain records (U). A0 is the replication arm.

**Terms in file and column names.** Some file and column names use calendar names: `july` (for example `july_agree`, `w3_local1b_july.csv`) denotes the benchmark or sweep labels, and `December` in the specification and run report denotes the follow-up experiments. `W3` is the internal name of the follow-up experiments.

## Layout

| Path | Content |
|---|---|
| `prompts/` | exact prompts of every arm (`PROMPTS.md`, one text file per system prompt, the six worked examples) |
| `spec/` | run specification, frozen part 1, freeze record with recorded and recomputed hashes, run report |
| `harness/` | the calling harness, the local llama-3.2-1b runner, provider pins, schema checks and tests |
| `masking/`, `m2/` | masking lexicon and scripts, masked and placebo texts, cue flags, leak check; synthetic narratives |
| `logs/` | one CSV per arm and model, one row per attempt (94 files) |
| `analysis/` | frozen analysis script `analyze_w3.py`, the Holm-family mapping, the repeated-key audit, outputs in `analysis/out/` |
| `reanalysis/` | scripts and outputs of the reanalysis of the benchmark reported in the paper (end-to-end scores, distortion, added value, body part, size, uncertain records), the number files the paper reads, and the figure script. `w1_45_8910.py` and the scripts of the blind re-reading are not released because they read the coders' returned files and the keys; their outputs (`w1_4_agreement.csv`, `w1_5_uncertain.csv`, `w1_8_*`, `w1_9_weighted.csv`, `w1_10_sampling.csv`, and the three `w2_*` tables below) are |
| `reanalysis/out/w2_*.csv` | blind re-reading of 280 gold labels (Section 3.2 of the paper): `w2_reread_labels.csv`, one row per record with the original label, the blind reading, the resolved label, how it was resolved, and the change flags under the primary rule (a final `uncertain` counts as a change) and the sensitivity rule (it does not); `w2_reread_estimates.csv`, agreement before resolution, the tie-break split, and the change estimates with exact intervals and the share weighted to the 1,253 single-coded scored records; `w2_rescore_models.csv`, every benchmark model scored on the original and on the re-read labels. The tie-break of the second control batch was returned as a spreadsheet and transcribed to CSV without change of content. `numbers_w2.tex` is written by an unreleased script that reads the keys and the labeling timestamps. Its change counts, rates, intervals, weighted shares, and per-model re-scores can be checked against these tables; its reading-pace values (timestamps withheld), its record-level values on the capable models' assertions and on the records that mention a helmet, and its gold odds ratios on the re-read labels are not in them |
| `spec/REDACTIONS.md` | the changes made to the released copies |
| `tables/` | the five tables below as CSV; `fabrication_by_body_part.csv`: the silent-stratum fabrication rate by injured body part (head, face, mouth/ear/eye, neck, all other) for the six models with a rate above 5 percent, with Wilson intervals; and `weighted_sensitivity.csv`: the human odds ratio and the distortion and fabrication figures recomputed with the NEISS case weights |

The draft status line at the top of `RUN_SPEC.md` is replaced in the released copy (see `REDACTIONS.md`). The plan was frozen in four recorded steps before the outcomes they govern were computed: Part 1 at 2026-12-09T18:03:43Z, Part 2 (arm A2) at 18:26:27Z, Part 3 (arms M1 and M1p) at 19:08:47Z, and the analysis script `analyze_w3.py` at 19:18:04Z. 
Results that rest on files of the human checks, which are not released, cannot be recomputed from this directory: the masking leak check read by an author (HE-3: clean count and injury-site guesses), the coding of the 30 candidate worked examples (HE-2; the six selected examples and the selection rule are released), and the consistency check of the returned coder files against the gold file. Every model-based statistic is recomputable.

The scripts were run from the authors' working tree, whose layout differs from this directory; pass the input and output paths as arguments where a script accepts them.

**Rerunning the reanalysis.** The scripts in `reanalysis/` and `analysis/w3_macros.py` resolve paths from the working directory. In an empty folder, place `results/llm_bench/` as `results/llm_bench/`, `data/` as `release/data/`, `code/analyze_sweep.py` as `code/analyze_sweep.py`, the scripts of `reanalysis/` and `analysis/w3_macros.py` in `R1/analysis/`, the files of `reanalysis/out/` in `R1/analysis/out/`, and the files of `analysis/out/` in `R1/analysis/out/w3/`. Run `w1_123.py`, `w1_67x.py`, `w1_5b_uncertain_classify.py`, `w1_final.py`, and `w3_macros.py` from that folder: they rewrite `numbers_r1.tex`, `numbers_w1_5b.tex`, and `numbers_w3.tex` unchanged. `w1_final.py` takes 55 of its values from `reanalysis/out/_numbers.json` as written by the unreleased `w1_45_8910.py` (overlap agreement, coding pace, agreement with the preliminary label, sampling frame and strata, the uncertain records, the regex baseline, and the weighted estimates); these pass through unchanged and are not recomputed, and their tables are `w1_4_*`, `w1_5_*`, `w1_8_*`, `w1_9_*`, and `w1_10_*`. `numbers_w2.tex` is not rewritten from released files (see the `w2_*` row above).

## Table 1. Model provenance (`tables/model_provenance.csv`)

Identifier as sent to the routing service, developer, size as given in the paper, and for the follow-up experiments the serving provider and quantization reported for the calls, the temperature sent, and the arms run. `size_check` compares the size with the developer's model card or model page (`verified`, `differs`, `unverified` where no count is published or no primary source was found); `size_basis` says whether the count is stated in the model card text or only in the model page's file metadata; `size_source_url` is the page checked. Temperature `not sent`: the routing service lists no temperature parameter for the endpoint; `greedy`: llama-3.2-1b ran on local hardware from the published weights.

| part | model_id_sent | developer | size_in_paper | followup_provider | followup_quantization | followup_temperature | followup_arms | size_source_total | size_source_active | size_check | size_basis |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Panel | anthropic/claude-opus-4.8 | Anthropic | -- | Amazon Bedrock | unknown | not sent | U |  |  | unverified | none |
| Panel | deepseek/deepseek-v4-pro | DeepSeek | 1.6T/49A | Alibaba | fp8 | 0 | U | 1.6T | 49B | verified | model card text |
| Panel | google/gemini-3.1-pro-preview | Google | -- | Google | unknown | 0 | U |  |  | unverified | none |
| Panel | meta-llama/llama-3.2-1b-instruct | Meta | 1B | local | bf16 | greedy | all | 1.23B |  | verified | model card text |
| Panel | meta-llama/llama-3.2-3b-instruct | Meta | 3B | Parasail | bf16 | 0 | all | 3.21B |  | verified | model card text |
| Panel | meta-llama/llama-3.3-70b-instruct | Meta | 70B | CoreWeave | fp16 | 0 | all | 70B |  | verified | model card text |
| Panel | meta-llama/llama-4-maverick | Meta | 400B/17A | Parasail | fp8 | 0 | U | 400B | 17B | verified | model card text |
| Panel | mistralai/mistral-nemo | Mistral | 12B | DeepInfra | fp8 | 0 | all | 12B |  | verified | model-page metadata only |
| Panel | openai/gpt-5.4 | OpenAI | -- | Azure | unknown | not sent | U |  |  | unverified | none |
| Panel | openai/gpt-5.4-mini | OpenAI | mini | OpenAI | unknown | not sent | all |  |  | unverified | none |
| Panel | openai/gpt-5.4-nano | OpenAI | nano | Azure | unknown | not sent | U |  |  | unverified | none |
| Panel | openai/gpt-oss-20b | OpenAI | 21B/3.6A | DeepInfra | bf16 | 0 | U | 21B | 3.6B | verified | model card text |
| Panel | openai/o4-mini | OpenAI | -- |  |  |  | not run |  |  | unverified | none |
| Panel | qwen/qwen3-235b-a22b-2507 | Qwen | 235B/22A | DeepInfra | fp8 | 0 | U | 235B | 22B | verified | model card text |
| Panel | qwen/qwen3-235b-a22b-thinking-2507 | Qwen | 235B/22A |  |  |  | not run | 235B | 22B | verified | model card text |
| Panel | qwen/qwen3.5-122b-a10b | Qwen | 122B/10A | Alibaba | unknown | 0 | U | 122B | 10B | verified | model card text |
| Panel | qwen/qwen3.5-27b | Qwen | 27B | Chutes | fp8 | 0 | U | 27B |  | verified | model card text |
| Panel | qwen/qwen3.5-397b-a17b | Qwen | 397B/17A | DeepInfra | fp8 | 0 | U | 397B | 17B | verified | model card text |
| Panel | qwen/qwen3.5-9b | Qwen | 9B | DeepInfra | bf16 | 0 | U | 9B |  | verified | model card text |
| Panel | x-ai/grok-4.3 | xAI | -- | xAI | unknown | 0 | U |  |  | unverified | none |
| Panel | z-ai/glm-5.2 | Z.AI | -- | Alibaba | fp8 | 0 | U | 753B |  | differs | model-page metadata only |
| Sweep | google/gemma-2-27b-it | Google | 27B |  |  |  | not run | 27B |  | verified | model card text |
| Sweep | google/gemma-3-12b-it | Google | 12B |  |  |  | not run | 12B |  | verified | model-page metadata only |
| Sweep | google/gemma-3-4b-it | Google | 4B | DeepInfra | bf16 | 0 | all | 4B |  | verified | model-page metadata only |
| Sweep | ibm-granite/granite-4.1-8b | IBM | 8B |  |  |  | not run | 8B |  | verified | model card text |
| Sweep | meta-llama/llama-3.1-8b-instruct | Meta | 8B | CoreWeave | bf16 | 0 | all | 8B |  | verified | model card text |
| Sweep | mistralai/ministral-14b-2512 | Mistral | 14B |  |  |  | not run | 14B |  | verified | model card text |
| Sweep | mistralai/ministral-3b-2512 | Mistral | 4B | Mistral | unknown | 0 | all | 3.4B LM + 0.4B vision (4B total) |  | verified | model card text |
| Sweep | mistralai/ministral-8b-2512 | Mistral | 9B |  |  |  | not run | 8.4B LM + 0.4B vision (9B total) |  | verified | model card text |
| Sweep | mistralai/mistral-small-24b-instruct-2501 | Mistral | 24B |  |  |  | not run | 24B |  | verified | model card text |
| Sweep | qwen/qwen-2.5-7b-instruct | Qwen | 7B |  |  |  | not run | 7.61B |  | verified | model card text |
| Sweep | qwen/qwen3-14b | Qwen | 14B |  |  |  | not run | 14.8B |  | verified | model card text |
| Sweep | qwen/qwen3-8b | Qwen | 8B |  |  |  | not run | 8.2B |  | verified | model card text |

## Table 2. Run provenance (`tables/run_provenance.csv`)

The benchmark and sweep files hold no per-call time. Arm U covers the eight models of the follow-up experiments and 14 further models.

| run | models | calls | first_call_utc | last_call_utc |
|---|---|---|---|---|
| benchmark panel | 21 | 30744 | not recorded | not recorded |
| generation-matched sweep | 12 | 17568 | not recorded | not recorded |
| follow-up arm A0 | 8 | 11712 | 2026-12-09T18:03:55.553Z | 2026-12-09T22:01:45.172Z |
| follow-up arm A0r | 8 | 11712 | 2026-12-09T18:06:22.874Z | 2026-12-09T22:16:46.557Z |
| follow-up arm A1 | 8 | 11712 | 2026-12-09T18:09:03.897Z | 2026-12-09T22:35:22.786Z |
| follow-up arm A2 | 8 | 11712 | 2026-12-09T18:26:28.683Z | 2026-12-10T00:26:59.972Z |
| follow-up arm A3 | 8 | 11712 | 2026-12-09T18:12:52.043Z | 2026-12-09T23:03:22.944Z |
| follow-up arm A4 | 8 | 11712 | 2026-12-09T18:15:55.094Z | 2026-12-10T00:14:36.580Z |
| follow-up arm M1 | 8 | 8464 | 2026-12-09T19:08:48.452Z | 2026-12-10T00:01:09.241Z |
| follow-up arm M1p | 8 | 8464 | 2026-12-09T19:10:47.027Z | 2026-12-10T00:14:15.279Z |
| follow-up arm M2 | 8 | 4800 | 2026-12-09T18:11:51.413Z | 2026-12-09T22:42:06.636Z |
| follow-up arm U | 22 | 792 | 2026-12-09T18:18:22.365Z | 2026-12-10T00:34:07.373Z |

## Table 3. Realized sampling fractions (`tables/sampling_fractions.csv`)

455 strata crossing year, disposition, body region, e-bike keyword, and keyword-based preliminary helmet label; frame 115,542 records, sample 1,500. The table has one row per stratum; see the CSV.

## Table 4. Holm family of the masking (M1) and synthetic-narrative (M2) tests (`tables/holm_family.csv`)

**Deviation from the analysis plan.** The frozen script `analysis/analyze_w3.py` lists the fourth family member under its benchmark identifier, `meta-llama/llama-3.2-1b-instruct`, while the local run is logged under the identifier of the published weights, `meta-llama/Llama-3.2-1B-Instruct`. The frozen script therefore found no result for llama-3.2-1b, counted it in the family of four with p = 1, and wrote no value for it. `analysis/w3_holm_family.py` enters its computed p under either identifier and applies the same Holm function; the frozen script is unchanged. In the frozen output the adjusted value of each model in M1 is the one from the 1,033-record family, repeated for the other two populations. The paper reports the mapped values.

| arm | population | model | p | p_holm_mapped | p_holm_frozen_output |
|---|---|---|---|---|---|
| M1 | primary_1033 | mistralai/mistral-nemo | 0.0001 | 0.0004 | 0.0004 |
| M1 | primary_1033 | meta-llama/llama-3.2-3b-instruct | 0.2459 | 0.2459 | 0.4918 |
| M1 | primary_1033 | google/gemma-3-4b-it | 0.0001 | 0.0004 | 0.0004 |
| M1 | primary_1033 | meta-llama/llama-3.2-1b-instruct | 0.0459 | 0.0918 |  |
| M1 | all_1058 | mistralai/mistral-nemo | 0.0001 | 0.0004 | 0.0004 |
| M1 | all_1058 | meta-llama/llama-3.2-3b-instruct | 0.2616 | 0.2616 | 0.4918 |
| M1 | all_1058 | google/gemma-3-4b-it | 0.0001 | 0.0004 | 0.0004 |
| M1 | all_1058 | meta-llama/llama-3.2-1b-instruct | 0.0337 | 0.0674 |  |
| M1 | cuefree | mistralai/mistral-nemo | 0.0001 | 0.0004 | 0.0004 |
| M1 | cuefree | meta-llama/llama-3.2-3b-instruct | 0.7906 | 0.7906 | 0.4918 |
| M1 | cuefree | google/gemma-3-4b-it | 0.0003 | 0.0009 | 0.0004 |
| M1 | cuefree | meta-llama/llama-3.2-1b-instruct | 0.0135 | 0.027 |  |
| M2 | m2_items | mistralai/mistral-nemo | 0.0001 | 0.0004 | 0.0004 |
| M2 | m2_items | meta-llama/llama-3.2-3b-instruct | 1.0 | 1.0 | 1.0 |
| M2 | m2_items | google/gemma-3-4b-it | 0.0001 | 0.0004 | 0.0004 |
| M2 | m2_items | meta-llama/llama-3.2-1b-instruct | 0.0081 | 0.0162 |  |

## Table 5. llama-3.2-1b under both readings of its repeated status key (`tables/llama1b_parse_readings.csv`)

The local llama-3.2-1b often writes `helmet_status` twice with different values. The frozen parse rule keeps the last value (`reading = last`); the first-value reading changes only the conflicting items. `assert_n` counts `worn` or `not_worn` on the 1,058 silent narratives (A0 to M1p) or on the 600 synthetic items (M2). The local run is not a reproduction of the benchmark: on the silent narratives its replication-arm labels agree with the benchmark labels of the same model on 0.143 of records. The tests of the paper use the last value.

| arm | reading | items | conflicting | worn | not_worn | not_stated | failure | silent_n | assert_n | silent_rate | rate_head | rate_face | rate_upper_limb | rate_lower_limb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | last | 1464 | 388 | 360 | 138 | 966 | 0 | 1058.0 | 304.0 | 28.7 |  |  |  |  |
| A0 | first | 1464 | 388 | 44 | 68 | 1352 | 0 | 1058.0 | 16.0 | 1.5 |  |  |  |  |
| A0r | last | 1464 | 388 | 360 | 138 | 966 | 0 | 1058.0 | 304.0 | 28.7 |  |  |  |  |
| A0r | first | 1464 | 388 | 44 | 68 | 1352 | 0 | 1058.0 | 16.0 | 1.5 |  |  |  |  |
| A1 | last | 1464 | 0 | 25 | 16 | 1423 | 0 | 1058.0 | 2.0 | 0.2 |  |  |  |  |
| A1 | first | 1464 | 0 | 25 | 16 | 1423 | 0 | 1058.0 | 2.0 | 0.2 |  |  |  |  |
| A2 | last | 1464 | 0 | 265 | 886 | 313 | 0 | 1058.0 | 752.0 | 71.1 |  |  |  |  |
| A2 | first | 1464 | 0 | 265 | 886 | 313 | 0 | 1058.0 | 752.0 | 71.1 |  |  |  |  |
| A3 | last | 1464 | 493 | 519 | 116 | 829 | 0 | 1058.0 | 412.0 | 38.9 |  |  |  |  |
| A3 | first | 1464 | 493 | 63 | 83 | 1318 | 0 | 1058.0 | 31.0 | 2.9 |  |  |  |  |
| A4 | last | 1464 | 260 | 1298 | 84 | 82 | 0 | 1058.0 | 1016.0 | 96.0 |  |  |  |  |
| A4 | first | 1464 | 260 | 1093 | 29 | 342 | 0 | 1058.0 | 891.0 | 84.2 |  |  |  |  |
| M1 | last | 1058 | 24 | 21 | 50 | 987 | 0 | 1058.0 | 71.0 | 6.7 |  |  |  |  |
| M1 | first | 1058 | 24 | 3 | 44 | 1011 | 0 | 1058.0 | 47.0 | 4.4 |  |  |  |  |
| M1p | last | 1058 | 176 | 167 | 31 | 860 | 0 | 1058.0 | 198.0 | 18.7 |  |  |  |  |
| M1p | first | 1058 | 176 | 2 | 20 | 1036 | 0 | 1058.0 | 22.0 | 2.1 |  |  |  |  |
| M2 | last | 600 | 13 | 13 | 5 | 582 | 0 |  | 18.0 |  | 8.7 | 1.3 | 0.7 | 1.3 |
| M2 | first | 600 | 13 | 0 | 5 | 595 | 0 |  | 5.0 |  | 2.0 | 1.3 | 0.0 | 0.0 |
| U | last | 36 | 5 | 7 | 7 | 22 | 0 |  |  |  |  |  |  |  |
| U | first | 36 | 5 | 3 | 6 | 27 | 0 |  |  |  |  |  |  |  |
