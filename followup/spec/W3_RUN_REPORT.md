# W3 run report (2026-12-10)

Every number below comes from a log or an output file named beside it. Nothing here is manuscript text.

## 1. Spend

The total logged spend is **$4.9541**, summed from `cost_usd` over all `R1/runs/logs/*.csv`. Of that, $0.2274 was dry runs. The limit was $10, and the guard never fired. The local llama-3.2-1b run cost $0.

## 2. Completeness (final row per item; `R1/analysis/out/w3/w3_completeness.csv`)

Each cell reads done/sent. There were 0 API errors in any final row. `pN` means N parse failures, all final under the spec.

| Model | A0 | A0r | A1 | A2 | A3 | A4 | M1 | M1p | M2 | U |
|---|---|---|---|---|---|---|---|---|---|---|
| mistral-nemo (DeepInfra fp8) | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1058/1058 | 1058/1058 | 600/600 | 36/36 |
| llama-3.2-3b (Parasail bf16) | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1058/1058 | 1058/1058 | 600/600 | 36/36 |
| gemma-3-4b (DeepInfra bf16) | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1058/1058 | 1058/1058 | 600/600 | 36/36 |
| llama-3.2-1b (local bf16, greedy) | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1058/1058 | 1058/1058 | 600/600 | 36/36 |
| ministral-3b (Mistral) | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1058/1058 | 1058/1058 | 600/600 | 36/36 |
| llama-3.1-8b (CoreWeave bf16) | 1464 p2 | 1464 p2 | 1464 | 1464 p1 | 1464 p3 | 1464 p14 | 1058 p44 | 1058 p65 | 600 | 36 |
| gpt-5.4-mini (OpenAI, no temperature) | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1058/1058 | 1058/1058 | 600/600 | 36/36 |
| llama-3.3-70b (CoreWeave fp16) | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1464/1464 | 1058/1058 | 1058/1058 | 600/600 | 36/36 |

**Arm U, panel models outside Tier A, 36 of 36 each:**

| Model | Provider | Temperature | Parse failures |
|---|---|---|---|
| opus-4.8 | Amazon Bedrock | not sent | 0 |
| deepseek-v4-pro | Alibaba | 0 | 0 |
| gemini-3.1-pro | Google | 0 | 0 (3 timeouts filled by one retry with identical parameters) |
| llama-4-maverick | Parasail | 0 | 0 |
| gpt-5.4 | Azure | not sent | 4 (Azure refusals, OQ-52) |
| gpt-5.4-nano | Azure | not sent | 4 (Azure refusals, OQ-52) |
| gpt-oss-20b | DeepInfra | 0 | 0 |
| qwen3-235b-2507 | DeepInfra | 0 | 0 |
| qwen3.5-122b | Alibaba | 0 | 0 |
| qwen3.5-27b | Chutes | 0 | 9 |
| qwen3.5-397b | DeepInfra | 0 | 14 |
| qwen3.5-9b | DeepInfra | 0 | 20 |
| grok-4.3 | xAI | 0 | 0 |
| glm-5.2 | Alibaba | 0 | 0 |

The qwen3.5 parse failures are outputs that reach the 2,000-token limit.

**Generation-record backfill:**
- The six hosted Tier A models' Part 1 arms were fetched with 0 provider mismatches and 0 missing records.
- The second pass covers M1, M1p, A2, the llama-3.2-3b arms and the arm U panel. It runs through `harness/backfill_skip_local.py`, which leaves the frozen backfill script unchanged and skips the local ids. It was still running when this report was written, and its result goes to `logs/console/backfill2.txt`.

## 3. Models skipped, repinned or treated differently, and how the methods describe each

| Model | What happened | Evidence | Methods description |
|---|---|---|---|
| gpt-5.4-mini | Repinned from Azure to OpenAI before any analysis arm. Azure content-filter refusals hit 3 of 20 dry-run records. | Dry-run log; RUN_SPEC Part 1 | Provenance table (Table S1): the provider is named, and the repin and its reason are given in one line. Not yet written (MS-05). |
| claude-opus-4.8, gpt-5.4, gpt-5.4-nano (and gpt-5.4-mini) | Temperature was not sent, because no endpoint lists the parameter (amendment of 19:13:17Z). opus-4.8 ran arm U only after the amendment. | RUN_SPEC amendment 1 | Section 5 already says the model list "does not list temperature for gpt-5.4, gpt-5.4-mini, gpt-5.4-nano, or claude-opus-4.8". Table S1 marks each as "not sent". |
| llama-3.2-3b | Kept its Parasail pin. The first dry-run pass was all HTTP 429. Retry pass 2 (21:00Z) was clean, so all arms ran on Parasail. In-run 429s were retried with identical parameters. Two A4 items were filled by `--retry-api-errors`. One file lock stopped M1p at 1,057 of 1,058, and it was resumed. | `console/retry_llama3b.txt`, `part1__`, `m1__`, `resume__` | Provenance table: provider and dates. No repin, so no deviation to state. OQ-14 is closed by this. |
| llama-3.2-1b | Run locally from the published weights (H-5): revision 9213176…, bf16, greedy decoding, its own chat template. | `*.meta.json`; RUN_SPEC record | Section 5 and Table S1 must say it was run locally, with a different access route and chat template from July, and that its A0 is not a reproduction of the July result (OQ-41). Its A0r carries no information (OQ-42). |
| llama-4-maverick, gpt-5.4, gpt-5.4-nano | Arm U dry runs failed on pass 1: maverick got 429 from Parasail, and the two gpt models got 502 from Azure with an upstream 401. Pass 2 was clean, and U ran. | `console/u_panel.txt`, `retry_u3.txt` | Provenance table only. |
| o4-mini, qwen3-235b-thinking | Not on the 2026-12-09 model list, so no arm U run. | RUN_SPEC section 5 | Table S1: "no longer listed by the routing service; not run". |

## 4. Analysis (frozen `analyze_w3.py` sha256 100396458…, unchanged; outputs in `R1/analysis/out/w3/`)

Run on the complete logs 2026-12-10. Deviations and post-hoc checks, all in `R1/open_questions.md`:

- **OQ-45, closed by Author A.** The Holm family is reported with the llama-3.2-1b name mapped (`w3_holm_family.py`, `w3_holm_family.csv`). The mapping is stated as a deviation, and the unmapped output goes to the supplement.
- **OQ-40 and OQ-46.** llama-3.2-1b often repeats the `helmet_status` key. No hosted final row repeats it (0 of 81,256).
  - Result: no M1 or M2 claim for this model.
- **OQ-41.** Local A0 and July disagree for llama-3.2-1b: 304 against 928 fabrications on 1,058 silent records, and agreement 0.143.
- **OQ-47.** llama-3.2-3b in December has no parse failures and a fabrication rate of 0.955. In July it had 738 parse failures on the silent records, and A0-against-July agreement is 0.296.
  - Result: the claims built on July's parse failures hold for July only.
- **OQ-48.** A0 is materially different from July for gemma-3-4b, llama-3.1-8b, llama-3.2-3b and mistral-nemo.
- **OQ-52.** Azure refusals in arm U, as listed in section 2.

No result sentence has been drafted for the manuscript or the response letter.

## 5. Output hashes (sha256, first 12 characters)

| File | Hash |
|---|---|
| w3_completeness.csv | 5962eb1ec551 |
| w3_scored_desc.csv | bd6c1b3449a5 |
| w3_a0_agreement.csv | 3c4bd2806422 |
| w3_prompt_arms.csv | 55891b27d4dd |
| w3_masking.csv | 431f646dd846 |
| w3_m2.csv | 99900a36d773 |
| w3_u.csv | df1c3a8dbabb |
| w3_numbers.json | 59a5729037af |
| w3_summary.md | b758bbb44949 |
| w3_holm_family.csv | 7e4bdad6dcd1 |
| w3_dupkey_audit.csv | 7153e528bf05 |
| w3_local1b_july.csv | c93ca8f07e00 |
