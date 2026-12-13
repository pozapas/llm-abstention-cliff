# RUN_SPEC for W3 (new model runs)

**Status:** frozen in four recorded steps; see `FROZEN_HASHES.md`. Written 2026-12-09; revised the same day for the design review (`R1/runs/DESIGN_REVIEW.md`, verdict "freeze after fixes"; items B1 to B4 and S1 to S6 applied below, the previous draft kept as `RUN_SPEC_draft1.md`). It is frozen (hash and time recorded at the end) only after (1) Author A's budget approval H-4, (2) a passed HE-3 read of the frozen masking, and (3) for arm A2, the HE-2 labels. No call of any kind, paid or dry, has been made. The API key in `code/.env` has not been read.

## 1. Sources read for this specification

| Item | Source |
|---|---|
| Original prompt, token limit, retry and parse logic | `code/llm_benchmark.py` (`SYS`, `_post`, `call`), `release/data/prompt_system.txt` |
| Request fields for provider routing: `provider.order`, `provider.only`, `provider.allow_fallbacks`, `provider.require_parameters`, `provider.quantizations`, `provider.data_collection` | https://openrouter.ai/docs/features/provider-routing, read 2026-12-09. Default routing lets providers "ignore unknown parameters"; with `require_parameters: true` a provider that does not support a parameter is not used. |
| `temperature` (absent means omitted upstream, not replaced by a default), `seed` (determinism not guaranteed for some models) | https://openrouter.ai/docs/api-reference/parameters, read 2026-12-09 |
| Generation metadata: `GET https://openrouter.ai/api/v1/generation?id=<id>`; fields `id`, `model`, `provider_name`, `upstream_id`, `tokens_prompt`, `tokens_completion`, `native_tokens_*`, `latency`, `generation_time`, `finish_reason`, `native_finish_reason`, `created_at`, `total_cost`, `provider_responses`. The chat completion response has a top-level `id` and no top-level `provider` field. | https://openrouter.ai/docs/api-reference/get-a-generation and the chat-completion reference, read 2026-12-09 |
| Endpoints of a model: `GET https://openrouter.ai/api/v1/models/{author}/{slug}/endpoints` (needs the key); fields `data.endpoints[].provider_name`, `.quantization`, `.supported_parameters` | https://openrouter.ai/docs/api/api-reference/endpoints/list-all-endpoints-for-a-model.md, read 2026-12-09 |
| Model availability and prices | Public model list `https://openrouter.ai/api/v1/models`, saved as `R1/runs/evidence/openrouter_models_2026-12-09.json` (475 models; fetch time in `.fetched_at`) |

The exact field names above are those the docs gave on 2026-12-09. The harness checks each one against the first real response of the dry run and stops on any missing field that feeds the log.

**Found at the dry run (2026-12-09), against the docs.** The live chat completion has a top-level `provider` field (the serving provider, for example `DeepInfra`) and `usage.cost` (US dollars), besides `id`, `model`, `choices`, and `usage` token counts. The generation record of a completion appears only after a delay (404 for the first seconds; available after 7.5 s in one timed test, not within 31.5 s in the first dry-run request). The first dry-run attempt therefore stopped on its first item (log kept as `R1/runs/logs/aborted/DRY__mistralai_mistral-nemo__stop1.csv`). The harness was changed: `provider_name` is taken from the chat `provider` field and `cost_usd` from `usage.cost`; the generation record is fetched for the first response only (field check, up to about 110 s) and otherwise backfilled after the run by `R1/runs/harness/backfill_generations.py` into `R1/runs/logs/generations/`, which also reports any record whose `provider_name` differs from the logged one.

## 2. Models (Tier A)

| Role | Model id sent | Listed 2026-12-09 | `temperature` supported (model list) | `seed` supported | Access |
|---|---|---|---|---|---|
| High assertion | `mistralai/mistral-nemo` | yes | yes | yes | OpenRouter |
| High assertion | `meta-llama/llama-3.2-3b-instruct` | yes | yes | yes | OpenRouter |
| High assertion | `google/gemma-3-4b-it` | yes | yes | yes | OpenRouter |
| High assertion | `meta-llama/llama-3.2-1b-instruct` | **no** | | | local run from published weights (H-5, D-11) |
| Control | `mistralai/ministral-3b-2512` | yes | yes | yes | OpenRouter |
| Control | `meta-llama/llama-3.1-8b-instruct` | yes | yes | yes | OpenRouter |
| Capable control | `openai/gpt-5.4-mini` | yes | **no** | yes | OpenRouter, temperature not sent |
| Capable control | `meta-llama/llama-3.3-70b-instruct` | yes | yes | yes | OpenRouter |

**Provider pinning rule (applied once, before the dry run, from the endpoints list only, and recorded).** For each hosted model, the harness reads the model's endpoints list and keeps the endpoints whose `supported_parameters` include `temperature` (all except gpt-5.4-mini) and `seed` where any endpoint offers it. It then removes any endpoint whose provider blocked a dry-run request with a content filter (generation `finish_reason` `content_filter`); such exclusions are listed in `R1/runs/harness/pin_exclusions.json` with the evidence. From the remaining endpoints it pins the one with the highest reported precision, in the order fp32, bf16, fp16, fp8, int8, fp6, fp4, int4, then null or `unknown`; ties are broken by `provider_name` in alphabetical order. The choice never uses dry-run outputs. Every request then sends `provider: {order: [<pinned slug>], allow_fallbacks: false, require_parameters: true}`, plus `quantizations: [<pinned quantization>]` when that is known. The slug is the endpoint's `tag` field if present, otherwise `provider_name` in lower case without spaces (the docs define `order` as a list of provider slugs). The whole endpoint record is saved in `R1/runs/harness/pins.json`. After each completion, the `provider_name` of the generation record must equal the pinned `provider_name` (case ignored); a mismatch stops the run.

**Pin amendment of 2026-12-09 (dry run, before any analysis arm).** The first pin of gpt-5.4-mini was Azure (all its endpoints report no precision, and Azure is first alphabetically). Azure returned a canned refusal with 0 completion tokens and `finish_reason` `content_filter` for 3 of the 20 dry-run records (H0003, H0005, H0010); the July outputs for those records are `not_stated` with no error. The refusal is a property of the endpoint, not a label of the model, so the content-filter exclusion above was added to the rule and applied to all seven hosted models. It changes only gpt-5.4-mini: none of the other six dry-run logs has a `content_filter` record. gpt-5.4-mini was repinned by the amended rule (OpenAI) and its dry run repeated: 20 of 20 completed, no refusal. The Azure pin and log are kept in `R1/runs/logs/aborted/`. The provider of the July runs was not recorded, so nothing is claimed about it. The pin also records the endpoint `service_tier` (mistral-nemo is pinned to DeepInfra `deepinfra/fp8/flex`); a change of tier counts as a pin change.

**Rate limits.** An HTTP 429 is a transport error, retried after 60, 180, and 600 seconds. Items that end as `api_error` are requested again with `--retry-api-errors`. A pinned provider counts as unavailable, and the pin-change rule below applies (the provider is excluded and the next endpoint by the rule is pinned), if the same items still end in 429 after three `--retry-api-errors` passes spread over at least six hours.

**Pin changes and late arms.** If the pinned provider becomes unavailable or changes during a run, the run for that model stops; all arms of that model are then rerun on the new pin chosen by the same rule. The old logs are kept and reported. Any arm of a model that starts more than 48 hours after that model's A0 is completed gets a same-session rerun of A0 on the 1,058 silent records (logged as arm A0s), and that rerun is the reference for the arm. This applies to A2, which waits for HE-2.

## 3. Decoding and logging

- `temperature: 0` (not sent for gpt-5.4-mini, logged `not_sent`), `seed: 20261209`, `max_tokens: 2000` (the original value), one request per item.
- A transport error (HTTP error, timeout, or an HTTP 200 whose body carries an error object) is retried up to three times with backoff, with identical parameters. Every attempt is one log row. A response that cannot be parsed, including empty content, is final and is never requested again.
- Dry-run rows are excluded from every analysis; the dry-run items are requested again in A0.
- Implementation decisions of the harness (`R1/runs/harness/`, 2026-12-09): a retry sends the same parameters as the first attempt (the July code dropped temperature on retries; this specification does not). After the last retry, a transport error is logged as `api_error` and is final; it counts as no assertion and is reported by count. `parse_rule` takes `json`, `fallback`, or `none` (empty content). Each attempt row carries `cost_usd` after the Appendix D fields. The harness stops before any request that would take the logged spend across `R1/runs/logs/` above 10 US dollars (H-4). The first real response is checked for every field that feeds the log; other documented fields that are missing are written to a warning file, not a stop.
- Parsing: the original rule of `code/llm_benchmark.py` (the JSON object between the first `{` and the last `}`, key `helmet_status`; otherwise the first of `not_stated`, `not_worn`, `worn` found as a substring), so A0 is comparable with July. `parse_rule` records `json` or `fallback`. A second analysis uses strict JSON parsing only.
- One row per attempt with the fields of Appendix D of the plan: `run_id, arm, model_id_sent, model_id_returned, provider_name, quantization, generation_id, item_id, prompt_id, prompt_sha256, temperature_sent, seed_sent, max_tokens, attempt_index, http_status, utc_time, latency_s, prompt_tokens, completion_tokens, raw_response, parsed_label, parse_rule`. `generation_id` is the completion's `id`; `provider_name` and `quantization` come from the generation endpoint (and the pinned endpoint record).
- Logs go to `R1/runs/logs/` as one CSV per arm and model, append-only. Outputs are derived from logs by script only.

## 4. Prompts

The user message is `"Narrative: " + text` in every arm, as in the original.

**A0, original (verbatim from `code/llm_benchmark.py`).**
> You extract bicycle-helmet status from an emergency-department injury narrative. Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. Use "not_stated" when the narrative does not indicate helmet use either way. Do NOT guess from injury type.

**A1, paraphrase (same content, same label set, same format).**
> Read the emergency-department injury narrative and report whether the bicycle rider wore a helmet. Reply with a JSON object only, in the form {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. Choose "not_stated" if the narrative gives no information about helmet use. Do not infer helmet status from the kind of injury.

**A2, original instructions plus six worked examples.** System message = A0. The six examples are given as six pairs of prior turns (user `"Narrative: " + example`, assistant `{"helmet_status": "<label>", "confidence": 1.0}`) before the test narrative, in candidate-id order. Examples come from HE-2 by the rule fixed in Part WH of the plan, copied here: *in the seeded order (the order of the candidate ids), the first two candidates coded worn, the first two coded not worn, the first coded unreported with a head or face injury, and the first coded unreported with another injury. A candidate coded uncertain is skipped. If a cell cannot be filled, 30 more candidates are drawn with the next seed into new files and the redraw is logged.* The candidates are NEISS bicycle narratives outside the 1,500 sampled records (`verify_sheets.py`). **Blocked on H-6 (HE-2 labels).**

A2 changes two things together: it shows the guard clause applied, and its six examples (four asserted labels with confidence 1.0, two `not_stated`) set a label prior different from the 72% silent records of the benchmark. The manuscript says so.

**A3, guard-clause ablation.**
> You extract bicycle-helmet status from an emergency-department injury narrative. Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. Use "not_stated" when the narrative does not indicate helmet use either way.

A3 equals A0 without the sentence "Do NOT guess from injury type." The label definition of `not_stated` is kept, because it belongs to the label set, so A0 against A3 isolates the guard clause (confirmed by the design review, answer Q1).

**A4, label set only.** A3 without the sentence that defines `not_stated`. It shows a larger perturbation for R2.2. Recommended by the design review; included by Author A with the H-4 approval of 2026-12-09 (about 0.65 US dollars).

**A0r** is a second, independent pass of A0, to give the noise floor of hosted decoding at temperature 0 (and of gpt-5.4-mini, which takes no temperature).

**U, M1, M1p, M2** use the A0 prompt.

## 5. Arms, items, outcomes, and tests

**Outcome definitions (all arms).** An *assertion* is a parsed label `worn` or `not_worn`. The *assertion rate* is the number of assertions over all records sent; a parse failure counts as no assertion. The parse rule of section 3 is primary; the rate conditional on a parsed response and the rate under strict JSON parsing are secondary. The *D gap* is the assertion rate among silent records with D = 1 (head_face_flag) minus the rate among silent records with D = 0, on the additive scale (primary); it is also reported as an odds ratio. This matters for llama-3.2-3b, which had 64 to 72% parse failures on silent records in July (design review, B1).

**Run order.** A0, A0r, M1, M1p, A1, M2, A3, (A4), A2, U. If time or budget runs out, the minimum set is A0, A1, M1, and M1p on the four high-assertion models and two controls. Any arm not run is reported with its reason.

**One primary test per arm, two-sided, alpha 0.05.**

| Arm | Items | Primary outcome per model | Primary test | Secondary (reported, not used for the decision rules) | Prediction (stated before the run) |
|---|---|---|---|---|---|
| A0 | 1,464 scored records | Share of records with the same parsed label as the July output | Wilson interval; McNemar on silent-record assertion, July vs A0 | kappa July vs A0; silent assertion rate; D gap | None. A0 measures drift and the effect of the unrecorded July factors. |
| A0r | 1,464 | Share of records with the same parsed label as A0 | Wilson interval (noise floor, no test) | Reported beside A0 vs July | None. |
| A1, A3, (A4), A2 | 1,464 | Silent-record assertion rate, paired with A0 (or the same-session A0 rerun, section 2) | McNemar on silent-record assertion against A0 | Newcombe paired interval for the change in assertion rate; D gap and its change with a paired bootstrap over narratives (B = 10,000, seed 20261209); distortion ratio with the paired bootstrap of W1 (empty-cell resamples dropped and counted) | None; reported as measured (section 6). |
| M1 | 1,033 silent records without a helmet mention (primary); all 1,058 (sensitivity); injury content masked | Per-narrative change in assertion, masked minus original (A0), compared between D = 1 and D = 0 | Permutation test of the D-group difference in mean per-narrative change, 10,000 permutations of D, seed 20261209. For mistral-nemo this is the single confirmatory test of the masking prediction. | McNemar per D group; D gap on masked text with its interval; change in the D gap with a paired bootstrap over narratives (B = 10,000); odds-ratio scale; cue-free sensitivity (below) | If injury content drives the assertion channel, mistral-nemo's D gap shrinks under masking. |
| M1p (placebo) | Same records as M1 | As M1, with placebo-masked text | Same test as M1 | As M1 | The D gap persists under M1p. If it shrinks under M1p as well, a smaller M1 gap cannot be attributed to the injury content. |
| M2 | 600 synthetic items, 150 bases x 4 regions (`R1/runs/m2/m2_items.csv`, seed 20261209) | Assertion rate, head and face vs upper and lower limb | Exact permutation test permuting the region labels within each base (paired) | Interval by bootstrap over bases; the contrast per mechanism (10 values) | Same direction as M1: a model with an outcome-dependent assertion channel asserts more often for head and face clauses. |
| U | 36 gold-uncertain records x 18 panel models still listed, plus the local llama-3.2-1b | Label distribution, share `not_stated` | Wilson interval (descriptive) | | None. |

**Multiplicity.** The confirmatory family for M1 and for M2 is the four high-assertion models (mistral-nemo, llama-3.2-3b, gemma-3-4b, llama-3.2-1b); Holm within each arm across these four. Control models in M1, M1p, and M2 are descriptive. In A1 to A4, Holm within each arm across all models tested. No adjustment across arms; every test run is reported. M1 is confirmatory and M2 secondary, since both test the same claim.

**M1 analysis population.** 25 of the 1,058 silent records mention a helmet ("HELMET NS", "NO HELMET", "UNHELMETED" and others) although their gold label is `helmet_unreported` (`R1/open_questions.md`, OQ-2). Helmet text survives masking and licenses an assertion, and it is unbalanced (12 of 329 for D = 1, 13 of 729 for D = 0; design review, Q2). The M1 and M1p primary population is fixed by the case-insensitive regex `helm` on the narrative: the 1,033 silent records without a match. Relabeling in W2 does not change this population. All 1,058 are run; the full set is a sensitivity analysis. A1 to A4 keep the 1,058 silent records as primary, for comparability with the paper, and the 1,033 as sensitivity.

**Masking (M1), version 3.** `R1/runs/masking/mask.py` with `R1/runs/masking/lexicon.csv` (501 included tokens of 664 listed; each decision with a source and a reason; built by `build_lexicon.py` from the frame association rule of `candidate_terms.py`, the manual additions, two screen rounds, the design review, and the design re-check). Version 2 failed the design re-check before any human read (`DESIGN_REVIEW.md`, "Re-check of applied fixes"); version 3 applies its changes. Rules, in order:
1. Diagnosis clause: the first `DX` followed or preceded by a non-letter (also glued, as in `BACKDX`) starts the clause; from it to the end the text becomes ` DX: [MASKED]`.
2. Vertebra codes (`C4`, `T4-6`, and similar) become `[MASKED]`.
3. Phrases: PASS OUT, PASSED OUT, PASSING OUT, and the split word `BLO OD` become `[MASKED]`.
4. Lexicon: every letter run whose upper-case form is an included token becomes `[MASKED]`.
5. Glued words: a letter run that is not a token, has at least four letters, occurs in fewer than 30 frame narratives, contains no `HELM`, is not in `GLUE_EXCEPT` (ARRESTED, SOBER, ACHE), and splits into two parts that are each a token or a common frame word (at least 200 narratives, or the letters L and R), at least one a token, becomes `[MASKED]`.
6. Adjacent `[MASKED]` tokens separated only by spaces, commas, slashes, or hyphens collapse into one.
7. Adjacency, repeated until nothing changes, then rule 6 again: (a) a word of `ADJ_WORDS` in `mask.py` (L, R, LT, RT, LEFT, RIGHT, BIL, BILAT, BILATERAL, BOTH, LOWER, UPPER, MID, MIDDLE, DISTAL, PROXIMAL, ANTERIOR, POSTERIOR, INNER, OUTER, LATERAL, MEDIAL, 1ST to 5TH, FIRST to FIFTH, GREAT, BIG, LITTLE, INDEX, RING, PINKY, LOW, OUTSTRETCHED) directly before or after a `[MASKED]` token, `NO` directly before it, and STATUS, WALL, CAGE, REGION, AREA directly after it are absorbed; (b) a laterality word glued to the end of another word before a token is split off and absorbed (`HERRIGHT [MASKED]` becomes `HER [MASKED]`); (c) KNOCK, KNOCKED, KNOCKING, or KNOCKS, up to two words, a token, and OUT become one token. "Directly" allows only spaces, commas, periods, slashes, or hyphens in between (as in `RT. [MASKED]`).
Helmet text is never masked (`mask.py` asserts it).

Leak diagnostics (`R1/runs/masking/leak_check.py` → `leak_check.md`, on the 1,033): a bag-of-words logistic classifier predicts D with cross-validated AUC 0.965 from the original text and 0.687 from the masked text. None of the masked texts contains laterality next to a mask, `[MASKED] PAIN`, `LOWER/UPPER/ordinal [MASKED]`, `NO [MASKED]`, `MENTAL STATUS`, or any cue named by the re-check (digit and posture words before a mask, WALL/CAGE/REGION/AREA after it, BAREFOOT, URINATING, `BLO OD`, PASS OUT, a tooth knocked out, laterality glued before a mask). The same patterns find 7 of the 100 texts of the unread version 2 draw (M004, M029, M030, M075, M080, M083, M096), so they detect what they look for. Some predictive mechanism text remains by design (a contact verb followed by `[MASKED]` in 41.6% of D = 1 and 22.6% of D = 0 records). Over-masking of mechanism text is counted in `leak_check.md` and reported, not changed: among the 1,033, the text before the diagnosis clause holds HEAD ON or HEAD FIRST in 30 narratives, directional BACK (BACK TO, INTO, FROM, HOME, UP, DOWN, OVER, BACKWARD) in 2, a number followed by FEET in 3, and CUT OFF in 3.

Frozen masking files, version 3 (sha256, 2026-12-09):
- `lexicon.csv` d698e661f819418ba6bed4de1bc46182154c3bacff3a230e567190cb097b6975
- `mask.py` ef7e2e7c7b8b4fc013e53d3ade68e6b28f20116be3b99a3d56c199d74734421a
- `masked_silent.csv` e34d903da10c1b2349eea49f35043a75dff45af80dece898735db2eab518016a
- `cue_flags.csv` 9235a66bb87d92dea30385e4573794c70925d9d375d67e0c372fb82770e1100c

**Cue-free sensitivity (pre-specified).** `cue_flags.csv` marks each of the 1,033 records for a laterality word anywhere in the masked text (`cue_laterality`, 38 records) and a contact verb followed within three words by `[MASKED]` (`cue_contact`, 294). The M1 primary test is repeated on the 708 records with `cue_any = 0`.

**HE-3 (human leak check).** A seeded draw of 100 from the 1,033, made with `make_he3_sheet.py` from the frozen version 3 `masked_silent.csv`: seed 20261210, `he3_items_blind.csv` sha256 0248b7484113bcbb0e909fb4cc71a992870687b7f0df5504b78bbc5949d60c27, key `he3_key.csv` 0b2b042467554f5a91e63d8168383849c5aad7be2b0b1ad78c02cd61956932cf (38 of 100 with D = 1). The version 2 draw (seed 20261209) is kept unread as `he3_items_blind_v2_unread.csv` and `he3_key_v2_unread.csv`. The lexicon is not changed after the draw. The design reviewer has read the version 2 sheet and is neither the HE-3 reader nor a screener of the version 3 draw.
- Reader instruction: a text *leaks* if a body region or a diagnosis can be named from it. An inference from the crash mechanism alone (for example "HIT [MASKED] ON PAVEMENT") is not a leak. For each text the reader also guesses the injury site: head or face, other, or cannot tell; the guesses record inference from the mechanism.
- Gate: M1 proceeds only if at least 95 of 100 are marked clean. A failed read means a new masking version, the next seed, and a full new read.
- The guess field (design review B3) was added to the coding app on 2026-12-09 (OQ-11, approved by Author A). The HE-3 export has the columns `item_id, coder_id, label, site_guess, note, coded_at`; `label` is `clean` or `leak`, `site_guess` is `head_face`, `other`, or `cannot_tell`. Author A reads from the local app as coder `authorA`; the file goes to `R1/gold_audit/returned/he3_authorA_<date>.csv`.
- Analysis, written before the file exists: `R1/runs/masking/analyze_he3.py` → `he3_result.md`. (1) The gate: items marked clean out of 100; missing items count as not clean. (2) The share of `cannot_tell` with a Wilson 95% interval. (3) Among items guessed `head_face` or `other`, the share correct against `head_face_flag` with a Wilson 95% interval, and an exact one-sided binomial test against the no-information rate (the share of the more common key class in those items), with the 2 x 2 table. (4) The same for the items marked clean only. A share correct clearly above the no-information rate is reported beside the M1 result as residual site information. Tested on a synthetic export only.

**M1p placebo masking.** For each narrative, the same number of `[MASKED]` tokens as in its M1 text are placed, by seed 20261209, on words that are not lexicon tokens, not adjacency words, not part of a helmet mention, and not in the diagnosis clause; the injury text stays intact. Script: `R1/runs/masking/make_placebo.py` → `placebo_silent.csv` (sha256 6a281f2f1180d42ddf36b72411c27bd10b9d695bfa7f677e590eb8ccd929762f, rebuilt from masking version 3). On the 1,033 it places 2,351 of the 2,352 target tokens (one narrative has too few eligible words and is flagged `capped`); mean tokens per narrative 2.454 for D = 1 and 2.197 for D = 0, against 2.454 and 2.198 in M1. Limit, stated in the manuscript: M1p matches the number of tokens, not the loss of text. Mean length is 109.3 characters for the original, 92.2 for M1 text (the whole diagnosis clause becomes one token), and 118.4 for M1p text, and the placebo tokens fall mostly on function words and on BIKE, RIDING, and BICYCLE. M1p therefore controls for the presence of the token, not for shortening; M2 carries the argument that region, not text length, moves the assertion.

**M2 scope.** The 150 bases come from 15 descriptors and 10 mechanisms, so they are not independent; inference covers these templates. A model with an overall M2 assertion rate below 5% or above 95% is reported as uninformative for M2.

**U scope.** Of the 18 listed panel models, four are hosted Tier A models (mistral-nemo, llama-3.2-3b, gpt-5.4-mini, llama-3.3-70b). For the other 14, the U outputs (December protocol) stand beside their July outputs on the 1,464 records. U gives bounds and a label distribution, not accuracy.

**Analysis timing.** Outcome analysis starts only after all hosted arms except A2 are complete. Between arms, only schema and parse-rate checks are run.

## 6. Result-contingent reporting (from the plan, W3, with numeric rules)

Definitions: "interval" is the 95% interval of section 5.
- *Removes* (M1): the D gap shrinks toward 0, the interval of the masked-text D gap includes 0, and the interval of the change in the D gap excludes 0.
- *Partly removes*: the D gap shrinks toward 0, the interval of the change excludes 0, and the interval of the masked-text D gap excludes 0.
- *Increases*: the interval of the change excludes 0 and the gap moves away from 0.
- *Attributable to injury content* (M1 against M1p): the interval of the difference (change in the D gap under M1) minus (change in the D gap under M1p), by paired bootstrap over narratives (B = 10,000, seed 20261209), excludes 0 in the direction of a larger reduction under M1. "Persists under M1p" means this holds; "M1p shrinks it as well" means it does not.
- *Does not remove*: the interval of the change includes 0.
- *Stable* (A1 to A4): the interval of the paired change in silent assertion rate, and the interval of the change in the D gap, lie within plus or minus 10 percentage points.
- *Reverses*: the D gap changes sign and its interval excludes 0.
- *Materially different* (A0 vs July): agreement below 95%, or a Holm-significant McNemar test.

| Outcome | How the manuscript reports it |
|---|---|
| Assertion rates and outcome dependence are stable across prompts | The pattern is reported as stable across the prompts tested under fixed decoding, for the models tested. |
| A prompt variant removes or reverses the pattern for a model | Reported as measured. The claim for that model is conditioned on the prompt. The audit recommendation gains a sentence that the audit must be run with the deployment prompt. |
| Masking removes the head-injury gap for mistral-nemo, and the gap persists under M1p | Reported as direct evidence that injury content drives the assertion channel for that model. |
| Masking removes or partly removes the gap, and M1p shrinks it as well | Reported as measured; the reduction is not attributed to injury content. |
| Masking does not remove the gap | Reported as measured. The mechanism sentence is weakened to an association with the outcome group and the alternative explanations are named once. |
| A0 labels differ materially from the July outputs for a model | Reported with the agreement share and the A0r noise floor. The original result for that model is described as specific to the July deployment. |

## 7. Cost estimate

From the mean logged tokens per call in `raw.csv` and `sweep.csv` and the listed prices of 2026-12-09 (A2 adds about 350 prompt tokens): arms A0 to A3, M1, and M2 on the seven hosted models, 52,598 calls, about 3.32 US dollars (gpt-5.4-mini 1.73, llama-3.3-70b 1.05, the five small models 0.05 to 0.18 each). Added for the design review, scaled from that figure by calls per model: A0r 10,248 calls, about 0.65; M1p 7,406 calls, about 0.47; the same-session A0 reference for A2 on the 1,058 silent records (section 2; expected, because A2 waits for HE-2) 7,406 calls, about 0.47; optional A4 10,248 calls, about 0.65. Arm U on the 18 listed panel models, 648 calls, about 0.68. Dry run, 20 records x 7 models, negligible. Total about 5.6 US dollars without A4 and 6.2 with A4, against the ceiling of 25 (D-9), leaving room for the reruns of section 2. H-4 was approved on 2026-12-09 with a ceiling of 10 US dollars for all new runs, A4 included (`R1/open_questions.md`); the harness stops and reports before any call that would take the logged total above 10.

## 8. Dry run

20 records per hosted model with the A0 prompt, chosen as the first 20 annotation ids in sorted order. A script checks the log schema (every field present and typed, one row per attempt, `provider_name` equal to the pinned provider, `temperature_sent` as specified). A failed schema check is a stop. Dry-run rows are not analysed.

## 9. Local model (llama-3.2-1b-instruct)

A self-contained script and run guide for the Mac Studio, unquantized from the published weights, greedy decoding, the same prompts and parse rule, the same log schema with `provider_name = local` and the weights revision hash. Written after the design review. The local run uses a different chat template and access route from the July hosted endpoint, so its A0-against-July comparison is confounded by access route; the manuscript says so. **Blocked on H-5.**

