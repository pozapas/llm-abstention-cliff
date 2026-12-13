# W3 run harness

Implements `R1/runs/RUN_SPEC.md` sections 2, 3, 4, 5, 8, 9. Python 3.13, standard library only (the tests also read the saved model list and the data CSVs).

## Files
- `run_w3.py` run one arm for one model. Default transport `fake` (no network, no key).
- `check_schema.py` validates log CSVs (spec section 8). Exit 0 pass, 1 fail.
- `local_llama1b.py` local Llama-3.2-1B-Instruct run.
- `test_harness.py` offline tests: `python test_harness.py`.
- `pins.json` (created by the first real run), `a2_examples.csv` (to be created from HE-2, columns `candidate_id,narrative,label`; exactly 2 worn, 2 not_worn, 2 not_stated).

## Run
```
python run_w3.py --arm DRY --model mistralai/mistral-nemo                 # fake transport, writes harness/fake_out/
python run_w3.py --arm A0 --model mistralai/mistral-nemo --transport openrouter --i-have-approval
python check_schema.py ../logs/A0__mistralai_mistral-nemo.csv
```
Arms: A0 A0r A1 A2 A3 A4 M1 M1p M2 U DRY. Options: `--limit N`, `--workers N` (default 1), `--retry-api-errors`, `--spend-limit` (default 10.00), `--run-id`, `--logs-dir`, `--pins-file`.
Logs: `R1/runs/logs/<arm>__<model-slug>.csv` (slug = id with `/` replaced by `_`), append-only, resumable: rerunning the same command skips items that have a final row.
Item sources: A-arms, DRY and U from `release/data/helmet_gold_1500.csv` (the frozen copy of the gold file; selection = the one in `code/llm_benchmark.py`: gold in worn/not_worn/unreported, non-empty narrative; 1,464 records, same ids as July `raw.csv`); M1, M1p, M2 from the frozen files in `masking/` and `m2/`.

## Approval gate
`--transport openrouter` is refused (exit 2) without `--i-have-approval` and without `OPENROUTER_API_KEY` in the environment. The key is read from the environment only inside `OpenRouterTransport`; no `.env` is opened; error text is passed through `redact()`. The fake transport writes to `harness/fake_out/` so it can never pollute the real `pins.json` or `R1/runs/logs/`.
Spend guard: before every request (retries included) the total `cost_usd` over all `*.csv` in the logs directory (tokens x listed price from `evidence/openrouter_models_2026-12-09.json` where `cost_usd` is empty) plus a conservative estimate for the next request (prompt chars / 2.5 tokens, plus 2000 completion tokens at the listed completion price) is compared with 10.00 USD; if it would be exceeded nothing is sent, the total is printed, exit code 4.

## Log
Appendix D fields (22) plus `cost_usd` (generation `total_cost`, else tokens x price, else empty). Failed attempts: `raw_response` = `[transport_error] ...`, `parsed_label` empty, except the last allowed attempt which gets `api_error` (final). A completed attempt always has a non-empty `parsed_label` (`parse_error` if unparsable; a JSON empty-string label is logged `(empty_string)`). `prompt_sha256` hashes system text plus A2 shots, not the narrative.

## Not tested (needs the real API)
- Field names and shapes of the endpoints list, chat response, and `/generation` (spec section 1 says the harness stops on the first response lacking a documented field; `check_first_response` is only tested against the fake).
- `provider.order` takes `provider_name` as sent; if OpenRouter wants a slug/tag instead, requests fail or ignore it. `allow_fallbacks:false` plus `require_parameters:true` behaviour.
- Generation metadata availability delay (6 tries, 1.5 s steps, then `None`); five consecutive misses stop the run.
- `OpenRouterTransport` error mapping (HTTPError, timeout, non-JSON), real latencies, whether gpt-5.4-mini returns empty content at max_tokens 2000.
- `local_llama1b.py` model loading and generation (no torch/transformers run here); only its logging path is tested with a stub generator.
- Multi-worker mode is exercised lightly (no test with `--workers > 1` against failures).

## Changes after design decisions (2026-12-09)
- Pin stores the whole endpoint record plus `slug`; requests send `provider.order:[slug]` (`tag` if present, else provider_name lower-cased without spaces) and `provider.quantizations:[q]` when q is known. The generation `provider_name` must equal the pinned `provider_name` case-insensitively, else the run stops.
- Arm `A0s`: A0 prompt on the 1,058 silent records (same-session reference for A2 and for arms started more than 48 h after A0).
- First response: only fields that feed the log are required (chat `id`, `choices`, `usage` tokens; generation `provider_name`). Other missing documented fields go to `<logs-dir>/field_check_<model-slug>.txt` as a warning.
- `--env-file PATH`: if `OPENROUTER_API_KEY` is unset, only that line is read from the dotenv file (never printed or logged). Tested with a temporary file only.
- Every run prints the logged spend total over the logs directory (4 decimals), also after a stop.
