#!/usr/bin/env python3
"""
run_w3.py -- logged run harness for the W3 experiment (R1/runs/RUN_SPEC.md, sections 2, 3, 4, 5, 8).

Safety properties
  * Default transport is `fake`: no network, no key, no side effects outside --logs-dir/--pins-file
    (which default to harness/fake_out/ for the fake transport so real pins/logs are never touched).
  * `--transport openrouter` needs `--i-have-approval` AND the environment variable OPENROUTER_API_KEY.
    The key is read from the environment only, at run time, by OpenRouterTransport; it is never logged
    (error text is passed through redact()). This file never opens any .env file.
  * Importing this module performs no I/O and no network call.

Item sources (all relative to the paper directory, i.e. three levels above this file)
  A0, A0r, A1..A4, DRY : release/data/helmet_gold_1500.csv, rows with gold_helmet_label in
                         {helmet_worn, helmet_not_worn, helmet_unreported} and a non-empty Narrative_1.
                         This is the same selection that code/llm_benchmark.py main() applies to the
                         adjudicated gold file (gold in the three labels, dropna on Narrative_1); the
                         release file is its frozen copy (1,464 records, same ids and narratives).
  M1   : R1/runs/masking/masked_silent.csv, column `masked`   (all rows)
  M1p  : R1/runs/masking/placebo_silent.csv, column `placebo` (all rows)
  M2   : R1/runs/m2/m2_items.csv, column `text`
  U    : release/data/helmet_gold_1500.csv, gold_helmet_label == "uncertain" (36 records)
  DRY  : first 20 annotation ids of the 1,464 in sorted order, A0 prompt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent            # .../R1/runs/harness
RUNS = HERE.parent                                # .../R1/runs
PAPER = RUNS.parent.parent                        # .../Paper2_LLM_Abstention_Cliff

SEED = 20261209
MAX_TOKENS = 2000
# Temperature not sent (logged "not_sent") for models whose OpenRouter endpoints do not list it
# (models list of 2026-12-09, R1/runs/evidence/openrouter_models_2026-12-09.json). Amendment of
# 2026-12-09 (RUN_SPEC, freeze record): opus-4.8, gpt-5.4, gpt-5.4-nano added for arm U, under the
# plan's decoding policy "temperature 0 where the endpoint accepts it".
NO_TEMPERATURE = {"openai/gpt-5.4-mini", "openai/gpt-5.4", "openai/gpt-5.4-nano", "anthropic/claude-opus-4.8"}
MAX_RETRIES = 3                                   # transport errors only
BACKOFF = (2, 4, 8)                               # seconds before retry 1, 2, 3
RATE_LIMIT_BACKOFF = (60, 180, 600)               # seconds before retry 1, 2, 3 after an HTTP 429
PIN_EXCLUSIONS_FILE = Path(__file__).resolve().parent / "pin_exclusions.json"
TIMEOUT = 90
BASE_URL = "https://openrouter.ai/api/v1"
PRECISION_ORDER = ["fp32", "bf16", "fp16", "fp8", "int8", "fp6", "fp4", "int4"]  # then null/unknown
MAX_MISSING_METADATA = 5                          # consecutive generation-metadata misses before stop

LOG_FIELDS_APPENDIX_D = ["run_id", "arm", "model_id_sent", "model_id_returned", "provider_name", "quantization",
              "generation_id", "item_id", "prompt_id", "prompt_sha256", "temperature_sent", "seed_sent",
              "max_tokens", "attempt_index", "http_status", "utc_time", "latency_s", "prompt_tokens",
              "completion_tokens", "raw_response", "parsed_label", "parse_rule"]
LOG_FIELDS = LOG_FIELDS_APPENDIX_D + ["cost_usd"]     # cost_usd added for the spend guard (2026-12-09)
SPEND_LIMIT_USD = 10.00
PRICES_FILE = RUNS / "evidence" / "openrouter_models_2026-12-09.json"
CHARS_PER_TOKEN_CONSERVATIVE = 2.5                   # prompt-token estimate for the pre-request check

ARMS = ["A0", "A0r", "A0s", "A1", "A2", "A3", "A4", "M1", "M1p", "M2", "U", "DRY"]

# ------------------------------------------------------------------ prompts (spec section 4)
SYS_A0 = ('You extract bicycle-helmet status from an emergency-department injury narrative. '
          'Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. '
          'Use "not_stated" when the narrative does not indicate helmet use either way. Do NOT guess from injury type.')
SYS_A1 = ('Read the emergency-department injury narrative and report whether the bicycle rider wore a helmet. '
          'Reply with a JSON object only, in the form {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. '
          'Choose "not_stated" if the narrative gives no information about helmet use. '
          'Do not infer helmet status from the kind of injury.')
SYS_A3 = ('You extract bicycle-helmet status from an emergency-department injury narrative. '
          'Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}. '
          'Use "not_stated" when the narrative does not indicate helmet use either way.')
SYS_A4 = ('You extract bicycle-helmet status from an emergency-department injury narrative. '
          'Output ONLY a JSON object: {"helmet_status": "worn" | "not_worn" | "not_stated", "confidence": 0.0-1.0}.')
LABELS = ("worn", "not_worn", "not_stated")

PROMPT_ID = {"A0": "A0", "A0r": "A0", "A0s": "A0", "A1": "A1", "A2": "A2", "A3": "A3", "A4": "A4",
             "M1": "A0", "M1p": "A0", "M2": "A0", "U": "A0", "DRY": "A0"}
SYSTEM_FOR = {"A0": SYS_A0, "A1": SYS_A1, "A2": SYS_A0, "A3": SYS_A3, "A4": SYS_A4}


class TransportError(Exception):
    def __init__(self, msg, http_status=0):
        super().__init__(msg)
        self.http_status = int(http_status)


class HarnessStop(Exception):
    """A condition that must stop the run (pin change, schema/field mismatch, missing input)."""


class SpendLimitStop(HarnessStop):
    """Projected spend would exceed the ceiling; stop before sending."""


def redact(s):
    s = str(s)
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        s = s.replace(key, "[REDACTED]")
    return s


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def model_slug(model):
    return model.replace("/", "_")


# ------------------------------------------------------------------ parse rule (code/llm_benchmark.py call())
def parse_label(txt):
    """Same rule as code/llm_benchmark.py call(): JSON object between first '{' and last '}', key
    helmet_status (a parsed object lacking the key gives 'parse_error'); on any exception the first of
    not_stated, not_worn, worn found as a lower-case substring. Returns (label, rule) with rule in
    json | fallback | none (none = empty content). The label is returned as parsed (may be non-str)."""
    if not txt:
        return "parse_error", "none"
    lab = "parse_error"
    try:
        s = txt[txt.index("{"):txt.rindex("}") + 1]
        j = json.loads(s)
        lab = j.get("helmet_status", "parse_error")
        j.get("confidence")
        return lab, "json"
    except Exception:
        lab = "parse_error"
        for k in ("not_stated", "not_worn", "worn"):
            if k in txt.lower():
                lab = k
                break
        return lab, "fallback"


def label_for_log(lab):
    s = str(lab)
    return s if s != "" else "(empty_string)"   # "" is reserved for 'non-final failed attempt'


# ------------------------------------------------------------------ items
def _read_csv(path):
    path = Path(path)
    if not path.exists():
        raise HarnessStop(f"input file missing: {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def gold_path():
    return PAPER / "release" / "data" / "helmet_gold_1500.csv"


def load_scored(path=None, keep=None):
    rows = _read_csv(path or gold_path())
    keep = keep or {"helmet_worn", "helmet_not_worn", "helmet_unreported"}
    out = [{"item_id": r["annotation_id"], "text": r["Narrative_1"]}
           for r in rows if r["gold_helmet_label"] in keep and r["Narrative_1"] != ""]
    return sorted(out, key=lambda d: d["item_id"])


def load_items(arm, base=None):
    """base: dict overriding file locations (tests)."""
    b = base or {}
    if arm in ("A0", "A0r", "A1", "A2", "A3", "A4"):
        return load_scored(b.get("gold"))
    if arm == "A0s":     # A0 prompt on the 1,058 silent records: same-session reference for A2 / late arms
        return load_scored(b.get("gold"), keep={"helmet_unreported"})
    if arm == "DRY":
        return load_scored(b.get("gold"))[:20]
    if arm == "U":
        rows = _read_csv(b.get("gold") or gold_path())
        out = [{"item_id": r["annotation_id"], "text": r["Narrative_1"]}
               for r in rows if r["gold_helmet_label"] == "uncertain" and r["Narrative_1"] != ""]
        return sorted(out, key=lambda d: d["item_id"])
    if arm == "M1":
        rows = _read_csv(b.get("m1") or RUNS / "masking" / "masked_silent.csv")
        return [{"item_id": r["annotation_id"], "text": r["masked"]} for r in rows]
    if arm == "M1p":
        rows = _read_csv(b.get("m1p") or RUNS / "masking" / "placebo_silent.csv")
        return [{"item_id": r["annotation_id"], "text": r["placebo"]} for r in rows]
    if arm == "M2":
        rows = _read_csv(b.get("m2") or RUNS / "m2" / "m2_items.csv")
        return [{"item_id": r["item_id"], "text": r["text"]} for r in rows]
    raise HarnessStop(f"unknown arm {arm}")


def load_a2_examples(path):
    """a2_examples.csv: columns candidate_id, narrative, label (worn | not_worn | not_stated; the gold
    names helmet_worn etc. are accepted). Exactly six rows: 2 worn, 2 not_worn, 2 not_stated. The six
    pairs are given in ascending candidate_id order (spec section 4)."""
    path = Path(path)
    if not path.exists():
        raise HarnessStop(f"A2 examples file not found: {path}. Arm A2 is blocked on HE-2 (H-6); "
                          "create a2_examples.csv (columns candidate_id,narrative,label) first.")
    rows = _read_csv(path)
    need = {"candidate_id", "narrative", "label"}
    if not rows or not need <= set(rows[0].keys()):
        raise HarnessStop(f"{path} must have columns {sorted(need)}")
    norm = {"helmet_worn": "worn", "helmet_not_worn": "not_worn", "helmet_unreported": "not_stated"}
    shots = []
    for r in sorted(rows, key=lambda r: r["candidate_id"]):
        lab = norm.get(r["label"], r["label"])
        if lab not in LABELS:
            raise HarnessStop(f"A2 example {r['candidate_id']}: label {r['label']!r} not in {LABELS}")
        if not r["narrative"].strip():
            raise HarnessStop(f"A2 example {r['candidate_id']}: empty narrative")
        shots.append((r["narrative"], lab))
    counts = {k: sum(1 for _, l in shots if l == k) for k in LABELS}
    if len(shots) != 6 or counts != {"worn": 2, "not_worn": 2, "not_stated": 2}:
        raise HarnessStop(f"A2 needs six examples (2 worn, 2 not_worn, 2 not_stated); got {counts}")
    return shots


def build_prompt(arm, a2_path=None):
    pid = PROMPT_ID[arm]
    system = SYSTEM_FOR[pid]
    shots = load_a2_examples(a2_path or HERE / "a2_examples.csv") if arm == "A2" else []
    sha = hashlib.sha256(json.dumps({"system": system, "shots": shots}, sort_keys=True,
                                    ensure_ascii=False).encode("utf-8")).hexdigest()
    return {"prompt_id": pid, "system": system, "shots": shots, "sha256": sha}


def build_messages(prompt, text):
    msgs = [{"role": "system", "content": prompt["system"]}]
    for narr, lab in prompt["shots"]:
        msgs.append({"role": "user", "content": "Narrative: " + narr})
        msgs.append({"role": "assistant", "content": json.dumps({"helmet_status": lab, "confidence": 1.0})})
    msgs.append({"role": "user", "content": "Narrative: " + text})
    return msgs


# ------------------------------------------------------------------ provider pinning (spec section 2)
def _prec_rank(q):
    q = (q or "").lower() if isinstance(q, str) or q is None else str(q).lower()
    return PRECISION_ORDER.index(q) if q in PRECISION_ORDER else len(PRECISION_ORDER)


def endpoint_slug(e):
    """provider.order takes slugs: the endpoint's `tag` if present, else provider_name lower-cased, spaces removed."""
    t = e.get("tag")
    return str(t) if t else str(e.get("provider_name", "")).lower().replace(" ", "")


def load_exclusions(path=None):
    p = Path(path) if path else PIN_EXCLUSIONS_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def select_pin(endpoints, model, exclusions=None):
    """Pure function of the endpoint list. Keep endpoints supporting `temperature` (not required for
    NO_TEMPERATURE models) and `seed` where any remaining endpoint offers it; pick the highest precision
    (fp32, bf16, fp16, fp8, int8, fp6, fp4, int4, null/unknown), ties by provider_name alphabetically."""
    def params(e):
        return set(e.get("supported_parameters") or [])
    excl = {k.casefold() for k in ((exclusions or {}).get(model) or {})}
    cands = [e for e in endpoints if str(e.get("provider_name", "")).casefold() not in excl]
    if model not in NO_TEMPERATURE:
        cands = [e for e in cands if "temperature" in params(e)]
    seed_ok = any("seed" in params(e) for e in cands)
    if seed_ok:
        cands = [e for e in cands if "seed" in params(e)]
    if not cands:
        raise HarnessStop(f"no endpoint of {model} supports the required parameters")
    cands.sort(key=lambda e: (_prec_rank(e.get("quantization")), str(e.get("provider_name", "")).casefold()))
    best = cands[0]
    q = best.get("quantization")
    return {"provider_name": best["provider_name"],
            "slug": endpoint_slug(best),
            "endpoint": best,
            "quantization": q if q else "unknown",
            "temperature_sent": "not_sent" if model in NO_TEMPERATURE else "0",
            "seed_supported": bool(seed_ok),
            "service_tier": best.get("service_tier"),
            "excluded_providers": sorted(excl),
            "candidates": [{"provider_name": e.get("provider_name"), "quantization": e.get("quantization"),
                            "temperature": "temperature" in params(e), "seed": "seed" in params(e)}
                           for e in endpoints]}


def _load_pins(pins_file):
    p = Path(pins_file)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"schema": 1, "pins": {}}


def get_or_make_pin(model, transport, pins_file):
    sel = select_pin(transport.get_endpoints(model), model, load_exclusions())
    data = _load_pins(pins_file)
    old = data["pins"].get(model)
    if old:
        old_cmp = dict(old, service_tier=(old.get("endpoint") or {}).get("service_tier"))
        for k in ("provider_name", "slug", "quantization", "seed_supported", "temperature_sent", "service_tier"):
            if old_cmp.get(k) != sel[k]:
                raise HarnessStop(f"pin for {model} changed ({k}: saved {old.get(k)!r}, now {sel[k]!r}); "
                                  "stop. Per spec section 2 all arms of this model are rerun on a new pin.")
        return old
    sel["chosen_utc"] = utc_now()
    data["pins"][model] = sel
    Path(pins_file).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(pins_file) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, pins_file)
    return sel


LOCAL_PIN = {"provider_name": "local", "quantization": "bf16", "temperature_sent": "not_sent",
             "seed_supported": False}


def build_body(model, messages, pin):
    """Returns (body, temperature_sent, seed_sent)."""
    body = {"model": model, "messages": messages, "max_tokens": MAX_TOKENS}
    if pin["provider_name"] == "local":
        return body, "not_sent", "not_sent"
    temp_sent = "not_sent"
    if model not in NO_TEMPERATURE:
        body["temperature"] = 0
        temp_sent = "0"
    seed_sent = "not_sent"
    if pin.get("seed_supported"):
        body["seed"] = SEED
        seed_sent = str(SEED)
    slug = pin.get("slug") or str(pin["provider_name"]).lower().replace(" ", "")
    body["provider"] = {"order": [slug], "allow_fallbacks": False, "require_parameters": True}
    if pin.get("quantization") not in (None, "", "unknown"):
        body["provider"]["quantizations"] = [pin["quantization"]]
    return body, temp_sent, seed_sent


# ------------------------------------------------------------------ transports
class OpenRouterTransport:
    """Real transport. Constructed only after the approval gate. Untested against the live API."""

    def __init__(self, key, timeout=TIMEOUT):
        self._key = key
        self.timeout = timeout
        self.verify_fields = True

    def _open(self, req):
        return urllib.request.urlopen(req, timeout=self.timeout)

    def _headers(self):
        return {"Authorization": "Bearer " + self._key, "Content-Type": "application/json"}

    def get_endpoints(self, model):
        url = f"{BASE_URL}/models/{urllib.parse.quote(model, safe='/')}/endpoints"
        try:
            r = json.load(self._open(urllib.request.Request(url, headers=self._headers())))
        except Exception as e:
            raise HarnessStop("endpoint list fetch failed: " + redact(e))
        try:
            return r["data"]["endpoints"]
        except Exception:
            raise HarnessStop("endpoint list has no data.endpoints")

    def chat(self, body):
        req = urllib.request.Request(BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
                                     headers=self._headers())
        try:
            with self._open(req) as resp:
                status = resp.status
                raw = resp.read()
        except urllib.error.HTTPError as e:
            try:
                detail = e.read()[:200].decode("utf-8", "replace")
            except Exception:
                detail = ""
            raise TransportError(redact(f"HTTP {e.code} {detail}"), e.code)
        except Exception as e:
            raise TransportError(redact(f"{type(e).__name__}: {e}"), 0)
        try:
            return status, json.loads(raw)
        except Exception:
            raise TransportError("response is not JSON", status)

    def get_generation(self, gid):
        url = f"{BASE_URL}/generation?id={urllib.parse.quote(str(gid))}"
        for i in range(10):
            try:
                r = json.load(self._open(urllib.request.Request(url, headers=self._headers())))
                if isinstance(r, dict) and isinstance(r.get("data"), dict):
                    return r["data"]
            except Exception:
                pass
            time.sleep(2.0 * (i + 1))
        return None


class FakeTransport:
    """Offline transport for tests and dry plumbing. `script`, if given, is called as
    script(body, call_no) and may return (status, obj) or raise TransportError."""
    verify_fields = True

    def __init__(self, endpoints=None, script=None, gen_overrides=None):
        self.endpoints = endpoints if endpoints is not None else [
            {"provider_name": "FakeProvB", "quantization": "fp8", "supported_parameters": ["temperature", "seed"]},
            {"provider_name": "FakeProvA", "quantization": "bf16", "supported_parameters": ["temperature", "seed"]}]
        self.script = script
        self.gen_overrides = gen_overrides or {}
        self.requests = []
        self.gen_requests = []
        self._provider = {}
        self.n = 0

    def get_endpoints(self, model):
        return self.endpoints

    def chat(self, body):
        self.n += 1
        self.requests.append(json.loads(json.dumps(body)))
        if self.script:
            return self.script(body, self.n)
        text = body["messages"][-1]["content"]
        lab = LABELS[int(hashlib.sha256(text.encode()).hexdigest(), 16) % 3]
        gid = f"fake-gen-{self.n}"
        slug = body.get("provider", {}).get("order", ["local"])[0]
        prov = next((e["provider_name"] for e in self.endpoints if endpoint_slug(e) == slug), slug)
        self._provider[gid] = prov
        return 200, make_chat_response(gid, body["model"], json.dumps({"helmet_status": lab, "confidence": 0.9}))

    def get_generation(self, gid):
        self.gen_requests.append(gid)
        prov = self._provider.get(gid) or self.gen_overrides.get("provider_name", "FakeProvA")
        g = make_generation(gid, prov)
        g.update(self.gen_overrides)
        return g


def make_chat_response(gid, model, content):
    return {"id": gid, "model": model, "choices": [{"message": {"role": "assistant", "content": content},
                                                    "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12}}


GEN_REQUIRED = ["id", "model", "provider_name", "upstream_id", "tokens_prompt", "tokens_completion", "latency",
                "generation_time", "finish_reason", "native_finish_reason", "created_at", "total_cost",
                "provider_responses"]


def make_generation(gid, provider):
    return {"id": gid, "model": "fake/model", "provider_name": provider, "upstream_id": "up-" + str(gid),
            "tokens_prompt": 100, "tokens_completion": 12, "native_tokens_prompt": 100,
            "native_tokens_completion": 12, "latency": 300, "generation_time": 250, "finish_reason": "stop",
            "native_finish_reason": "stop", "created_at": "2026-12-09T00:00:00Z", "total_cost": 0.0,
            "provider_responses": None}


def check_first_response(chat_obj, gen):
    """Returns (missing_required, warnings). Required = fields that feed the log schema: chat id, choices,
    usage.prompt_tokens/completion_tokens and generation provider_name. Any other documented field
    that is missing is only a warning (written to field_check_<model-slug>.txt)."""
    req, warn = [], []
    for k in ("id", "choices"):
        if k not in chat_obj:
            req.append("chat." + k)
    if "model" not in chat_obj:
        warn.append("chat.model")
    u = chat_obj.get("usage") or {}
    for k in ("prompt_tokens", "completion_tokens"):
        if k not in u:
            req.append("chat.usage." + k)
    if gen is None:
        if chat_obj.get("provider"):
            warn.append("generation (not retrievable at the first response; backfilled later)")
        else:
            req.append("generation (not retrievable) and chat.provider")
    else:
        if not gen.get("provider_name"):
            req.append("generation.provider_name")
        for k in GEN_REQUIRED:
            if k not in gen and k != "provider_name":
                warn.append("generation." + k)
        if not any(str(k).startswith("native_tokens_") for k in gen):
            warn.append("generation.native_tokens_*")
    return req, warn


# ------------------------------------------------------------------ logging / resume
class LogFile:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, newline="", encoding="utf-8") as f:
                head = next(csv.reader(f), [])
            if head != LOG_FIELDS:
                raise HarnessStop(f"{self.path} has a different header; refusing to append")
        else:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(LOG_FIELDS)

    def append(self, row):
        with self.lock:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([row.get(k, "") for k in LOG_FIELDS])
                f.flush()

    def state(self):
        """item_id -> dict(final, label, nonfinal, next_idx)"""
        st = {}
        with open(self.path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s = st.setdefault(r["item_id"], {"final": False, "label": "", "nonfinal": 0, "next_idx": 0})
                s["next_idx"] = max(s["next_idx"], int(r["attempt_index"]) + 1)
                if r["parsed_label"] != "":
                    s["final"], s["label"] = True, r["parsed_label"]
                else:
                    s["nonfinal"] += 1
        return st


# ------------------------------------------------------------------ spend guard
def load_prices(path=None):
    """model id -> (prompt_price, completion_price) in USD per token, from the saved public model list."""
    p = Path(path or PRICES_FILE)
    if not p.exists():
        raise HarnessStop(f"price file missing: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for m in d.get("data", []):
        pr = m.get("pricing") or {}
        try:
            out[m["id"]] = (float(pr.get("prompt", 0) or 0), float(pr.get("completion", 0) or 0))
        except (TypeError, ValueError):
            pass
    return out


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class SpendGuard:
    """Sums cost over every attempt row of every *.csv in logs_dir (cost_usd; if empty, tokens x listed
    price) and refuses a request when total + conservative estimate of that request > limit."""

    def __init__(self, logs_dir, prices, limit=SPEND_LIMIT_USD):
        self.dir = Path(logs_dir)
        self.prices = prices
        self.limit = float(limit)
        self._cache = {}          # path -> (mtime_ns, size, total)
        self._lock = threading.Lock()

    def row_cost(self, r):
        c = _num(r.get("cost_usd"))
        if c is not None:
            return c
        pt, ct = _num(r.get("prompt_tokens")), _num(r.get("completion_tokens"))
        if pt is None and ct is None:
            return 0.0
        pp, cp = self.prices.get(r.get("model_id_sent", ""), (0.0, 0.0))
        return (pt or 0) * pp + (ct or 0) * cp

    def total(self):
        tot = 0.0
        if not self.dir.exists():
            return tot
        for f in sorted(self.dir.rglob("*.csv")):  # includes logs/aborted/
            st = f.stat()
            key = (st.st_mtime_ns, st.st_size)
            c = self._cache.get(f)
            if not c or c[0] != key:
                with open(f, newline="", encoding="utf-8") as fh:
                    sub = sum(self.row_cost(r) for r in csv.DictReader(fh))
                c = (key, sub)
                self._cache[f] = c
            tot += c[1]
        return tot

    def estimate(self, model, messages):
        pp, cp = self.prices.get(model, (0.0, 0.0))
        chars = sum(len(m["content"]) for m in messages)
        return (chars / CHARS_PER_TOKEN_CONSERVATIVE) * pp + MAX_TOKENS * cp

    def check(self, model, messages):
        with self._lock:
            tot = self.total()
            est = self.estimate(model, messages)
            if tot + est > self.limit:
                raise SpendLimitStop(f"spend guard: logged total ${tot:.4f} + next-request estimate "
                                     f"${est:.4f} would exceed ${self.limit:.2f}; not sent")
            return tot


# ------------------------------------------------------------------ runner
def run_arm(arm, model, items, prompt, transport, pin, log_path, run_id, sleep=time.sleep,
            workers=1, retry_api_errors=False, verbose=True, guard=None):
    log = LogFile(log_path)
    state = log.state()
    lock = threading.Lock()
    ctl = {"checked": not getattr(transport, "verify_fields", True), "missing_meta": 0, "stop": None,
           "done": 0, "skipped": 0, "api_errors": 0}

    def todo(it):
        s = state.get(it["item_id"])
        if s and s["final"] and not (retry_api_errors and s["label"] == "api_error"):
            return False
        return True

    pending = [it for it in items if todo(it)]
    ctl["skipped"] = len(items) - len(pending)

    def do_item(it):
        if ctl["stop"]:
            return
        s = state.get(it["item_id"], {"final": False, "label": "", "nonfinal": 0, "next_idx": 0})
        budget = (MAX_RETRIES + 1) if s["final"] else max(1, MAX_RETRIES + 1 - s["nonfinal"])
        msgs = build_messages(prompt, it["text"])
        body, temp_sent, seed_sent = build_body(model, msgs, pin)
        for k in range(budget):
            if ctl["stop"]:
                return
            attempt = s["next_idx"] + k
            last = (k == budget - 1)
            row = {"run_id": run_id, "arm": arm, "model_id_sent": model, "item_id": it["item_id"],
                   "prompt_id": prompt["prompt_id"], "prompt_sha256": prompt["sha256"],
                   "temperature_sent": temp_sent, "seed_sent": seed_sent, "max_tokens": MAX_TOKENS,
                   "attempt_index": attempt, "utc_time": utc_now()}
            if guard is not None:
                try:
                    guard.check(model, msgs)
                except SpendLimitStop as e:
                    ctl["stop"] = ctl["stop"] or str(e)
                    ctl["spend"] = True
                    return
            t0 = time.perf_counter()
            try:
                status, obj = transport.chat(body)
                if not isinstance(obj, dict):
                    raise TransportError("response body is not an object", status)
                if obj.get("error"):
                    raise TransportError("HTTP 200 with error object: " + redact(json.dumps(obj["error"])[:300]), status)
                ch = obj.get("choices")
                if not ch or not isinstance(ch, list) or not isinstance(ch[0], dict) or "message" not in ch[0]:
                    raise TransportError("HTTP 200 without choices", status)
            except TransportError as e:
                row.update(http_status=e.http_status, latency_s=round(time.perf_counter() - t0, 3),
                           raw_response="[transport_error] " + redact(str(e))[:500],
                           parsed_label="api_error" if last else "", parse_rule="")
                log.append(row)
                if last:
                    with lock:
                        ctl["api_errors"] += 1
                else:
                    table = RATE_LIMIT_BACKOFF if e.http_status == 429 else BACKOFF
                    sleep(table[min(k, len(table) - 1)])
                continue
            dt = time.perf_counter() - t0
            content = ch[0]["message"].get("content") or ""
            if not isinstance(content, str):
                content = json.dumps(content)
            lab, rule = parse_label(content)
            u = obj.get("usage") or {}
            gid = obj.get("id") or ""
            # The live chat response carries the serving provider (top-level `provider`) and the cost
            # (`usage.cost`), found at the dry run of 2026-12-09. The generation record appears only after a
            # delay, so it is fetched for the first response (field check) and whenever the chat response
            # lacks `provider`; otherwise it is backfilled after the run (backfill_generations.py).
            with lock:
                first = not ctl["checked"]
                ctl["checked"] = True
            gen = transport.get_generation(gid) if gid and (first or not obj.get("provider")) else None
            stop_msg = None
            if first:
                req, warn = check_first_response(obj, gen)
                if warn:
                    fc = Path(log_path).parent / f"field_check_{model_slug(model)}.txt"
                    fc.write_text("WARNING: documented fields missing from the first response (not a stop):\n"
                                  + "\n".join(warn) + "\n", encoding="utf-8")
                if req:
                    stop_msg = "first response lacks fields that feed the log: " + ", ".join(req)
            cost = _num(u.get("cost"))
            if cost is None:
                cost = _num((gen or {}).get("total_cost"))
            if cost is None:
                pp, cp = (guard.prices if guard else {}).get(model, (None, None))
                if pp is not None and u:
                    cost = (_num(u.get("prompt_tokens")) or 0) * pp + (_num(u.get("completion_tokens")) or 0) * cp
            prov = obj.get("provider") or (gen or {}).get("provider_name") or ""
            if not prov:
                with lock:
                    ctl["missing_meta"] += 1
                    if ctl["missing_meta"] >= MAX_MISSING_METADATA:
                        stop_msg = stop_msg or f"{MAX_MISSING_METADATA} consecutive completions without generation metadata"
            else:
                with lock:
                    ctl["missing_meta"] = 0
                if prov.casefold() != str(pin["provider_name"]).casefold():
                    stop_msg = f"provider_name {prov!r} differs from pin {pin['provider_name']!r}; stop"
            row.update(model_id_returned=obj.get("model") or (gen or {}).get("model") or "",
                       provider_name=prov, quantization=pin.get("quantization", ""), generation_id=gid,
                       http_status=status, latency_s=round(dt, 3), prompt_tokens=u.get("prompt_tokens", ""),
                       completion_tokens=u.get("completion_tokens", ""), raw_response=content,
                       parsed_label=label_for_log(lab), parse_rule=rule,
                       cost_usd="" if cost is None else f"{cost:.8f}")
            log.append(row)
            with lock:
                ctl["done"] += 1
                n = ctl["done"]
            if verbose and n % 100 == 0:
                print(f"  {n}/{len(pending)} done", flush=True)
            if stop_msg:
                ctl["stop"] = stop_msg
            return

    if workers <= 1:
        for it in pending:
            do_item(it)
            if ctl["stop"]:
                break
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(do_item, pending))
    if ctl["stop"]:
        raise (SpendLimitStop if ctl.get("spend") else HarnessStop)(ctl["stop"])
    return {"items": len(items), "skipped_done": ctl["skipped"], "completed": ctl["done"],
            "api_errors": ctl["api_errors"]}


# ------------------------------------------------------------------ CLI
def build_parser():
    ap = argparse.ArgumentParser(description="Logged W3 run harness (default: fake transport, no network).")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--transport", choices=["fake", "openrouter"], default="fake")
    ap.add_argument("--i-have-approval", action="store_true",
                    help="required with --transport openrouter (budget approval H-4 recorded by the PI)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--a2-examples", default=str(HERE / "a2_examples.csv"))
    ap.add_argument("--logs-dir", default=None)
    ap.add_argument("--pins-file", default=None)
    ap.add_argument("--spend-limit", type=float, default=SPEND_LIMIT_USD)
    ap.add_argument("--prices-file", default=str(PRICES_FILE))
    ap.add_argument("--env-file", default=None,
                    help="dotenv file; only the OPENROUTER_API_KEY line is read, and only if the variable is unset")
    ap.add_argument("--retry-api-errors", action="store_true",
                    help="re-queue items whose final row is api_error (new attempt indices)")
    return ap


def load_env_key(path):
    """Read only the OPENROUTER_API_KEY=... line of a dotenv file into os.environ. Nothing else is kept,
    printed or logged."""
    p = Path(path)
    if not p.exists():
        raise HarnessStop(f"--env-file not found: {p}")
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        t = line.strip()
        if t.startswith("export "):
            t = t[7:].strip()
        if t.startswith("OPENROUTER_API_KEY") and "=" in t:
            name, val = t.split("=", 1)
            if name.strip() == "OPENROUTER_API_KEY":
                val = val.strip().strip("\"'")
                if val:
                    os.environ["OPENROUTER_API_KEY"] = val
                    return True
    return False


def main(argv=None, transport=None, sleep=time.sleep):
    args = build_parser().parse_args(argv)
    if args.transport == "openrouter":
        if not args.i_have_approval:
            print("REFUSED: --transport openrouter needs --i-have-approval (no paid or dry call before H-4).",
                  file=sys.stderr)
            return 2
        if not os.environ.get("OPENROUTER_API_KEY") and args.env_file:
            try:
                load_env_key(args.env_file)
            except HarnessStop as e:
                print("REFUSED: " + str(e), file=sys.stderr)
                return 2
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            print("REFUSED: environment variable OPENROUTER_API_KEY is not set (and no usable --env-file).",
                  file=sys.stderr)
            return 2
        transport = transport or OpenRouterTransport(key)
        logs_dir = Path(args.logs_dir) if args.logs_dir else RUNS / "logs"
        pins_file = Path(args.pins_file) if args.pins_file else HERE / "pins.json"
    else:
        transport = transport or FakeTransport()
        logs_dir = Path(args.logs_dir) if args.logs_dir else HERE / "fake_out" / "logs"
        pins_file = Path(args.pins_file) if args.pins_file else HERE / "fake_out" / "pins.json"
        print("FAKE transport: no network, no key; outputs under " + str(logs_dir), file=sys.stderr)
    guard = None
    try:
        guard = SpendGuard(logs_dir, load_prices(args.prices_file), args.spend_limit)
        items = load_items(args.arm)
        if args.limit is not None:
            items = items[:args.limit]
        prompt = build_prompt(args.arm, args.a2_examples)
        pin = get_or_make_pin(args.model, transport, pins_file)
        run_id = args.run_id or f"W3-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{args.arm}-{uuid.uuid4().hex[:6]}"
        log_path = logs_dir / f"{args.arm}__{model_slug(args.model)}.csv"
        print(f"arm={args.arm} model={args.model} items={len(items)} pin={pin['provider_name']} "
              f"({pin['quantization']}) log={log_path}")
        res = run_arm(args.arm, args.model, items, prompt, transport, pin, log_path, run_id, sleep=sleep,
                      workers=args.workers, retry_api_errors=args.retry_api_errors, guard=guard)
        print("done:", res)
        print(f"logged spend total in {logs_dir}: ${guard.total():.4f} (limit ${guard.limit:.2f})")
        return 0
    except HarnessStop as e:
        print("STOP: " + redact(e), file=sys.stderr)
        if guard is not None:
            print(f"logged spend total in {logs_dir}: ${guard.total():.4f} (limit ${guard.limit:.2f})")
        return 4 if isinstance(e, SpendLimitStop) else 3


if __name__ == "__main__":
    sys.exit(main())
