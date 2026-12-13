#!/usr/bin/env python3
"""check_schema.py -- validate a W3 log CSV against RUN_SPEC section 8.

Usage: python check_schema.py LOG.csv [LOG2.csv ...] [--pins pins.json]
Exit 0 if every file passes, 1 otherwise, 2 on usage error. No network, no key.

Checks: header (Appendix D fields, optionally followed by cost_usd); every field present and typed;
one row per attempt (unique item/attempt_index, contiguous from 0, a final row ends the item unless it is
api_error); provider_name equals the pin (saved in pins.json) for completed attempts; temperature_sent and
seed_sent as specified by the pin and NO_TEMPERATURE; one prompt hash per file; file name = arm__model-slug.
Local runs (provider_name == "local", no pin) are accepted when model_id_returned is a 40-hex revision hash
and temperature_sent/seed_sent are not_sent.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_w3 import (ARMS, LOG_FIELDS, LOG_FIELDS_APPENDIX_D, MAX_TOKENS, NO_TEMPERATURE, SEED,  # noqa: E402
                    model_slug)

HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _flt(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def check_file(path, pins_file):
    path = Path(path)
    errs = []
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        head = next(rd, [])
        if head not in (LOG_FIELDS, LOG_FIELDS_APPENDIX_D):
            return [f"header mismatch: {head}"]
        raw = list(rd)
    rows = [dict(zip(head, r)) for r in raw]
    bad = [i + 2 for i, r in enumerate(raw) if len(r) != len(head)]
    if bad:
        errs.append(f"rows with wrong field count: {bad[:5]}")
    if not rows:
        return errs + ["no rows"]
    pins = {}
    if pins_file and Path(pins_file).exists():
        pins = json.loads(Path(pins_file).read_text(encoding="utf-8")).get("pins", {})
    models = {r["model_id_sent"] for r in rows}
    arms = {r["arm"] for r in rows}
    if len(models) != 1 or len(arms) != 1:
        errs.append(f"file mixes models {models} or arms {arms}")
    model, arm = sorted(models)[0], sorted(arms)[0]
    if arm not in ARMS:
        errs.append(f"unknown arm {arm}")
    if path.name != f"{arm}__{model_slug(model)}.csv":
        errs.append(f"file name {path.name} != {arm}__{model_slug(model)}.csv")
    pin = pins.get(model)
    local = pin is None and all(r["provider_name"] == "local" for r in rows)
    if pin is None and not local:
        errs.append(f"no pin recorded for {model} in {pins_file}")
    if len({r["prompt_sha256"] for r in rows}) != 1:
        errs.append("more than one prompt_sha256 in the file")

    by_item = {}
    for n, r in enumerate(rows, start=2):
        tag = f"line {n} ({r['item_id']}#{r['attempt_index']})"
        for k in ("run_id", "item_id", "prompt_id", "model_id_sent"):
            if not r[k]:
                errs.append(f"{tag}: empty {k}")
        if not HEX64.match(r["prompt_sha256"]):
            errs.append(f"{tag}: prompt_sha256 not 64 hex")
        if _int(r["attempt_index"]) is None or _int(r["attempt_index"]) < 0:
            errs.append(f"{tag}: attempt_index not a non-negative int")
            continue
        if _int(r["http_status"]) is None or _int(r["http_status"]) < 0:
            errs.append(f"{tag}: http_status not an int")
        try:
            datetime.fromisoformat(r["utc_time"].replace("Z", "+00:00"))
        except ValueError:
            errs.append(f"{tag}: utc_time not ISO-8601")
        if _flt(r["latency_s"]) is None or _flt(r["latency_s"]) < 0:
            errs.append(f"{tag}: latency_s not a non-negative number")
        if _int(r["max_tokens"]) != MAX_TOKENS:
            errs.append(f"{tag}: max_tokens {r['max_tokens']} != {MAX_TOKENS}")
        if r["parse_rule"] not in ("json", "fallback", "none", ""):
            errs.append(f"{tag}: parse_rule {r['parse_rule']!r}")
        if "cost_usd" in r and r["cost_usd"] != "" and (_flt(r["cost_usd"]) is None or _flt(r["cost_usd"]) < 0):
            errs.append(f"{tag}: cost_usd not a non-negative number")
        # temperature / seed as specified
        if local:
            exp_t, exp_s = "not_sent", "not_sent"
        else:
            exp_t = "not_sent" if model in NO_TEMPERATURE else "0"
            exp_s = str(SEED) if pin and pin.get("seed_supported") else "not_sent"
            if pin and pin.get("temperature_sent") not in (None, exp_t):
                errs.append(f"pin temperature_sent {pin.get('temperature_sent')!r} disagrees with NO_TEMPERATURE rule")
        if r["temperature_sent"] != exp_t:
            errs.append(f"{tag}: temperature_sent {r['temperature_sent']!r} != {exp_t!r}")
        if r["seed_sent"] != exp_s:
            errs.append(f"{tag}: seed_sent {r['seed_sent']!r} != {exp_s!r}")
        label = r["parsed_label"]
        success = label not in ("", "api_error")
        if success:
            if _int(r["http_status"]) != 200:
                errs.append(f"{tag}: completed attempt with http_status {r['http_status']}")
            if not r["generation_id"]:
                errs.append(f"{tag}: completed attempt without generation_id")
            if not r["model_id_returned"]:
                errs.append(f"{tag}: empty model_id_returned")
            if r["parse_rule"] not in ("json", "fallback", "none"):
                errs.append(f"{tag}: completed attempt without parse_rule")
            if _int(r["prompt_tokens"]) is None or _int(r["completion_tokens"]) is None:
                errs.append(f"{tag}: token counts not ints")
            if local:
                if r["provider_name"] != "local":
                    errs.append(f"{tag}: provider_name {r['provider_name']!r} != 'local'")
                if not HEX40.match(r["model_id_returned"]):
                    errs.append(f"{tag}: local model_id_returned is not a 40-hex revision hash")
            elif pin and r["provider_name"].casefold() != str(pin["provider_name"]).casefold():
                errs.append(f"{tag}: provider_name {r['provider_name']!r} != pin {pin['provider_name']!r}")
        else:
            if r["generation_id"] or r["provider_name"]:
                errs.append(f"{tag}: failed attempt carries generation_id/provider_name")
        by_item.setdefault(r["item_id"], []).append((int(r["attempt_index"]), label))

    for item, lst in by_item.items():
        lst.sort()
        idx = [i for i, _ in lst]
        if idx != list(range(len(idx))):
            errs.append(f"{item}: attempt_index values {idx} are not 0..n-1 (duplicate or gap)")
        for i, (_, lab) in enumerate(lst):
            if lab not in ("", "api_error") and i != len(lst) - 1:
                errs.append(f"{item}: rows after a completed attempt")
        if lst[-1][1] == "":
            errs.append(f"{item}: last row is a non-final failure (item unfinished)")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--pins", default=str(Path(__file__).resolve().parent / "pins.json"))
    a = ap.parse_args(argv)
    ok = True
    for p in a.logs:
        errs = check_file(p, a.pins)
        if errs:
            ok = False
            print(f"FAIL {p}: {len(errs)} problem(s)")
            for e in errs[:20]:
                print("  - " + e)
        else:
            print(f"PASS {p}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
