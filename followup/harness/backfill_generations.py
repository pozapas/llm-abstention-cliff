"""Backfill OpenRouter generation records for logged completions (provenance: upstream_id, latency,
generation_time, finish_reason, native tokens, total_cost, provider_name).

    python backfill_generations.py --env-file ../../../code/.env [--logs-dir ../logs]

For every log CSV in the logs directory and every row with a generation_id, fetches
GET /generation?id=<id> once (rows already fetched are skipped) and appends the JSON `data` object as one
line to <logs-dir>/generations/<log name>.jsonl. Free of charge (no model call). The key is read only from
OPENROUTER_API_KEY or the OPENROUTER_API_KEY line of --env-file and is never printed or written.
At the end it prints, per log, the rows fetched, the rows not yet available, and the count of records whose
provider_name differs from the provider_name logged in the CSV (case ignored).
"""
import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import run_w3 as R


def fetch(gid, key):
    url = f"{R.BASE_URL}/generation?id={urllib.parse.quote(gid)}"
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + key})
    try:
        b = json.load(urllib.request.urlopen(req, timeout=30))
        return b.get("data") if isinstance(b, dict) else None
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise SystemExit("generation fetch failed: " + R.redact(f"HTTP {e.code}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file")
    ap.add_argument("--logs-dir", default=str(Path(__file__).resolve().parent.parent / "logs"))
    a = ap.parse_args()
    if not os.environ.get("OPENROUTER_API_KEY") and a.env_file:
        R.load_env_key(a.env_file)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("no OPENROUTER_API_KEY")
    logs = Path(a.logs_dir)
    outdir = logs / "generations"
    outdir.mkdir(exist_ok=True)
    for log in sorted(logs.glob("*.csv")):
        out = outdir / (log.stem + ".jsonl")
        have = set()
        if out.exists():
            have = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
        rows = list(csv.DictReader(open(log, encoding="utf-8", newline="")))
        want = [(r["generation_id"], r.get("provider_name", "")) for r in rows if r.get("generation_id") and r["generation_id"] not in have]
        got = missing = mismatch = 0
        with open(out, "a", encoding="utf-8") as f:
            for gid, prov in want:
                d = fetch(gid, key)
                if d is None:
                    missing += 1
                    continue
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                got += 1
                if prov and str(d.get("provider_name", "")).casefold() != prov.casefold():
                    mismatch += 1
                time.sleep(0.05)
        print(f"{log.name}: fetched {got}, not yet available {missing}, provider mismatch {mismatch}, already had {len(have)}")


if __name__ == "__main__":
    main()
