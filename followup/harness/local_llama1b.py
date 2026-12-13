#!/usr/bin/env python3
"""
local_llama1b.py -- local run of meta-llama/Llama-3.2-1B-Instruct (RUN_SPEC section 9, H-5, D-11).

Unquantized published weights via transformers, greedy decoding, same prompts / parse rule / log schema as
run_w3.py (this file imports run_w3.py, so keep both in the same folder). provider_name = "local";
model_id_returned = the 40-hex weights revision (commit) hash.

Nothing is downloaded by writing this file. Running it fetches the weights from the Hugging Face Hub
(gated repository: accept the licence and log in on the Mac first). Heavy imports happen only in
make_hf_generate(), so `--help` and the tests need neither torch nor transformers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_w3 as W  # noqa: E402

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
HEX40 = re.compile(r"^[0-9a-f]{40}$")


class LocalTransport:
    """Duck-typed like run_w3 transports. generate(messages) -> (text, prompt_tokens, completion_tokens)."""
    verify_fields = False

    def __init__(self, generate, revision):
        if not HEX40.match(revision or ""):
            raise W.HarnessStop(f"weights revision {revision!r} is not a 40-hex commit hash")
        self.generate = generate
        self.revision = revision
        self.n = 0

    def get_endpoints(self, model):          # not used for local runs
        raise W.HarnessStop("local transport has no endpoints")

    def chat(self, body):
        self.n += 1
        text, pt, ct = self.generate(body["messages"])
        resp = W.make_chat_response(f"local-{uuid.uuid4().hex[:12]}", self.revision, text)
        resp["usage"] = {"prompt_tokens": pt, "completion_tokens": ct}
        return 200, resp

    def get_generation(self, gid):
        return {"provider_name": "local", "model": self.revision, "total_cost": 0.0}


def make_hf_generate(model_id, revision, device, dtype_name, meta_path):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, dtype_name)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=dtype)
    model.to(device).eval()
    resolved = getattr(model.config, "_commit_hash", None)
    if revision and resolved and resolved != revision:
        raise W.HarnessStop(f"resolved revision {resolved} != requested {revision}")
    rev = resolved or revision
    tmpl = tok.chat_template or ""
    Path(meta_path).write_text(json.dumps({
        "model_id": model_id, "revision": rev, "dtype": dtype_name, "device": device,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "chat_template_sha256": hashlib.sha256(tmpl.encode()).hexdigest(),
        "decoding": "greedy (do_sample=False), max_new_tokens=%d" % W.MAX_TOKENS,
        "utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")

    def generate(messages):
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True).to(device)
        n_in = ids["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=W.MAX_TOKENS, do_sample=False, temperature=None,
                                 top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        new = out[0, n_in:]
        return tok.decode(new, skip_special_tokens=True), int(n_in), int(new.shape[0])

    return generate, rev


def run_local(arm, items, prompt, transport, logs_dir, run_id=None, model_id=MODEL_ID):
    run_id = run_id or f"W3-local-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{arm}-{uuid.uuid4().hex[:6]}"
    log_path = Path(logs_dir) / f"{arm}__{W.model_slug(model_id)}.csv"
    return W.run_arm(arm, model_id, items, prompt, transport, dict(W.LOCAL_PIN), log_path, run_id), log_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Local Llama-3.2-1B-Instruct run (greedy, unquantized).")
    ap.add_argument("--arm", required=True, choices=W.ARMS)
    ap.add_argument("--revision", required=True, help="40-hex commit hash of the published weights")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None, help="default: mps if available, else cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--logs-dir", default=str(W.RUNS / "logs"))
    ap.add_argument("--a2-examples", default=str(W.HERE / "a2_examples.csv"))
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)
    try:
        if not HEX40.match(a.revision):
            raise W.HarnessStop("--revision must be a 40-hex commit hash")
        items = W.load_items(a.arm)
        if a.limit is not None:
            items = items[:a.limit]
        prompt = W.build_prompt(a.arm, a.a2_examples)
        device = a.device
        if device is None:
            import torch
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        Path(a.logs_dir).mkdir(parents=True, exist_ok=True)
        meta = Path(a.logs_dir) / f"{a.arm}__{W.model_slug(MODEL_ID)}.meta.json"
        gen, rev = make_hf_generate(MODEL_ID, a.revision, device, a.dtype, meta)
        res, path = run_local(a.arm, items, prompt, LocalTransport(gen, rev), a.logs_dir, a.run_id)
        print("done:", res, "log:", path)
        return 0
    except W.HarnessStop as e:
        print("STOP:", e, file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
