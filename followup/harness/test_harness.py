#!/usr/bin/env python3
"""Offline tests for the W3 harness. Fake transport only; no network, no key file, no writes outside tmp dirs.
Run: python test_harness.py"""
import ast
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_w3 as W  # noqa: E402
import check_schema as CS  # noqa: E402
import local_llama1b as LL  # noqa: E402

SECRET = "sk-or-TESTSECRET-1234567890"


def tmp():
    return Path(tempfile.mkdtemp(prefix="w3test_"))


def ep(name, q, params=("temperature", "seed")):
    return {"provider_name": name, "quantization": q, "supported_parameters": list(params)}


def run(arm="A0", model="fake/model-a", n=5, transport=None, d=None, workers=1, guard=None, sleep=lambda s: None):
    d = d or tmp()
    t = transport or W.FakeTransport()
    items = W.load_items(arm)[:n]
    prompt = W.build_prompt(arm)
    pin = W.get_or_make_pin(model, t, d / "pins.json")
    log = d / "logs" / f"{arm}__{W.model_slug(model)}.csv"
    res = W.run_arm(arm, model, items, prompt, t, pin, log, "RID", sleep=sleep, workers=workers, guard=guard)
    return d, t, pin, log, res


def rows(log):
    with open(log, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ok_resp(t, body, content='{"helmet_status": "worn", "confidence": 0.9}'):
    gid = f"g{t.n}"
    t._provider[gid] = body["provider"]["order"][0]
    return 200, W.make_chat_response(gid, body["model"], content)


class TestPins(unittest.TestCase):
    def test_precision_order(self):
        e = [ep("Z", "fp8"), ep("Y", "bf16"), ep("X", None), ep("W", "fp32")]
        self.assertEqual(W.select_pin(e, "m/x")["provider_name"], "W")
        self.assertEqual(W.select_pin(e[:3], "m/x")["provider_name"], "Y")
        self.assertEqual(W.select_pin([ep("B", "int4"), ep("A", "int8")], "m/x")["provider_name"], "A")

    def test_tie_alphabetical_and_unknown_last(self):
        e = [ep("beta", "fp8"), ep("Alpha", "fp8"), ep("aaa", "unknown")]
        self.assertEqual(W.select_pin(e, "m/x")["provider_name"], "Alpha")
        self.assertEqual(W.select_pin([ep("q", None), ep("p", "unknown")], "m/x")["provider_name"], "p")
        self.assertEqual(W.select_pin([ep("q", "int4"), ep("p", None)], "m/x")["provider_name"], "q")

    def test_temperature_and_seed_filters(self):
        e = [ep("A", "bf16", ("seed",)), ep("B", "fp8", ("temperature", "seed")), ep("C", "fp16", ("temperature",))]
        p = W.select_pin(e, "m/x")
        self.assertEqual(p["provider_name"], "B")      # A lacks temperature, C lacks seed
        self.assertTrue(p["seed_supported"])
        e2 = [ep("A", "bf16", ("temperature",)), ep("B", "fp8", ("temperature",))]
        p2 = W.select_pin(e2, "m/x")                   # no endpoint offers seed: seed not required
        self.assertEqual((p2["provider_name"], p2["seed_supported"]), ("A", False))
        with self.assertRaises(W.HarnessStop):
            W.select_pin([ep("A", "bf16", ("seed",))], "m/x")

    def test_gpt54mini_does_not_need_temperature(self):
        e = [ep("A", "bf16", ("seed",)), ep("B", "fp8", ("temperature", "seed"))]
        self.assertEqual(W.select_pin(e, "openai/gpt-5.4-mini")["provider_name"], "A")

    def test_pin_saved_and_change_stops(self):
        d = tmp()
        t = W.FakeTransport()
        p1 = W.get_or_make_pin("fake/model-a", t, d / "pins.json")
        self.assertEqual(p1["provider_name"], "FakeProvA")
        self.assertEqual(W.get_or_make_pin("fake/model-a", t, d / "pins.json")["provider_name"], "FakeProvA")
        t2 = W.FakeTransport(endpoints=[ep("NewBest", "fp32")])
        with self.assertRaises(W.HarnessStop):
            W.get_or_make_pin("fake/model-a", t2, d / "pins.json")


class TestBody(unittest.TestCase):
    def pin(self, model):
        return W.select_pin([ep("P", "bf16")], model)

    def test_standard_model(self):
        msgs = W.build_messages(W.build_prompt("A0"), "X")
        b, ts, ss = W.build_body("fake/model-a", msgs, self.pin("fake/model-a"))
        self.assertEqual(b["temperature"], 0)
        self.assertEqual(b["seed"], 20261209)
        self.assertEqual(b["max_tokens"], 2000)
        self.assertEqual(b["provider"], {"order": ["p"], "allow_fallbacks": False, "require_parameters": True,
                                          "quantizations": ["bf16"]})
        self.assertEqual((ts, ss), ("0", "20261209"))
        self.assertEqual(b["messages"][0]["content"], W.SYS_A0)
        self.assertEqual(b["messages"][1], {"role": "user", "content": "Narrative: X"})

    def test_gpt54mini_has_no_temperature(self):
        m = "openai/gpt-5.4-mini"
        b, ts, ss = W.build_body(m, [], self.pin(m))
        self.assertNotIn("temperature", b)
        self.assertEqual((ts, ss), ("not_sent", "20261209"))
        self.assertEqual(b["seed"], 20261209)

    def test_slug_from_tag_or_name_and_quantizations(self):
        e1 = {"provider_name": "Together AI", "tag": "together/fp8", "quantization": "fp8",
              "supported_parameters": ["temperature", "seed"]}
        p = W.select_pin([e1], "m/x")
        self.assertEqual(p["slug"], "together/fp8")
        self.assertEqual(p["endpoint"], e1)                      # whole endpoint record stored
        self.assertEqual(W.build_body("m/x", [], p)[0]["provider"]["order"], ["together/fp8"])
        e2 = {"provider_name": "Deep Infra", "quantization": None, "supported_parameters": ["temperature", "seed"]}
        p2 = W.select_pin([e2], "m/x")
        self.assertEqual(p2["slug"], "deepinfra")
        self.assertNotIn("quantizations", W.build_body("m/x", [], p2)[0]["provider"])   # unknown: not sent
        p3 = W.select_pin([dict(e2, quantization="unknown")], "m/x")
        self.assertNotIn("quantizations", W.build_body("m/x", [], p3)[0]["provider"])

    def test_no_seed_when_unsupported(self):
        p = W.select_pin([ep("P", "bf16", ("temperature",))], "m/x")
        b, ts, ss = W.build_body("m/x", [], p)
        self.assertNotIn("seed", b)
        self.assertEqual(ss, "not_sent")


class TestPrompts(unittest.TestCase):
    def test_a0_verbatim_from_original(self):
        src = (W.PAPER / "code" / "llm_benchmark.py").read_text(encoding="utf-8")
        sys_val = None
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SYS":
                sys_val = ast.literal_eval(node.value)
        self.assertEqual(W.SYS_A0, sys_val)
        self.assertEqual(W.SYS_A0, (W.PAPER / "release" / "data" / "prompt_system.txt").read_text(encoding="utf-8").strip())

    def test_a3_a4_derivations(self):
        self.assertEqual(W.SYS_A3, W.SYS_A0.replace(" Do NOT guess from injury type.", ""))
        self.assertEqual(W.SYS_A4, W.SYS_A3.replace(' Use "not_stated" when the narrative does not indicate helmet use either way.', ""))
        self.assertNotIn("Use ", W.SYS_A4)
        self.assertIn('"not_stated"', W.SYS_A4)
        self.assertTrue(W.SYS_A1.startswith("Read the emergency-department injury narrative"))

    def test_a2_missing_file_fails_clearly(self):
        with self.assertRaises(W.HarnessStop) as c:
            W.build_prompt("A2", tmp() / "nope.csv")
        self.assertIn("a2_examples.csv", str(c.exception))

    def test_a2_with_examples(self):
        d = tmp()
        p = d / "a2.csv"
        rr = [("c3", "N3", "not_stated"), ("c1", "N1", "worn"), ("c2", "N2", "worn"), ("c4", "N4", "not_worn"),
              ("c5", "N5", "not_worn"), ("c6", "N6", "not_stated")]
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["candidate_id", "narrative", "label"])
            w.writerows(rr)
        pr = W.build_prompt("A2", p)
        m = W.build_messages(pr, "T")
        self.assertEqual(len(m), 1 + 12 + 1)
        self.assertEqual(m[1]["content"], "Narrative: N1")
        self.assertEqual(m[2]["content"], '{"helmet_status": "worn", "confidence": 1.0}')
        self.assertEqual(m[0]["content"], W.SYS_A0)
        bad = d / "bad.csv"
        bad.write_text("candidate_id,narrative,label\nc1,N,worn\n")
        with self.assertRaises(W.HarnessStop):
            W.build_prompt("A2", bad)


class TestItems(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(W.load_items("A0")), 1464)
        for a in ("A0r", "A1", "A2", "A3", "A4"):
            self.assertEqual(len(W.load_items(a)), 1464)
        a0s = W.load_items("A0s")
        self.assertEqual(len(a0s), 1058)
        self.assertEqual(W.build_prompt("A0s")["prompt_id"], "A0")
        self.assertEqual(len(W.load_items("M1")), 1058)
        self.assertEqual(len(W.load_items("M1p")), 1058)
        self.assertEqual(len(W.load_items("M2")), 600)
        self.assertEqual(len(W.load_items("U")), 36)
        dry = W.load_items("DRY")
        self.assertEqual(len(dry), 20)
        ids = [i["item_id"] for i in dry]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(ids, [i["item_id"] for i in W.load_items("A0")[:20]])


class TestRunAndRetry(unittest.TestCase):
    def test_clean_run_and_schema(self):
        d, t, pin, log, res = run(n=6)
        self.assertEqual(res["completed"], 6)
        rs = rows(log)
        self.assertEqual(len(rs), 6)
        self.assertEqual(list(rs[0].keys()), W.LOG_FIELDS)
        self.assertTrue(all(r["provider_name"] == "FakeProvA" and r["http_status"] == "200" for r in rs))
        self.assertEqual(CS.check_file(log, d / "pins.json"), [])

    def test_retry_on_500(self):
        sleeps = []

        def script(body, n):
            if n <= 2:
                raise W.TransportError("HTTP 500 boom", 500)
            return ok_resp(t, body)
        t = W.FakeTransport(script=script)
        d, t, pin, log, res = run(n=1, transport=t, sleep=sleeps.append)
        rs = rows(log)
        self.assertEqual([r["attempt_index"] for r in rs], ["0", "1", "2"])
        self.assertEqual([r["http_status"] for r in rs], ["500", "500", "200"])
        self.assertEqual([r["parsed_label"] for r in rs], ["", "", "worn"])
        self.assertEqual(sleeps, [2, 4])
        self.assertEqual(t.requests[0], t.requests[1])      # identical params on retry
        self.assertEqual(t.requests[1], t.requests[2])
        self.assertEqual(CS.check_file(log, d / "pins.json"), [])

    def test_retry_on_200_with_error_object(self):
        def script(body, n):
            if n == 1:
                return 200, {"error": {"code": 502, "message": "upstream"}}
            return ok_resp(t, body)
        t = W.FakeTransport(script=script)
        d, t, pin, log, res = run(n=1, transport=t)
        rs = rows(log)
        self.assertEqual([r["http_status"] for r in rs], ["200", "200"])
        self.assertEqual([r["parsed_label"] for r in rs], ["", "worn"])
        self.assertIn("error object", rs[0]["raw_response"])
        self.assertEqual(CS.check_file(log, d / "pins.json"), [])

    def test_exhausted_retries_final_api_error(self):
        def script(body, n):
            raise W.TransportError("timeout", 0)
        t = W.FakeTransport(script=script)
        d, t, pin, log, res = run(n=1, transport=t)
        rs = rows(log)
        self.assertEqual(len(rs), 4)                         # 1 + 3 retries
        self.assertEqual([r["parsed_label"] for r in rs], ["", "", "", "api_error"])
        self.assertEqual(res["api_errors"], 1)
        self.assertEqual(CS.check_file(log, d / "pins.json"), [])

    def test_no_retry_on_unparsable_or_empty(self):
        for content, label, rule in (("I cannot help with that.", "parse_error", "fallback"),
                                     ("", "parse_error", "none"),
                                     ('{"helmet_status": ', "parse_error", "fallback")):
            def script(body, n, content=content):
                return ok_resp(t, body, content)
            t = W.FakeTransport(script=script)
            d, t, pin, log, res = run(n=1, transport=t)
            rs = rows(log)
            self.assertEqual(len(rs), 1, content)
            self.assertEqual((rs[0]["parsed_label"], rs[0]["parse_rule"]), (label, rule))
            self.assertEqual(len(t.requests), 1)
            self.assertEqual(CS.check_file(log, d / "pins.json"), [])

    def test_resume_skips_done(self):
        d, t, pin, log, res = run(n=5)
        t2 = W.FakeTransport()
        items = W.load_items("A0")[:8]
        res2 = W.run_arm("A0", "fake/model-a", items, W.build_prompt("A0"), t2, pin, log, "RID2")
        self.assertEqual(res2["skipped_done"], 5)
        self.assertEqual(res2["completed"], 3)
        self.assertEqual(len(t2.requests), 3)
        self.assertEqual(len(rows(log)), 8)
        self.assertEqual(CS.check_file(log, d / "pins.json"), [])

    def test_resume_continues_attempt_indices_after_crash(self):
        d, t, pin, log, res = run(n=1)
        # simulate a crash mid-retry: replace the log with one non-final failure row
        r = rows(log)[0]
        r.update(parsed_label="", http_status="500", generation_id="", provider_name="", parse_rule="",
                 raw_response="[transport_error] x", prompt_tokens="", completion_tokens="", model_id_returned="")
        with open(log, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(W.LOG_FIELDS)
            w.writerow([r[k] for k in W.LOG_FIELDS])
        t2 = W.FakeTransport()
        W.run_arm("A0", "fake/model-a", W.load_items("A0")[:1], W.build_prompt("A0"), t2, pin, log, "R2")
        self.assertEqual([x["attempt_index"] for x in rows(log)], ["0", "1"])
        self.assertEqual(CS.check_file(log, d / "pins.json"), [])

    def test_provider_mismatch_stops(self):
        t = W.FakeTransport(gen_overrides={"provider_name": "SomeoneElse"})

        def script(body, n):
            gid = f"g{n}"
            return 200, W.make_chat_response(gid, body["model"], '{"helmet_status": "worn"}')
        t.script = script
        with self.assertRaises(W.HarnessStop) as c:
            run(n=3, transport=t)
        self.assertIn("differs from pin", str(c.exception))

    def test_first_response_missing_schema_field_stops(self):
        t = W.FakeTransport()
        orig = t.get_generation

        def gen(gid):
            g = orig(gid)
            del g["provider_name"]
            return g
        t.get_generation = gen
        with self.assertRaises(W.HarnessStop) as c:
            run(n=2, transport=t)
        self.assertIn("provider_name", str(c.exception))

    def test_other_missing_field_is_warning_file_not_stop(self):
        t = W.FakeTransport()
        orig = t.get_generation

        def gen(gid):
            g = orig(gid)
            del g["upstream_id"]
            return g
        t.get_generation = gen
        d, t, pin, log, res = run(n=2, transport=t)
        self.assertEqual(res["completed"], 2)
        fc = d / "logs" / "field_check_fake_model-a.txt"
        self.assertIn("generation.upstream_id", fc.read_text())

    def test_provider_check_case_insensitive(self):
        t = W.FakeTransport(gen_overrides={"provider_name": "FAKEPROVA"})
        d, t, pin, log, res = run(n=2, transport=t)
        self.assertEqual(res["completed"], 2)
        self.assertEqual(CS.check_file(log, d / "pins.json"), [])


class TestParseEqualsOriginal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Execute only the original `call` function (never the module: it reads .env at import)."""
        src = (W.PAPER / "code" / "llm_benchmark.py").read_text(encoding="utf-8")
        fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "call"][0]
        import time as _t
        import urllib.error as _ue
        import json as _j
        import numpy as _np
        cls.ns = {"json": _j, "np": _np, "time": _t, "urllib": __import__("urllib"), "_post": None}
        cls.ns["urllib"].error = _ue
        exec(compile(ast.Module([fn], []), "orig_call", "exec"), cls.ns)

    def orig(self, txt):
        self.ns["_post"] = lambda model, narrative, use_temp=True: (txt, 0.0, 0, 0)
        return self.ns["call"]("m", "n")["pred"]

    def test_samples(self):
        samples = ['{"helmet_status": "worn", "confidence": 0.9}',
                   '```json\n{"helmet_status": "not_worn", "confidence": 1}\n```',
                   'Sure! {"helmet_status": "not_stated"} hope that helps',
                   '{"helmet_status": "Worn"}', '{"confidence": 0.5}', '[1,2]', '{"helmet_status": ',
                   'The rider was not_worn probably', 'helmet worn', 'NOT_STATED', 'unknown text', '',
                   '} then {', '{"helmet_status": null}', '{"helmet_status": ""}', '{bad json} worn',
                   '{"helmet_status": "worn"} trailing } brace', '  ', 'not_stated or worn']
        self.assertGreaterEqual(len(samples), 10)
        for s in samples:
            mine, rule = W.parse_label(s)
            self.assertEqual(mine, self.orig(s), repr(s))
            self.assertIn(rule, ("json", "fallback", "none"))
        self.assertEqual(W.parse_label('{"helmet_status": "worn"}')[1], "json")
        self.assertEqual(W.parse_label("helmet worn")[1], "fallback")


class TestSchemaChecker(unittest.TestCase):
    def mutate(self, log, fn):
        rs = rows(log)
        fn(rs)
        with open(log, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(W.LOG_FIELDS)
            for r in rs:
                w.writerow([r[k] for k in W.LOG_FIELDS])

    def test_detects_problems(self):
        d, t, pin, log, res = run(n=3)
        pins = d / "pins.json"
        self.assertEqual(CS.check_file(log, pins), [])
        for name, fn in [("provider", lambda rs: rs[0].update(provider_name="Other")),
                         ("temp", lambda rs: rs[0].update(temperature_sent="not_sent")),
                         ("seed", lambda rs: rs[0].update(seed_sent="1")),
                         ("dup", lambda rs: rs.append(dict(rs[0]))),
                         ("maxtok", lambda rs: rs[0].update(max_tokens="1000")),
                         ("latency", lambda rs: rs[0].update(latency_s="abc")),
                         ("sha", lambda rs: rs[0].update(prompt_sha256="zz")),
                         ("gid", lambda rs: rs[0].update(generation_id=""))]:
            d2, t2, p2, log2, _ = run(n=3)
            self.mutate(log2, fn)
            self.assertNotEqual(CS.check_file(log2, d2 / "pins.json"), [], name)

    def test_cli_exit_codes(self):
        d, t, pin, log, res = run(n=2)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(CS.main([str(log), "--pins", str(d / "pins.json")]), 0)
            self.mutate(log, lambda rs: rs[0].update(provider_name="Other"))
            self.assertNotEqual(CS.main([str(log), "--pins", str(d / "pins.json")]), 0)

    def test_gpt54mini_temperature_not_sent_passes(self):
        d, t, pin, log, res = run(model="openai/gpt-5.4-mini", n=2)
        rs = rows(log)
        self.assertEqual(rs[0]["temperature_sent"], "not_sent")
        self.assertNotIn("temperature", t.requests[0])
        self.assertEqual(CS.check_file(log, d / "pins.json"), [])

    def test_local_run_schema(self):
        d = tmp()
        rev = "a" * 40
        tr = LL.LocalTransport(lambda m: ('{"helmet_status": "not_stated", "confidence": 1}', 50, 9), rev)
        res, path = LL.run_local("DRY", W.load_items("DRY")[:3], W.build_prompt("DRY"), tr, d)
        self.assertEqual(res["completed"], 3)
        rs = rows(path)
        self.assertEqual((rs[0]["provider_name"], rs[0]["model_id_returned"]), ("local", rev))
        self.assertEqual(CS.check_file(path, d / "no_pins.json"), [])
        with self.assertRaises(W.HarnessStop):
            LL.LocalTransport(lambda m: ("", 0, 0), "abc")


class TestSpendGuard(unittest.TestCase):
    def test_guard_stops_before_sending(self):
        d = tmp()
        logs = d / "logs"
        t = W.FakeTransport()
        prices = {"fake/model-a": (1e-6, 1e-5)}           # estimate for a request ~ 2000*1e-5 = 0.02
        guard = W.SpendGuard(logs, prices, limit=0.05)
        # prior spend in another log: 0.04 -> room for 0.01 only; estimate 0.02+ -> must stop at once
        logs.mkdir()
        other = logs / "A1__fake_other.csv"
        with open(other, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(W.LOG_FIELDS)
            r = {k: "" for k in W.LOG_FIELDS}
            r.update(model_id_sent="fake/other", cost_usd="0.04")
            w.writerow([r[k] for k in W.LOG_FIELDS])
        with self.assertRaises(W.SpendLimitStop) as c:
            run(n=3, transport=t, d=d, guard=guard)
        self.assertEqual(len(t.requests), 0)
        self.assertIn("0.04", str(c.exception))

    def test_guard_estimates_missing_cost_from_tokens_and_stops_midrun(self):
        d = tmp()
        t = W.FakeTransport()
        prices = {"fake/model-a": (1e-5, 1e-5)}
        # each completion logs cost from tokens (100*1e-5 + 12*1e-5) = 0.00112 when total_cost lacks;
        # the pre-request estimate is ~0.02, so a 0.05 ceiling allows two requests (0.00112*n+0.02<=0.05)
        # then stops once logged spend + estimate exceeds it.
        orig = t.get_generation

        def gen(gid):
            g = orig(gid)
            g["total_cost"] = None
            return g
        t.get_generation = gen
        guard = W.SpendGuard(d / "logs", prices, limit=0.0225)
        with self.assertRaises(W.SpendLimitStop):
            run(n=50, transport=t, d=d, guard=guard)
        n = len(t.requests)
        self.assertEqual(n, 1)
        rs = rows(d / "logs" / "A0__fake_model-a.csv")
        self.assertAlmostEqual(float(rs[0]["cost_usd"]), 100 * 1e-5 + 12 * 1e-5, places=8)
        self.assertEqual(CS.check_file(d / "logs" / "A0__fake_model-a.csv", d / "pins.json"), [])

    def test_cli_exit_code_nonzero_on_spend_stop(self):
        d = tmp()
        pf = d / "prices.json"
        pf.write_text(json.dumps({"data": [{"id": "fake/model-a", "pricing": {"prompt": "0.001", "completion": "0.001"}}]}))
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = W.main(["--arm", "DRY", "--model", "fake/model-a", "--limit", "3", "--logs-dir", str(d / "l"),
                           "--pins-file", str(d / "p.json"), "--prices-file", str(pf), "--spend-limit", "1.0"])
        self.assertEqual(code, 4)
        self.assertIn("spend guard", err.getvalue())

    def test_real_price_file_loads_and_cli_fake_runs(self):
        prices = W.load_prices()
        self.assertIn("openai/gpt-5.4-mini", prices)
        d = tmp()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = W.main(["--arm", "DRY", "--model", "mistralai/mistral-nemo", "--limit", "4",
                           "--logs-dir", str(d / "l"), "--pins-file", str(d / "p.json")])
        self.assertEqual(code, 0)


class TestGateAndKey(unittest.TestCase):
    def test_openrouter_refused_without_flag_or_key(self):
        old = os.environ.pop("OPENROUTER_API_KEY", None)
        try:
            for argv in (["--arm", "DRY", "--model", "m/x", "--transport", "openrouter"],
                         ["--arm", "DRY", "--model", "m/x", "--transport", "openrouter", "--i-have-approval"]):
                with redirect_stderr(io.StringIO()) as e, redirect_stdout(io.StringIO()):
                    self.assertEqual(W.main(argv), 2)
                self.assertIn("REFUSED", e.getvalue())
        finally:
            if old is not None:
                os.environ["OPENROUTER_API_KEY"] = old

    def test_env_file_loads_only_key_line(self):
        d = tmp()
        envp = d / "fake.env"
        envp.write_text("\n".join(["OTHER_SECRET=zzz-other-value", 'export OPENROUTER_API_KEY="' + SECRET + '"',
                                   "MORE=qqq", ""]))
        old = os.environ.pop("OPENROUTER_API_KEY", None)
        out, err = io.StringIO(), io.StringIO()
        try:
            class Stub(W.FakeTransport):
                pass
            with redirect_stdout(out), redirect_stderr(err):
                code = W.main(["--arm", "DRY", "--model", "fake/model-a", "--limit", "2", "--transport", "openrouter",
                               "--i-have-approval", "--env-file", str(envp), "--logs-dir", str(d / "l"),
                               "--pins-file", str(d / "p.json")], transport=Stub())
            self.assertEqual(code, 0)
            self.assertEqual(os.environ.get("OPENROUTER_API_KEY"), SECRET)
            blob = out.getvalue() + err.getvalue() + "".join(
                p.read_text(encoding="utf-8") for p in (d / "l").rglob("*") if p.is_file()) + (d / "p.json").read_text()
            for bad in (SECRET, "zzz-other-value", "qqq"):
                self.assertNotIn(bad, blob)
            self.assertRegex(out.getvalue(), r"logged spend total in .*: \$\d+\.\d{4}")
            # env var already set: file is not consulted
            os.environ["OPENROUTER_API_KEY"] = "already-set"
        finally:
            if old is None:
                os.environ.pop("OPENROUTER_API_KEY", None)
            else:
                os.environ["OPENROUTER_API_KEY"] = old

    def test_env_file_missing_key_refused(self):
        d = tmp()
        envp = d / "e.env"
        envp.write_text("SOMETHING=1")
        old = os.environ.pop("OPENROUTER_API_KEY", None)
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = W.main(["--arm", "DRY", "--model", "m/x", "--transport", "openrouter", "--i-have-approval",
                               "--env-file", str(envp)])
            self.assertEqual(code, 2)
        finally:
            if old is not None:
                os.environ["OPENROUTER_API_KEY"] = old

    def test_key_never_in_logs(self):
        old = os.environ.get("OPENROUTER_API_KEY")
        os.environ["OPENROUTER_API_KEY"] = SECRET
        try:
            def script(body, n):
                if n == 1:
                    raise W.TransportError(f"HTTP 401 bad key {SECRET}", 401)
                return ok_resp(t, body)
            t = W.FakeTransport(script=script)
            d, t, pin, log, res = run(n=3, transport=t)
            blob = ""
            for p in d.rglob("*"):
                if p.is_file():
                    blob += p.read_text(encoding="utf-8")
            self.assertNotIn(SECRET, blob)
            self.assertIn("[REDACTED]", blob)
        finally:
            if old is None:
                os.environ.pop("OPENROUTER_API_KEY", None)
            else:
                os.environ["OPENROUTER_API_KEY"] = old

    def test_sources_do_not_touch_env_files(self):
        for f in ("run_w3.py", "check_schema.py", "local_llama1b.py"):
            s = (HERE / f).read_text(encoding="utf-8")
            self.assertNotIn(".env\"", s.replace("OPENROUTER", ""))
            self.assertNotIn("read_text(", s.split("def _read_key")[0] if "def _read_key" in s else "")


if __name__ == "__main__":
    unittest.main(verbosity=1)
