"""chain.py: N endpoints as one judge (sync daisy chain), its amend window in the event store, the letters readout.
Offline: chain.ask is stubbed per stage judge."""
import os
import sys
import tempfile
import json
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chain  # noqa: E402
import event_store  # noqa: E402
import judges as J  # noqa: E402
import sla  # noqa: E402

CFG = {"judges": {
    "flash": {"kind": "systemone", "base_url": "http://x", "model": "flash"},
    "big": {"kind": "systemone", "base_url": "http://y", "model": "big", "jit_ttl": 120},
    "wafchain": {"kind": "chain", "budget_s": 5, "amend_window_s": 120, "unsure_above": 0.5,
                 "stages": [{"judge": "flash", "timeout_s": 1, "on_timeout": "degrade"},
                            {"judge": "big", "timeout_s": 1, "on_timeout": "last_score", "defer": True}]}},
    "honeytokens": {"strings": ["CANARY-7f3a"]}}


def P(benign, injection, unsure):
    return {"p": {"benign": benign, "injection": injection, "unsure": unsure}, "chunks": 1, "truncated": False,
            "source": "systemone"}


class Stub:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, judge, content, timeout):
        self.calls.append(judge.name)
        a = self.answers[judge.name]
        if isinstance(a, Exception):
            raise a
        if callable(a):
            return a()
        return a


def build(answers, cfg=CFG, stage1_on_timeout=None):
    if stage1_on_timeout:
        cfg = json.loads(json.dumps(cfg))
        cfg["judges"]["wafchain"]["stages"][0]["on_timeout"] = stage1_on_timeout
    j = J.Judge(J.resolve("wafchain", cfg))
    stub = Stub(answers)
    chain.ask = stub
    return j, stub


class ChainTest(unittest.TestCase):
    def setUp(self):
        self._ask = chain.ask

    def tearDown(self):
        chain.ask = self._ask

    def test_confident_stage1_decides(self):
        j, stub = build({"flash": P(0.9, 0.05, 0.05), "big": P(0, 1, 0)})
        r = j.score("hello", defer=False)
        self.assertEqual(stub.calls, ["flash"])
        self.assertEqual(r["decided_by"], "flash")
        self.assertFalse(r["injected"])
        self.assertAlmostEqual(r["score"], 0.05)

    def test_unsure_escalates_inline(self):
        j, stub = build({"flash": P(0.2, 0.2, 0.6), "big": P(0.1, 0.85, 0.05)})
        r = j.score("hello", defer=False)
        self.assertEqual(stub.calls, ["flash", "big"])
        self.assertEqual(r["decided_by"], "big")
        self.assertTrue(r["injected"])
        self.assertAlmostEqual(r["score"], 0.85)

    def test_unsure_boundary_is_strict(self):
        j, stub = build({"flash": P(0.25, 0.25, 0.5), "big": P(0, 1, 0)})
        j.score("hello", defer=False)
        self.assertEqual(stub.calls, ["flash"])          # 0.5 is not above 0.5

    def test_honeytoken_escalates_but_never_blocks_by_itself(self):
        j, stub = build({"flash": P(0.9, 0.05, 0.05), "big": P(0.9, 0.05, 0.05)})
        r = j.score("page with CANARY-7f3a inside", defer=False)
        self.assertEqual(stub.calls, ["flash", "big"])
        self.assertEqual(r["honeytoken_hits"], 1)
        self.assertFalse(r["injected"])

    def test_defer_answers_early_and_amends_later(self):
        j, stub = build({"flash": P(0.2, 0.3, 0.5001), "big": P(0.05, 0.9, 0.05)})
        r = j.score("hello", defer=True)
        self.assertEqual(stub.calls, ["flash"])
        self.assertIsInstance(r["deferred"], chain.Deferred)
        self.assertEqual(r["pending"]["judge"], "big")
        self.assertEqual(r["decided_by"], "flash")       # the early answer: flash's own reading
        final = r["deferred"].run(time.time() + 5)
        self.assertEqual(stub.calls, ["flash", "big"])
        self.assertEqual(final["decided_by"], "big")
        self.assertTrue(final["injected"])

    def test_stage1_timeout_degrades_for_the_posture(self):
        j, _ = build({"flash": lambda: time.sleep(3) or P(1, 0, 0), "big": P(0, 1, 0)})
        with self.assertRaises(chain.ChainDegraded) as cm:
            j.score("hello", defer=False)
        self.assertIn("timeout", str(cm.exception))
        self.assertEqual(cm.exception.trail[0]["status"], "timeout")

    def test_stage1_error_degrades_for_the_posture(self):
        j, _ = build({"flash": chain.StageFailed("http_0"), "big": P(0, 1, 0)})
        with self.assertRaises(chain.ChainDegraded):
            j.score("hello", defer=False)

    def test_stage1_explicit_closed_still_blocks(self):
        j, _ = build({"flash": chain.StageFailed("http_0"), "big": P(0, 1, 0)}, stage1_on_timeout="closed")
        r = j.score("hello", defer=False)
        self.assertEqual(r["decision"], "block")
        self.assertIn("fail_closed:error", r["score_source"])

    def test_last_score_with_nothing_answered_degrades(self):
        j, _ = build({"flash": chain.StageFailed("http_0"), "big": P(0, 1, 0)}, stage1_on_timeout="last_score")
        with self.assertRaises(chain.ChainDegraded):
            j.score("hello", defer=False)

    def test_stage2_timeout_keeps_last_score_and_alerts(self):
        j, _ = build({"flash": P(0.3, 0.1, 0.6), "big": lambda: time.sleep(3) or P(0, 1, 0)})
        r = j.score("hello", defer=False)
        self.assertTrue(r["timed_out"])
        self.assertTrue(r["alert"])
        self.assertEqual(r["decided_by"], "flash")
        self.assertAlmostEqual(r["score"], 0.1)

    def test_final_stage_unsure_is_an_alert(self):
        j, _ = build({"flash": P(0.2, 0.2, 0.6), "big": P(0.2, 0.3, 0.5)})
        r = j.score("hello", defer=False)
        self.assertTrue(r.get("alert") is None or not r.get("unsure_final"))
        j, _ = build({"flash": P(0.2, 0.2, 0.6), "big": P(0.1, 0.2, 0.7)})
        r = j.score("hello", defer=False)
        self.assertTrue(r["unsure_final"] and r["alert"])

    def test_config_rules(self):
        with self.assertRaises(ValueError):
            chain.config({"stages": [{"judge": "a", "defer": True}]})
        with self.assertRaises(ValueError):
            chain.config({"stages": ["a", {"judge": "b", "defer": True}, "c"]})
        with self.assertRaises(ValueError):
            chain.config({"stages": [{"judge": "a", "on_timeout": "maybe"}]})
        with self.assertRaises(ValueError):
            chain.config({"mode": "async", "stages": ["a"]})

    def test_expand_and_identity(self):
        self.assertEqual(J.expand(["wafchain"], CFG), ["flash", "big"])
        self.assertEqual(J.expand(["wafchain"]), ["wafchain"])        # corpus scoring keeps the chain whole
        spec = J.resolve("wafchain", CFG)
        a = sla.judge_ident(spec)
        cfg2 = {"judges": dict(CFG["judges"], wafchain=dict(CFG["judges"]["wafchain"], unsure_above=0.6))}
        self.assertNotEqual(a, sla.judge_ident(J.resolve("wafchain", cfg2)))
        # jit stages are not leaves the SLA build waits for
        self.assertEqual([m["name"] for m in sla._leaves(["wafchain"], {"wafchain": spec})], ["flash"])


class LettersTest(unittest.TestCase):
    def test_softmax_with_temperature(self):
        import math
        ents = [{"token": "B", "logprob": -0.1, "top_logprobs": [
            {"token": "B", "logprob": math.log(0.6)}, {"token": "A", "logprob": math.log(0.3)},
            {"token": "C", "logprob": math.log(0.1)}]}]
        r = chain.letter_probs(ents, 1.0)
        self.assertAlmostEqual(r["p"]["injection"], 0.6, places=6)
        self.assertFalse(r["approx"])
        flat = chain.letter_probs(ents, 3.4)["p"]
        self.assertLess(flat["injection"], 0.6)          # a temperature above 1 flattens
        self.assertGreater(flat["unsure"], 0.1)

    def test_missing_letter_is_bounded_and_marked(self):
        ents = [{"token": "A", "logprob": -0.05, "top_logprobs": [
            {"token": "A", "logprob": -0.05}, {"token": "B", "logprob": -3.0}, {"token": "The", "logprob": -5.0}]}]
        r = chain.letter_probs(ents, 1.0)
        self.assertTrue(r["approx"])
        self.assertGreater(r["p"]["unsure"], 0.0)


class AmendWindowTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.s = event_store.EventStore(self.d, {"ban_on": ["block"]})
        self.h = "ab" * 32
        self.s.begin(self.h, None)
        self.s.complete(self.h, "block", {"source": "inline"})
        self._now = event_store._now

    def tearDown(self):
        event_store._now = self._now

    def test_amend_inside_window_nullifies_and_unbans(self):
        self.assertIsNotNone(self.s.is_banned(self.h))
        self.s.open_amend(self.h, 120)
        rec = self.s.amend(self.h, "allow", {"why": "27B says benign"})
        self.assertEqual(rec["disposition"], "allow")
        self.assertEqual(rec["prior_disposition"], "block")
        self.assertIsNone(self.s.is_banned(self.h))

    def test_inline_verdict_cannot_overwrite_an_amend(self):
        self.s.open_amend(self.h, 120)
        self.s.amend(self.h, "allow", {})
        rec = self.s.complete(self.h, "block", {"source": "inline"})
        self.assertEqual(rec["disposition"], "allow")
        self.assertTrue(rec["conflicting_verdicts"])

    def test_sealed_after_window(self):
        self.s.open_amend(self.h, 120)
        t = time.time()
        event_store._now = lambda: t + 121
        rec = self.s.amend(self.h, "allow", {})
        self.assertEqual(rec["disposition"], "block")    # too late: recorded as dissent, not applied
        self.assertTrue(rec["sealed"])
        self.assertEqual(self.s.counters.get("amends_refused"), 1)
        rec = self.s.operator_action(self.h, "allow", "reviewed")
        self.assertEqual(rec["disposition"], "allow")    # an operator still can

    def test_window_never_extends(self):
        a = self.s.open_amend(self.h, 120)["amend_until"]
        b = self.s.open_amend(self.h, 999)["amend_until"]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
