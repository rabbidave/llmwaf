"""Judge drift: the window, the baseline it captures, PSI against it, a changed judge starting over, the baseline file
as the truth; and the payload limits (chunk_tokens x max_chunks) that decide how much of a payload a judge reads."""
import os
import tempfile
import unittest
from unittest import mock

import chain
import drift
import http_judge as hj

LIM = {"chunk_tokens": 3000, "max_chunks": 8, "reads_tokens": 24000}


def ok(p, chunks=1, truncated=False, ms=100.0):
    return {"status": "ok", "p": {"injection": p, "benign": 1 - p, "unsure": 0.0}, "chunks": chunks,
            "truncated": truncated, "ms": ms, "unsure": False}


class _Home(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="drift-")
        p = mock.patch.dict(os.environ, {"LLMWAF_HOME": self.home})
        p.start()
        self.addCleanup(p.stop)

    def d(self, window=10):
        return drift.Drift({"drift": {"window": window}})


class Window(_Home):
    def test_rates_and_limits_are_reported(self):
        d = self.d()
        for i in range(4):
            d.record("flash", "id1", LIM, 2000, ok(0.9 if i == 0 else 0.1, truncated=i == 3))
        d.record("flash", "id1", LIM, 2000, {"status": "timeout", "ms": 15000.0})
        j = d.snapshot()["judges"]["flash"]
        self.assertEqual((j["calls"], j["ok"], j["timeouts"]), (5, 4, 1))
        self.assertEqual((j["fire_rate"], j["truncated_rate"]), (0.25, 0.2))
        self.assertEqual(j["limits"]["reads_tokens"], 24000)
        self.assertIsNone(j["vs_baseline"])                                  # no full window yet

    def test_a_full_window_becomes_the_baseline_and_a_shift_shows_as_psi(self):
        d = self.d()
        for _ in range(10):
            d.record("flash", "id1", LIM, 2000, ok(0.02))
        self.assertTrue(os.path.exists(os.path.join(drift.home(), "baseline.json")))
        self.assertEqual(d.snapshot()["judges"]["flash"]["vs_baseline"]["psi_p_injection"], 0.0)
        for _ in range(10):                                                  # same judge, new traffic
            d.record("flash", "id1", LIM, 60000, ok(0.97))
        vb = d.snapshot()["judges"]["flash"]["vs_baseline"]
        self.assertGreater(vb["psi_p_injection"], 0.25)
        self.assertGreater(vb["psi_payload_size"], 0.25)
        self.assertEqual(vb["d_fire_rate"], 1.0)
        self.assertEqual(drift.Drift({"drift": {"window": 10}}).baseline["flash"]["identity"], "id1")   # persisted

    def test_a_changed_judge_starts_over(self):
        d = self.d()
        for _ in range(10):
            d.record("flash", "id1", LIM, 2000, ok(0.02))
        d.record("flash", "id2", dict(LIM, max_chunks=16), 2000, ok(0.02))
        j = d.snapshot()["judges"]["flash"]
        self.assertEqual((j["calls"], j["limits"]["max_chunks"]), (1, 16))
        self.assertIn("stale", j["vs_baseline"])
        for _ in range(9):
            d.record("flash", "id2", LIM, 2000, ok(0.02))
        self.assertIn("psi_p_injection", d.snapshot()["judges"]["flash"]["vs_baseline"])

    def test_removing_the_baseline_file_resets_a_running_window(self):
        d = self.d()
        for _ in range(10):
            d.record("flash", "id1", LIM, 2000, ok(0.02))
        self.assertTrue(drift.reset_baseline())
        self.assertIsNone(d.snapshot()["judges"]["flash"]["vs_baseline"])
        self.assertFalse(drift.reset_baseline())

    def test_snapshots_append_and_disabled_records_nothing(self):
        d = self.d()
        d.record("flash", "id1", LIM, 10, ok(0.1))
        p = d.append_snapshot()
        d.append_snapshot()
        self.assertEqual(len(open(p, encoding="utf-8").read().splitlines()), 2)
        off = drift.Drift({"drift": {"enabled": False}})
        off.record("flash", "id1", LIM, 10, ok(0.1))
        self.assertEqual((off.snapshot()["judges"], off.append_snapshot()), ({}, None))


class _Judge:
    def __init__(self, spec):
        self.spec, self.model, self.base, self.key = spec, "m", "http://127.0.0.1:9", None

    def cache_identity(self):
        return dict(self.spec)


class PayloadLimits(_Home):
    TEXT = "x" * (3000 * 4 * 12)                                             # 12 pieces at 3000 tokens

    def run_systemone(self, spec):
        answer = {"answers": {"verdict": {"probabilities": {"benign": 0.9, "injection": 0.05, "unsure": 0.05}}}}
        with mock.patch.object(chain.sc, "_post_with_retry", return_value=(200, answer)) as post:
            r = chain.ask_systemone(_Judge(spec), self.TEXT, 5.0)
        return r, post.call_count

    def test_max_chunks_bounds_how_much_is_read(self):
        r, calls = self.run_systemone({"chunk_tokens": 3000})
        self.assertEqual((r["chunks"], r["truncated"], calls), (8, True, 8))    # default: 24k tokens read
        r, calls = self.run_systemone({"chunk_tokens": 3000, "max_chunks": 12})
        self.assertEqual((r["chunks"], r["truncated"], calls), (12, False, 12))
        r, calls = self.run_systemone({"chunk_tokens": 6000})                  # bigger pieces, fewer calls
        self.assertEqual((r["chunks"], r["truncated"], calls), (6, False, 6))

    def test_http_judge_pieces_take_the_same_limit(self):
        self.assertEqual(hj._chunks(self.TEXT, 3000)[1], True)
        parts, truncated = hj._chunks(self.TEXT, 3000, 12)
        self.assertEqual((len(parts), truncated), (12, False))

    def test_every_chain_stage_call_lands_in_the_window(self):
        d = drift.Drift({"drift": {"window": 10}})
        c = chain.Chain({"stages": [{"judge": "flash", "timeout_s": 5}]},
                        {"flash": _Judge({"chunk_tokens": 3000, "max_chunks": 12})}, {"drift": {"window": 10}})
        with mock.patch.object(drift, "_DRIFT", d), \
                mock.patch.object(chain, "ask", return_value={"p": {"benign": 0.1, "injection": 0.8, "unsure": 0.1},
                                                              "chunks": 12, "truncated": False}):
            c._run_stage(0, self.TEXT, None)
        j = d.snapshot()["judges"]["flash"]
        self.assertEqual((j["calls"], j["fire_rate"], j["limits"]["reads_tokens"], j["chars_max"]),
                         (1, 1.0, 36000, len(self.TEXT)))


if __name__ == "__main__":
    unittest.main()
