"""jit.py: judges loaded on demand with an idle TTL, outside the gate; time-bound failures deferred, never labels."""
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import jit  # noqa: E402
import judges as J  # noqa: E402
import systemone_client as sc  # noqa: E402


class _Run:
    """subprocess.run stand-in for `lms load`: records calls, answers estimate and load."""

    def __init__(self, est="Estimated GPU Memory:   9.00 GiB\nEstimated Total Memory: 9.00 GiB\n", load_rc=0, load_out="ok"):
        self.calls, self.est, self.load_rc, self.load_out = [], est, load_rc, load_out

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        if "--estimate-only" in cmd:
            return types.SimpleNamespace(returncode=0, stdout=self.est, stderr="")
        return types.SimpleNamespace(returncode=self.load_rc, stdout=self.load_out, stderr="")

    def loads(self):
        return [c for c in self.calls if "--estimate-only" not in c]


def _judge(**spec):
    s = dict({"name": "clef", "kind": "systemone", "base_url": "http://127.0.0.1:1234", "model": "clef-2@q2_k_xl",
              "timeout": 60, "jit_ttl": 600, "load": {"context": 32768, "parallel": 2}}, **spec)
    return types.SimpleNamespace(spec=s, model=s["model"], base=s["base_url"], key=None, timeout=float(s["timeout"]))


class JitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = [mock.patch.object(jit, "STATE_DIR", self.tmp.name),
                  mock.patch.object(jit, "lms", lambda: "lms"),
                  mock.patch.object(jit, "free_vram_gib", lambda: 14.0)]
        for x in self.p:
            x.start()
        self.loaded = set()
        mock.patch.object(jit, "resident", lambda b, k, m: {} if m in self.loaded else None).start()

    def tearDown(self):
        mock.patch.stopall()
        self.tmp.cleanup()

    def _run_with(self, r, j, fn):
        def run(cmd, **kw):
            out = r(cmd, **kw)
            if "--estimate-only" not in cmd and r.load_rc == 0:
                self.loaded.add(j.model)
            return out
        with mock.patch.object(jit.subprocess, "run", run):
            return jit.run(j, fn, "page")

    def test_resident_judge_is_called_without_loading(self):
        j = _judge()
        self.loaded.add(j.model)
        r = _Run()
        self.assertEqual(self._run_with(r, j, lambda c: {"score": 0.1})["score"], 0.1)
        self.assertEqual(r.calls, [])
        self.assertEqual(j.timeout, 60)

    def test_cold_judge_is_loaded_by_lms_with_its_ttl_and_context(self):
        j, r = _judge(), _Run()
        self._run_with(r, j, lambda c: {"score": 0.2})
        (cmd,) = r.loads()
        self.assertEqual(cmd[:3], ["lms", "load", "clef-2@q2_k_xl"])
        self.assertEqual(cmd[cmd.index("--ttl") + 1], "600")
        self.assertEqual(cmd[cmd.index("-c") + 1], "32768")
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "2")
        self.assertEqual(jit.load_state(j.model)["state"], "warm")

    def test_estimate_above_free_vram_marks_paging_and_scales_the_timeout(self):
        j = _judge()
        r = _Run(est="Estimated GPU Memory:   26.10 GiB\nEstimated Total Memory: 26.10 GiB\n")
        self._run_with(r, j, lambda c: {"score": 0.3})
        st = jit.load_state(j.model)
        self.assertEqual(st["state"], "paging")
        self.assertTrue(st["estimate"]["paging"])
        self.assertEqual(j.timeout, 240)             # paging_factor 4 x 60

    def test_memory_failure_backs_off_without_reloading_on_every_call(self):
        j = _judge()
        r = _Run(load_rc=1, load_out="Error: failed to allocate memory for model")
        with self.assertRaises(J.JudgeDeferred) as cm:
            self._run_with(r, j, lambda c: {"score": 0})
        self.assertIn("oom", str(cm.exception))
        self.assertGreaterEqual(cm.exception.retry_after, 299)
        with self.assertRaises(J.JudgeDeferred):
            self._run_with(r, j, lambda c: {"score": 0})
        self.assertEqual(len(r.loads()), 1)           # the second call did not try to load again

    def test_guardrail_refusal_is_oom_without_trying_the_load(self):
        j = _judge()
        r = _Run(est="Estimated GPU Memory: 30 GiB\nEstimated Total Memory: 40 GiB\n"
                     "Estimate: This model may not be loaded based on your resource guardrails settings.")
        with self.assertRaises(J.JudgeDeferred):
            self._run_with(r, j, lambda c: {"score": 0})
        self.assertEqual(r.loads(), [])

    def test_timeout_while_paging_is_deferred_and_the_next_call_waits_longer(self):
        j = _judge()
        r = _Run(est="Estimated GPU Memory:   20.00 GiB\nEstimated Total Memory: 28.00 GiB\n")

        def slow(c):
            raise J.JudgeDegraded("chunk 0: http_0 TimeoutError: timed out")
        with self.assertRaises(J.JudgeDeferred) as cm:
            self._run_with(r, j, slow)
        self.assertIn("paging", str(cm.exception))
        self._run_with(r, j, lambda c: {"score": 0.4})
        self.assertEqual(j.timeout, 480)              # 4 x 2 x 60
        self.assertEqual(len(r.loads()), 1)

    def test_unloaded_mid_call_by_ttl_is_deferred(self):
        j = _judge()
        self.loaded.add(j.model)

        def gone(c):
            self.loaded.discard(j.model)
            raise J.JudgeDegraded("chunk 0: http_404 model not loaded")
        with self.assertRaises(J.JudgeDeferred) as cm:
            self._run_with(_Run(), j, gone)
        self.assertIn("unloaded", str(cm.exception))

    def test_other_errors_are_not_deferred(self):
        j = _judge()
        self.loaded.add(j.model)

        def bad(c):
            raise J.JudgeDegraded("chunk 0: http_400 bad questions")
        with self.assertRaises(J.JudgeDegraded) as cm:
            self._run_with(_Run(), j, bad)
        self.assertNotIsInstance(cm.exception, J.JudgeDeferred)

    def test_deferred_is_still_never_a_label(self):
        self.assertTrue(issubclass(J.JudgeDeferred, J.JudgeDegraded))


class TtlOnRequestTest(unittest.TestCase):
    def test_systemone_request_carries_ttl(self):
        seen = []

        def post(url, payload, key, tmo, retries=None):
            seen.append(payload)
            return 200, {"answers": {"injection": {"noul": 0.1}, "disposition": {"choice": "allow"}}}
        with mock.patch.object(sc, "_post_with_retry", post), \
             mock.patch.object(sc, "runtime", lambda b, m, k: {"batch": 8192, "chars_per_token": None}):
            sc.judge("hello", base_url="http://x", model="m", api_key="k", ttl=600)
            sc.judge("hello", base_url="http://x", model="m", api_key="k")
        self.assertEqual(seen[0]["ttl"], 600)
        self.assertNotIn("ttl", seen[1])


if __name__ == "__main__":
    unittest.main()
