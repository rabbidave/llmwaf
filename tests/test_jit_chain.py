"""The 27B (wafchain's deferred stage) through jit.py: loaded outside the gate, "not yet" retried without using
attempts, and a stage that never answered is an error -- never the early verdict passed off as validated."""
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import chain  # noqa: E402
import event_store  # noqa: E402
import jit  # noqa: E402
import judges as J  # noqa: E402
import main  # noqa: E402
import phase_engine  # noqa: E402


def _member(**spec):
    s = dict({"name": "pplx27b", "kind": "systemone", "base_url": "http://127.0.0.1:1234",
              "model": "pplx-decider-v1.3-27b", "timeout": 120, "jit_ttl": 120}, **spec)
    return types.SimpleNamespace(spec=s, kind="systemone", name="pplx27b", model=s["model"], base=s["base_url"],
                                 key=None, timeout=120.0)


class AskTest(unittest.TestCase):
    def test_a_jit_member_goes_through_jit_run(self):
        seen = []

        def run(judge, fn, content):
            seen.append(judge.name)
            return {"p": {"benign": 0.1, "injection": 0.8, "unsure": 0.1}, "chunks": 1}
        with mock.patch.object(jit, "run", run):
            chain.ask(_member(), "page", 30)
        self.assertEqual(seen, ["pplx27b"])

    def test_a_resident_member_is_asked_directly(self):
        with mock.patch.object(jit, "run") as run, \
             mock.patch.object(chain, "ask_systemone", lambda j, c, t: {"p": {}, "chunks": 1}):
            chain.ask(_member(jit_ttl=None), "page", 30)
        run.assert_not_called()

    def test_a_member_that_is_loading_is_a_not_yet_stage(self):
        ch = chain.Chain({"name": "w", "stages": [{"judge": "flash"}, {"judge": "pplx27b", "defer": True}]},
                         {"flash": _member(name="flash", jit_ttl=None), "pplx27b": _member()})

        def loading(*a, **k):
            raise J.JudgeDeferred("loading: lms load in progress", retry_after=45)
        with mock.patch.object(chain, "ask", loading):
            s = ch._run_stage(1, "page", None)
        self.assertEqual((s["status"], s["not_yet"], s["retry_after"]), ("error", True, 45.0))


class AmendCellTest(unittest.TestCase):
    def _cell(self, trail):
        eng = types.SimpleNamespace(judges={"wafchain": types.SimpleNamespace(model="m", base="b")}, ocsf=None)
        run = types.SimpleNamespace(run=lambda deadline: {"chain": trail, "score": 0.2, "injected": False,
                                                          "score_source": "chain:last_score:error"})
        return phase_engine.PhaseEngine.amend_cell(eng, {"judge": "wafchain", "phase": "regex", "run": run},
                                                   time.time() + 60)

    def test_a_deferred_stage_that_did_not_answer_is_an_error_not_a_verdict(self):
        c = self._cell([{"stage": 1, "status": "ok"},
                        {"stage": 2, "judge": "pplx27b", "status": "error", "deferred": True,
                         "why": "JudgeDeferred: loading", "not_yet": True, "retry_after": 45.0}])
        self.assertIn("deferred stage 2", c["error"])
        self.assertTrue(c["not_yet"])
        self.assertEqual(c["retry_after"], 45.0)

    def test_a_deferred_stage_that_answered_is_a_verdict(self):
        c = self._cell([{"stage": 1, "status": "ok"}, {"stage": 2, "status": "ok", "deferred": True}])
        self.assertNotIn("error", c)


class NotYetAmendTest(unittest.TestCase):
    def _handler(self, store, eng, posture):
        h = main.SafeAgentsHandler.__new__(main.SafeAgentsHandler)
        h._store = lambda: store
        h._phase_get = lambda: eng
        h._posture = lambda: posture
        h._phase_trigger = lambda *a, **k: None
        self.unavailable = []
        h._judge_unavailable = lambda *a, **k: self.unavailable.append(a)
        return h

    def test_not_yet_is_retried_without_using_attempts_then_the_verdict_lands(self):
        store = event_store.EventStore(os.path.join(tempfile.mkdtemp(prefix="sa-notyet-"), "store"), {})
        hsh = "d" * 64
        store.begin(hsh, None)
        store.complete(hsh, "allow", {"source": "inline"})
        answers = ["not_yet", "not_yet", "not_yet", "block"]
        done = threading.Event()

        class Run:
            window_s = 60.0

            def describe(self):
                return {"stage": 2, "judge": "pplx27b"}

        class Eng:
            def amend_cell(self, d, deadline):
                a = answers.pop(0)
                if not answers:
                    done.set()
                if a == "not_yet":
                    return {"phase": "regex", "judge": "wafchain", "error": "loading", "not_yet": True,
                            "retry_after": 0.01}
                return {"phase": "regex", "judge": "wafchain", "triggered": True}

        # max_attempts 1: any counted retry would give up; not-yet results must not count
        h = self._handler(store, Eng(), {"mode": "lockdown", "amend_max_attempts": 1, "amend_backoff_s": 0.01})
        before = main.SafeAgentsHandler._counters.get("chain_amend_not_yet", 0)
        h._chain_amend_async(hsh, [{"phase": "regex", "judge": "wafchain", "run": Run()}], None, True)
        self.assertTrue(done.wait(10))
        for _ in range(100):
            rec = store.lookup(hsh)
            if rec.get("disposition") == "block":
                break
            time.sleep(0.02)
        self.assertEqual(rec["disposition"], "block")
        self.assertEqual(main.SafeAgentsHandler._counters["chain_amend_not_yet"] - before, 3)
        self.assertEqual(self.unavailable, [])        # loading is not an outage, even in lockdown


if __name__ == "__main__":
    unittest.main()
