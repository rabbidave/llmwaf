"""The escalation rule (feedback.md section 4, decided 2026-12-11), row by row.

| event                                   | observe                         | lockdown (escalated)           |
| injection (any stage, calibrated or not) | engage lockdown at once         | block, restart the cooldown    |
| judge timeout / no verdict              | not an escalation (fail open)   | restart the cooldown           |
| unsure at the deepest stage             | alert only                      | unchanged                      |
| sealed late verdict = injection         | engage (event stays sealed)     | restart the cooldown           |
"""

import importlib.util
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
sys.path.insert(0, SA)
import escalation  # noqa: E402
import event_store  # noqa: E402

spec = importlib.util.spec_from_file_location("safeagents_main_rule", os.path.join(SA, "main.py"))
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _esc():
    sent = []
    n = escalation.Notifier(channels=["dashboard"])
    orig = n.send
    n.send = lambda *a, **k: (sent.append(a[0]), orig(*a, **k))[1]
    clk = Clock()
    e = escalation.Escalation(escalation.config({}, cooldown_s=420), n, clock=clk)
    e.mode("observe")
    return e, clk, sent


class FakeEnforcer:
    def __init__(self):
        self.logged, self.killed = [], []

    def _log(self, rec):
        self.logged.append(rec)

    def kill(self, client, ev):
        self.killed.append(ev)
        return {"action": "kill", "done": True}


class Rule(unittest.TestCase):
    def setUp(self):
        self.esc, self.clk, self.sent = _esc()
        self._saved = main.SafeAgentsHandler._escalation
        main.SafeAgentsHandler._escalation = self.esc
        self.addCleanup(setattr, main.SafeAgentsHandler, "_escalation", self._saved)
        self.h = main.SafeAgentsHandler.__new__(main.SafeAgentsHandler)
        self.enf = FakeEnforcer()
        self.thresholds = {}
        self.h._phase_cfg = lambda: {"thresholds": self.thresholds, "kill_on_trigger": False}
        self.h._enforcer_get = lambda: self.enf

    def trigger(self, cells, enforce=False, late=False):
        trig = ["%s/%s" % (c["phase"], c["judge"]) for c in cells if c.get("triggered")]
        return self.h._phase_trigger(
            {"triggered": trig, "cells": cells, "stage": "pre_filter", "merkle": {}, "late": late},
            {"name": "agent.exe", "pid": 7},
            "h" * 64,
            enforce,
        )

    INJ = {"phase": "regex", "judge": "wafchain", "triggered": True}

    # row 1: injection
    def test_observe_uncalibrated_injection_engages_lockdown_at_once(self):
        a = self.trigger([self.INJ])
        self.assertEqual(a["escalation"]["escalation"], "engaged")
        self.assertEqual(self.esc.mode("observe"), "lockdown")
        self.assertEqual(self.sent, ["escalation"])  # notified (log, dashboard, desktop)
        self.assertEqual(a["reason"], "uncalibrated")  # still uncalibrated: alert, no kill
        self.assertEqual(self.enf.killed, [])

    def test_calibrated_injection_does_not_wait_for_approval(self):
        self.thresholds = {"regex/wafchain": 0.5}
        a = self.trigger([self.INJ])
        self.assertEqual(a["escalation"]["escalation"], "engaged")

    def test_injection_in_escalated_lockdown_restarts_the_cooldown(self):
        self.trigger([self.INJ])
        self.clk.t += 400
        a = self.trigger([self.INJ], enforce=True)
        self.assertEqual(a["escalation"]["escalation"], "extended")
        self.clk.t += 400
        self.assertEqual(self.esc.mode("observe"), "lockdown")  # 800 s after engaging, 400 after the restart
        self.clk.t += 21
        self.assertEqual(self.esc.mode("observe"), "observe")

    def test_operator_lockdown_is_left_alone(self):
        self.esc.mode("lockdown")
        a = self.trigger([self.INJ], enforce=True)
        self.assertEqual(a["escalation"]["escalation"], "operator_lockdown")
        self.assertEqual(self.sent, [])

    # row 3: unsure at the deepest stage, and a hand-off that has no final verdict yet
    def test_unsure_final_alerts_only(self):
        a = self.trigger([dict(self.INJ, unsure_final=True)])
        self.assertNotIn("escalation", a)
        self.assertEqual(self.esc.mode("observe"), "observe")
        self.assertEqual(a["action"], "alert")

    def test_unsure_final_above_an_sla_threshold_alerts_only(self):
        # the SLA-gated (calibrated-trigger) escalation path is retired: a threshold no longer escalates
        self.thresholds = {"regex/wafchain": 0.5}
        a = self.trigger([dict(self.INJ, unsure_final=True)])
        self.assertNotIn("escalation", a or {})
        self.assertEqual(self.esc.mode("observe"), "observe")

    def test_a_cell_handed_to_a_deferred_stage_is_not_a_verdict_yet(self):
        self.trigger([dict(self.INJ, pending={"stage": 2, "judge": "pplx27b"})])
        self.assertEqual(self.esc.mode("observe"), "observe")

    # row 2: timeout / no verdict
    def test_unavailable_judge_in_observe_is_not_an_escalation(self):
        r = self.h._judge_unavailable("h" * 64, "pre_filter")
        self.assertEqual(r["escalation"], "none")
        self.assertEqual(self.esc.mode("observe"), "observe")

    def test_unavailable_judge_keeps_an_escalated_lockdown_from_lapsing(self):
        self.trigger([self.INJ])
        for _ in range(5):  # judges down for 5 x 400 s: lockdown holds throughout
            self.clk.t += 400
            self.assertEqual(self.h._judge_unavailable("h" * 64, "chain-amend")["escalation"], "extended")
            self.assertEqual(self.esc.mode("observe"), "lockdown")
        self.clk.t += 421
        self.assertEqual(self.esc.mode("observe"), "observe")  # judges back, quiet for the cooldown

    def test_unavailable_judge_in_operator_lockdown_changes_nothing(self):
        self.esc.mode("lockdown")
        self.assertEqual(self.h._judge_unavailable("h" * 64, "lockdown")["escalation"], "operator_lockdown")

    # row 4: a late verdict
    def test_late_injection_verdict_engages(self):
        a = self.trigger([self.INJ], late=True)
        self.assertEqual(a["escalation"]["escalation"], "engaged")

    def test_disabled_escalation_never_engages(self):
        self.esc.cfg["enabled"] = False
        a = self.trigger([self.INJ])
        self.assertEqual(a["escalation"]["escalation"], "disabled")
        self.assertEqual(self.esc.mode("observe"), "observe")


class LateVerdict(unittest.TestCase):
    def test_sealed_event_keeps_its_verdict_and_records_the_late_one(self):
        st = event_store.EventStore(os.path.join(tempfile.mkdtemp(prefix="sa-late-"), "store"), {})
        h = "a" * 64
        st.begin(h, None)
        st.complete(h, "allow", {"source": "inline"})
        st.open_amend(h, 0.05)
        time.sleep(0.1)
        rec = st.amend(h, "block", {"stage": "stage2"})
        self.assertEqual(rec["disposition"], "allow")  # sealed: unchanged
        self.assertTrue(rec["sealed"])
        self.assertEqual((rec["late_verdict"]["disposition"], rec["late_verdict"]["stage"]), ("block", "stage2"))


class Config(unittest.TestCase):
    def test_legacy_auto_key_is_ignored(self):
        self.assertNotIn("auto", escalation.config({"posture": {"escalation": {"auto": True}}}))


if __name__ == "__main__":
    unittest.main()
