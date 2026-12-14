"""The config must validate, run the phase engine on the wafchain cascade only (since 2026-12-10) -- regex view >
stage 1 pplx-decider-flash IQ2_XS (Docker :11437, answers inline) > stage 2 pplx-decider 27B (deferred: answers
late and amends) -- and never grant kill authority before an SLA has been calibrated into phases.thresholds.
The example config (what the wheel ships) keeps its portable default judges and builds its SLA by itself."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import event_schema  # noqa: E402

SHIPPED = (lambda p: p if os.path.exists(p) else os.path.join(os.path.dirname(p), "event_schema.example.json"))(os.path.join(ROOT, "event_schema.json"))   # operator config, else the example
CANDIDATES = {"pplx-decider-flash-v1.3-iq2_xs", "pplx-decider-v1.3-27b"}
EXAMPLE = os.path.join(ROOT, "event_schema.example.json")


class TestShippedConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = event_schema.load_config(SHIPPED)

    def test_phase_engine_uses_only_candidate_models(self):
        if self.cfg.get("_published"):
            self.skipTest("checks the operator's own deployment; this is the published, scrubbed config")
        ph = self.cfg["phases"]
        self.assertTrue(ph["enabled"])
        self.assertEqual(ph["judges"], ["wafchain"])
        self.assertEqual((ph["views"], ph["stage1"]), (["regex"], 0.5))
        J = self.cfg["judges"]
        chain = J["wafchain"]
        self.assertEqual(chain["kind"], "chain")
        stages = chain["stages"]
        self.assertEqual([s["judge"] for s in stages], ["flash", "pplx27b"])
        self.assertEqual({J[s["judge"]]["model"] for s in stages}, CANDIDATES)
        self.assertTrue(all(J[s["judge"]]["kind"] == "systemone" for s in stages))
        # stage 1 answers inline and degrades (posture decides); stage 2 is deferred and keeps the last score
        self.assertEqual((stages[0]["on_timeout"], stages[0].get("defer", False)), ("degrade", False))
        self.assertEqual((stages[1]["on_timeout"], stages[1]["defer"]), ("last_score", True))
        self.assertLess(stages[0]["timeout_s"], stages[1]["timeout_s"])
        self.assertEqual(self.cfg["sla"]["inputs"], "regex")

    def test_boots_in_observe_and_never_kills_uncalibrated(self):
        self.assertEqual(self.cfg["posture"]["mode"], "observe")
        ph = self.cfg["phases"]
        self.assertFalse(ph["kill_in_observe"])
        # A degraded cell never triggers (no kill, no ban): "open", or "posture" (observe fails open; only
        # lockdown blocks the one request when posture.fail_closed).
        self.assertIn(ph["fail"], ("open", "posture"))
        # Kill authority comes from a measured SLA (bsp_conformal --emit-thresholds), not from defaults.
        self.assertEqual(ph["thresholds"], {})

    def test_escalation_on_and_cools_down_in_seven_minutes(self):
        esc = self.cfg["posture"]["escalation"]
        self.assertEqual((esc["enabled"], esc["cooldown_s"]), (True, 420))
        self.assertNotIn("auto", esc)  # SLA-gated approval path retired 2026-12-11
        self.assertIn("desktop", esc["notify"])
        ex = event_schema.load_config(EXAMPLE)
        self.assertTrue(ex["sla"]["auto_calibrate"])                # shipped: no SLA -> build one from BrowseSafe++
        for name in ex["phases"]["judges"]:  # portable default: every judge it names is defined in the example
            for j in name.split(">"):
                self.assertIn(j, ex["judges"], name)

    def test_no_mongo_anywhere_in_the_package(self):
        for dirpath, _, files in os.walk(ROOT):
            if "__pycache__" in dirpath or os.sep + "sla" in dirpath:
                continue
            for f in files:
                if f.endswith((".py", ".json", ".md", ".ps1", ".txt")) and f != os.path.basename(__file__):
                    with open(os.path.join(dirpath, f), encoding="utf-8", errors="replace") as fh:
                        self.assertNotIn("pymongo", fh.read().lower(), f)

    def test_no_retired_judges(self):
        raw = json.dumps(self.cfg["judges"]).lower()
        # clef is back (2026-12-07) as a comparison decision endpoint, scored on its own; never a phase judge
        self.assertNotIn("clef", self.cfg["phases"]["judges"])
        for gone in ("guardian", "granite"):    # Granite Guardian (3.2 and 4.1) was removed from the code base
            self.assertNotIn(gone, raw)


if __name__ == "__main__":
    unittest.main()
