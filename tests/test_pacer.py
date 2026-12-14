"""pacer.py: batch calls yield to live traffic (foreground cap + gap) and adapt when idle (AIMD)."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import pacer as P  # noqa: E402


class Pacing(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="pacer-")
        self.old = os.environ.get("LLMWAF_HOME")
        os.environ["LLMWAF_HOME"] = self.home
        P.Pacer._all.clear()
        P.Pacer._mode = ("background", "idle", 0.0)

    def tearDown(self):
        if self.old is None:
            os.environ.pop("LLMWAF_HOME", None)
        else:
            os.environ["LLMWAF_HOME"] = self.old
        P.Pacer._mode = ("background", "idle", 0.0)

    def cfg(self, **k):
        return dict(P.DEFAULTS, user_input=False, **k)

    def test_aimd_ramps_when_clean_and_halves_on_error_or_slow_call(self):
        p = P.Pacer("d1", 8, self.cfg())
        self.assertEqual(p.limit, 1.0)                                   # starts low, earns the ramp
        for _ in range(40):                                              # 20 ms: well above a coarse (15.6 ms) timer,
            with p.slot(1000):                                           # so timer jitter never reads as a slow call
                time.sleep(0.02)
        self.assertGreater(p.limit, 5.0)
        before = p.limit
        with self.assertRaises(RuntimeError):
            with p.slot(1000):
                raise RuntimeError("timeout")
        self.assertAlmostEqual(p.limit, before / 2)
        self.assertEqual(p.errors, 1)
        before = p.limit
        with p.slot(1000):                                               # far slower per 1k chars than the median
            time.sleep(0.2)
        self.assertAlmostEqual(p.limit, max(1.0, before / 2))
        with p.slot(50000):                                              # slow but long: not a backoff
            time.sleep(0.03)
        self.assertEqual(p.last_why, "clean")

    def test_live_traffic_caps_batch_calls_and_spaces_them(self):
        p = P.Pacer("lfm3", 4, self.cfg(gap_s=0.05))
        p.limit = 4.0
        P.beat()                                                         # the proxy just judged a request
        self.assertEqual(P.Pacer.mode(p.cfg)[0], "foreground")
        peak, starts, lock = [0], [], threading.Lock()

        def call():
            with p.slot(1000):
                with lock:
                    starts.append(time.monotonic())
                    peak[0] = max(peak[0], p.in_flight)
                time.sleep(0.01)
        ts = [threading.Thread(target=call) for _ in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(10)
        self.assertEqual(peak[0], 1)
        starts.sort()
        self.assertGreaterEqual(min(b - a for a, b in zip(starts, starts[1:])), 0.045)

    def test_idle_runs_at_the_earned_limit_and_status_is_written(self):
        p = P.Pacer("d1", 4, self.cfg(idle_s=0.0))
        p.limit = 4.0
        P.beat()
        P.Pacer._mode = ("background", "idle", 0.0)
        self.assertEqual(P.Pacer.mode(p.cfg)[0], "background")          # the beat is older than idle_s = 0
        peak, lock = [0], threading.Lock()

        def call():
            with p.slot(1000):
                with lock:
                    peak[0] = max(peak[0], p.in_flight)
                time.sleep(0.05)
        ts = [threading.Thread(target=call) for _ in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(10)
        self.assertGreaterEqual(peak[0], 3)
        P.Pacer.status_path = os.path.join(self.home, "pacer.json")
        P.Pacer.write_status(True)
        s = json.load(open(P.Pacer.status_path))
        self.assertEqual((s["mode"], s["judges"]["d1"]["done"]), ("background", 8))

    def test_lower_priority_in_a_child_process(self):
        import subprocess
        code = ("import sys; sys.path.insert(0, %r); import pacer, os; print(pacer.lower_priority('below_normal'));"
                "print(pacer.lower_priority('normal'))") % os.path.join(HERE, "..")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30).stdout.split("\n")
        if os.name == "nt":                     # Windows: deliberately left at default priority
            self.assertEqual(out[0], "normal (priority is not changed on Windows)")
        else:
            self.assertTrue(out[0].startswith("below_normal (nice "), out)
        self.assertEqual(out[1], "normal")

    def test_disabled_and_platform(self):
        self.assertEqual(P.build({"d1": 4}, {"sla": {"pacer": {"enabled": False}}}), {})
        if os.name != "nt":
            self.assertIsNone(P.user_idle_s())


if __name__ == "__main__":
    unittest.main()
