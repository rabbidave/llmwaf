"""bench/sla_plan.py: corpus-size requirements, the KS check, and the current SLA from a partly scored corpus."""
from conftest import set_env  # noqa: E402
import hashlib
import json
import os
import random
import sqlite3
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "bench")))
sys.path.insert(0, os.path.join(HERE, ".."))

import bsp_conformal  # noqa: E402
import sla_plan  # noqa: E402
import sla  # noqa: E402


class TestRequirements(unittest.TestCase):
    def test_defaults_for_six_cells(self):
        r = sla_plan.requirements(cells=6)
        n = r["need"]
        self.assertEqual(n["floor"]["calibration_benign"], 573)
        self.assertEqual(n["budget"]["calibration_benign"], 2122)
        self.assertEqual(n["ci"]["test_pairs"], 2401)
        self.assertEqual(n["shape"]["pairs"], 2050)
        self.assertEqual((r["binding"], r["pairs"]), ("ci", 4802))

    def test_budget_is_the_smallest_n_that_spends_use(self):
        a, d = 0.05 / 6, 0.05 / 6
        n = sla_plan.requirements(cells=6)["need"]["budget"]["calibration_benign"]
        self.assertGreaterEqual(sla_plan.budget_use(n, a, d), 0.5)
        self.assertLess(sla_plan.budget_use(n - 1, a, d), 0.5)

    def test_floor_is_the_smallest_n_that_certifies(self):
        a, d = 0.05 / 6, 0.05 / 6
        n = sla_plan.requirements(cells=6)["need"]["floor"]["calibration_benign"]
        self.assertIsNotNone(sla_plan.pac_k(n, a, d))
        self.assertIsNone(sla_plan.pac_k(n - 1, a, d))

    def test_pac_k_agrees_with_bsp_conformal(self):
        rng = random.Random(1)
        for n in (60, 300, 1000):
            xs = [rng.random() for _ in range(n)]
            tau, k = bsp_conformal.pac_threshold(xs, 0.05, 0.05)
            self.assertEqual(sorted(xs)[sla_plan.pac_k(n, 0.05, 0.05) - 1], tau)

    def test_errors_and_tighter_settings_need_more(self):
        base = sla_plan.requirements(cells=6)["pairs"]
        self.assertEqual(sla_plan.requirements(cells=6, error_rate=0.1)["pairs"], -(-4802 * 10 // 9))
        self.assertGreater(sla_plan.requirements(cells=6, halfwidth=0.01)["pairs"], base)
        self.assertGreater(sla_plan.requirements(cells=6, confidence=0.99)["pairs"], base)
        self.assertEqual(sla_plan.requirements(cells=6, epsilon=0.01)["binding"], "shape")


class TestKS(unittest.TestCase):
    def test_same_and_shifted(self):
        rng = random.Random(2)
        x = [rng.gauss(0, 1) for _ in range(800)]
        y = [rng.gauss(0, 1) for _ in range(800)]
        z = [rng.gauss(0.5, 1) for _ in range(800)]
        self.assertGreater(sla_plan.ks_2samp(x, y)[1], 0.01)
        D, p = sla_plan.ks_2samp(x, z)
        self.assertGreater(D, 0.1)
        self.assertLess(p, 1e-6)
        self.assertEqual(sla_plan.ks_2samp([], x), (None, None))


def _db(path, n_sel=400, n_scored=300, outside=50, record=True, seed=42, rev="r1"):
    """One judge, one phase: benign ~ U(0, .5), malicious ~ U(.3, 1). Scores the first n_scored of the selection
    order plus `outside` pairs that are not in the prefix and have much longer pages."""
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE pages (pair_id TEXT, arm TEXT, view TEXT, chars INT);
        CREATE TABLE judges (judge TEXT, ident TEXT, spec TEXT, first_seen REAL);
        CREATE TABLE scores (pair_id TEXT, arm TEXT, view TEXT, judge TEXT, input_mode TEXT, ident TEXT,
                             score REAL, error TEXT, ts REAL);
        CREATE TABLE runs (started REAL, args TEXT, manifest TEXT);
        CREATE TABLE selection (view TEXT, rank INT, pair_id TEXT);
    """)
    ids = ["p%04d" % i for i in range(n_sel + outside + 100)]
    order = sorted(ids, key=lambda p: hashlib.sha256(("%s\0%s\0%s" % (rev, p, seed)).encode()).digest())
    rng = random.Random(3)
    db.execute("INSERT INTO judges VALUES ('d1', 'old', '{}', 1), ('d1', 'new', '{\"model\": \"m\"}', 2)")
    tail = order[n_sel + 50:n_sel + 50 + outside]          # beyond the recorded selection: out of order
    t = 1000.0
    for p in order[:n_scored] + tail:
        for arm, lo, hi in (("benign", 0.0, 0.5), ("malicious", 0.3, 1.0)):
            db.execute("INSERT INTO pages VALUES (?,?,?,?)",
                       (p, arm, "markdown", rng.randint(1000, 5000) * (10 if p in tail else 1)))
            db.execute("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?)",
                       (p, arm, "markdown", "d1", "raw", "new", rng.uniform(lo, hi), None, t))
            db.execute("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?)",      # stale ident: ignored
                       (p, arm, "markdown", "d1", "raw", "old", 0.99, None, t))
            t += 36.0
    if record:
        db.executemany("INSERT INTO selection VALUES (?,?,?)", [("markdown", i, p) for i, p in enumerate(order[:n_sel])])
    db.execute("INSERT INTO runs VALUES (0, ?, '{}')",
               (json.dumps({"n_pairs": n_sel, "views": "markdown", "revision": rev, "seed": seed}),))
    db.commit()
    db.close()
    return order


class TestCurrentSLA(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(prefix="sla-plan-"), "scores.sqlite")

    def test_prefix_only_and_provisional(self):
        order = _db(self.path)
        r = sla_plan.current_sla(self.path, ["d1"], inputs=("raw",))
        self.assertEqual((r["selection"], r["prefix_pairs"], r["selection_pairs"]), ("recorded", 300, 400))
        cell = r["cells"]["payload/d1"]
        self.assertTrue(cell["certifiable"])
        cal = sorted(s for s in self._benign(order[:300]) if s[0] == "calib")
        tau, _ = bsp_conformal.pac_threshold([x for _, x in cal], 0.05, 0.05)
        self.assertEqual(cell["tau"], tau)                         # certified on the prefix, current ident only
        self.assertLess(cell["tau"], 0.5)
        lo, hi = cell["test_fpr_ci"]
        self.assertTrue(lo <= cell["test_fpr"] <= hi)
        self.assertEqual(r["status"], "provisional")               # 300 < 4802-ish
        self.assertIn("ci", r["unmet"])
        self.assertEqual(r["outside_prefix"]["pairs"], 50)
        self.assertLess(r["outside_prefix"]["ks_p"], 1e-6)          # the out-of-order pages are longer
        self.assertAlmostEqual(r["pairs_per_hour"], 50.0, delta=1.0)  # one current-ident row per 36 s, 2 rows per pair
        self.assertIsNotNone(r["eta_hours"])
        md = sla_plan.markdown(r)
        self.assertIn("PROVISIONAL", md)

    def test_rebuilt_selection_matches_recorded(self):
        _db(self.path, n_scored=400, record=False)               # legacy DB: the --n-pairs 400 run finished
        r = sla_plan.current_sla(self.path, ["d1"], inputs=("raw",))
        self.assertTrue(r["selection"].startswith("rebuilt"))
        self.assertEqual(r["prefix_pairs"], 400)
        self.assertEqual(r["outside_prefix"]["pairs"], 50)

    def test_sufficient_when_every_requirement_is_met(self):
        _db(self.path)
        r = sla_plan.current_sla(self.path, ["d1"], inputs=("raw",), halfwidth=0.2, epsilon=0.2, use=0.1)
        self.assertEqual((r["status"], r["unmet"]), ("sufficient", []))

    def _benign(self, pids):
        db = sqlite3.connect(self.path)
        rows = dict(db.execute("SELECT pair_id, score FROM scores WHERE arm='benign' AND ident='new'"))
        db.close()
        return [(bsp_conformal.split_of(p, sla_plan.DEFAULTS["salt"], 0.5), rows[p]) for p in pids]


class TestAutoCheckpoint(unittest.TestCase):
    def test_auto_resolves_to_the_requirement_and_validates(self):
        tmp = tempfile.mkdtemp(prefix="sla-auto-")
        set_env(self, SAFEAGENTS_SLA_DIR=tmp)
        s = sla.SLA({"judges": {}, "phases": {"judges": ["d1", "lfm3"]}, "sla": {"checkpoints": [2000, "auto"]}})
        self.assertEqual(s.target("auto", {"judges": ["d1", "lfm3"]}), 4802)
        self.assertEqual(s.target(2000, {}), 2000)
        json.dump({"requirements": {"error_rate": 0.0128}}, open(os.path.join(tmp, "current_sla.json"), "w"))
        self.assertEqual(s.target("auto", {"judges": ["d1", "lfm3"]}), 4865)
        for bad in ({"checkpoints": ["many"]}, {"checkpoints": [True]}, {"confidence": 1.0}, {"halfwidth": 0},
                    {"use": 1.5}, {"epsilon": -0.1}):
            with self.assertRaises(ValueError, msg=bad):
                sla.config({"sla": bad})


class TestRecordedSelection(unittest.TestCase):
    def test_nested_orders_keep_the_longer_and_a_new_order_replaces(self):
        import bsp_corpus
        st = bsp_corpus.Store(os.path.join(tempfile.mkdtemp(prefix="sel-"), "s.sqlite"))
        rows = lambda: [r[0] for r in st.db.execute("SELECT pair_id FROM selection WHERE view='m' ORDER BY rank")]  # noqa: E731
        st.selection("m", ["a", "b", "c", "d"])
        st.selection("m", ["a", "b"])                              # a shorter run of the same order: kept longer
        self.assertEqual(rows(), ["a", "b", "c", "d"])
        st.selection("m", ["a", "b", "c", "d", "e"])
        self.assertEqual(rows(), ["a", "b", "c", "d", "e"])
        st.selection("m", ["x", "a"])                              # another seed or revision: replaced
        self.assertEqual(rows(), ["x", "a"])


class PoolCheck(unittest.TestCase):
    def test_99_9_needs_3688_benign_per_source_and_dp_needs_far_more(self):
        import sla_plan as P
        r = P.pool_check({"browsesafe-pp": 7506, "singstreambench": 167}, alpha=0.001, delta=0.05, cells=1,
                         calib_frac=0.5, dp_epsilon=1.0)
        self.assertTrue(r["pooled"]["ok"])                         # 3,836 >= 2,995 over the mixture
        self.assertEqual(r["sources"]["browsesafe-pp"]["mondrian_need"], 3688)
        self.assertTrue(r["sources"]["browsesafe-pp"]["mondrian_ok"])
        self.assertFalse(r["mondrian_ok"])                         # SingStreamBench alone cannot carry a promise
        self.assertGreater(r["dp"]["need_per_source"], 30000)
        k = P.pac_k(r["dp"]["need_per_source"], 0.001, 0.025)
        self.assertGreaterEqual(r["dp"]["need_per_source"] - k, r["dp"]["rank_slack"])


if __name__ == "__main__":
    unittest.main()
