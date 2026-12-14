"""F3 hands its eval scores to the SLA calibrator (sla.seed_db): merged in one transaction, never overwriting a
score the calibrator already has, so its 500-pair stage needs no rescoring."""
import os
import sqlite3
import tempfile
import unittest

import bsp_corpus  # bench/ is on sys.path via conftest
import sla

HERE = os.path.dirname(os.path.abspath(__file__))

ROW = "INSERT INTO scores (pair_id, arm, view, judge, input_mode, ident, injected, score) VALUES (?,?,?,?,?,?,?,?)"


def _db(path, rows):
    st = bsp_corpus.Store(path)
    st.db.executemany(ROW, rows)
    st.db.execute("INSERT INTO selection VALUES ('markdown', 0, 'p0')")
    st.db.commit()
    st.db.close()


def _scores(path):
    con = sqlite3.connect(path)
    try:
        return {(p, a): s for p, a, s in con.execute("SELECT pair_id, arm, score FROM scores")}
    finally:
        con.close()


class Seed(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="seed-")
        self.seed, self.db = os.path.join(self.tmp, "eval.sqlite"), os.path.join(self.tmp, "sla", "scores.sqlite")
        _db(self.seed, [("p0", "benign", "markdown", "wafchain", "regex", "i1", 0, 0.1),
                        ("p0", "injected", "markdown", "wafchain", "regex", "i1", 1, 0.9),
                        ("p1", "benign", "markdown", "wafchain", "regex", "i1", 0, 0.2)])

    def test_merges_once_and_keeps_what_the_calibrator_scored(self):
        _db(self.db, [("p0", "benign", "markdown", "wafchain", "regex", "i1", 0, 0.55)])
        self.assertEqual(sla.merge_scores(self.db, self.seed), 2)
        self.assertEqual(_scores(self.db), {("p0", "benign"): 0.55, ("p0", "injected"): 0.9, ("p1", "benign"): 0.2})
        self.assertEqual(sla.merge_scores(self.db, self.seed), 0)        # idempotent

    def test_creates_the_calibrator_db_and_reports_a_missing_seed(self):
        os.makedirs(os.path.dirname(self.db))
        self.assertEqual(sla.merge_scores(self.db, self.seed), 3)
        self.assertEqual(sla.merge_scores(self.db, os.path.join(self.tmp, "absent.sqlite")), "no seed db")

    def test_an_older_calibrator_schema_takes_the_common_columns(self):
        os.makedirs(os.path.dirname(self.db))
        con = sqlite3.connect(self.db)
        con.execute("CREATE TABLE scores (pair_id TEXT, arm TEXT, view TEXT, judge TEXT, input_mode TEXT, ident TEXT,"
                    " injected INT, score REAL, error TEXT, PRIMARY KEY (pair_id, arm, view, judge, input_mode, ident))")
        con.commit()
        con.close()
        self.assertEqual(sla.merge_scores(self.db, self.seed), 3)

    def test_the_shipped_config_seeds_from_the_eval_db(self):
        import json
        p = os.path.join(HERE, "..", "event_schema.json")
        with open(p if os.path.exists(p) else os.path.join(HERE, "..", "event_schema.example.json"), encoding="utf-8") as f:
            raw = json.load(f)
        if raw.get("_published"):
            self.skipTest("checks the operator's own F3 seeding; this is the published, scrubbed config")
        cfg = sla.config(raw)
        self.assertEqual((cfg["checkpoints"], cfg["seed_db"]), ([500, None], "../runs/eval/scores.sqlite"))


if __name__ == "__main__":
    unittest.main()
