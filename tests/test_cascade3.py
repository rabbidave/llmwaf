"""Three-stage cascade 'screen>judge>arbiter': stage 2 is asked at or above stage1; where stage 2's score is in the
idk band, stage 3 arbitrates. Offline: each stage's score() is stubbed."""
import os
import sqlite3
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))
import judges as J  # noqa: E402
import sla_plan  # noqa: E402

CFG = {"phases": {"stage1": 0.5, "idk": [0.2, 0.8]},
       "judges": {"s": {"kind": "prompt", "base_url": "http://x"}, "j": {"kind": "systemone", "base_url": "http://x"},
                  "a": {"kind": "systemone", "base_url": "http://x"}}}


def cascade(s1, s2, s3):
    c = J.Judge(J.resolve("s>j>a", CFG))
    calls = []
    for p, v in zip(c.parts, (s1, s2, s3)):
        p.score = (lambda v, n: (lambda content: calls.append(n) or {"score": v, "injected": v > 0.5}))(v, p.name)
    return c.score("page"), calls


class Cascade3(unittest.TestCase):
    def test_below_stage1_is_zero_and_asks_nobody_else(self):
        r, calls = cascade(0.1, 0.9, 0.9)
        self.assertEqual((r["score"], calls), (0.0, ["s"]))

    def test_confident_judge_decides(self):
        for s2 in (0.95, 0.05):
            r, calls = cascade(0.7, s2, 0.5)
            self.assertEqual((r["score"], calls), (s2, ["s", "j"]))

    def test_idk_band_goes_to_the_arbiter(self):
        r, calls = cascade(0.7, 0.5, 0.91)
        self.assertEqual((r["score"], calls, r["stage3"]["judge"], r.get("idk")), (0.91, ["s", "j", "a"], "a", True))

    def test_band_edges_are_inclusive(self):
        self.assertEqual(cascade(0.7, 0.2, 0.33)[0]["score"], 0.33)
        self.assertEqual(cascade(0.7, 0.8, 0.33)[0]["score"], 0.33)

    def test_identity_includes_the_band(self):
        self.assertEqual(J.Judge(J.resolve("s>j>a", CFG)).cache_identity()["idk"], [0.2, 0.8])

    def test_gates_for_corpus_scoring(self):
        g = J.gates(["s>j>a"], CFG)
        self.assertEqual(g["j"], ("s", 0.5, float("inf")))
        self.assertEqual(g["a"], ("j", 0.2, 0.8))

    def test_four_stages_refused(self):
        with self.assertRaises(ValueError):
            J.resolve("s>j>a>s", CFG)

    def test_sla_plan_composite_matches_the_live_rule(self):
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE scores (pair_id, arm, view, judge, input_mode, ident, score, error, ts)")
        rows = {"p1": (0.1, None, None), "p2": (0.9, 0.95, None), "p3": (0.9, 0.5, 0.3), "p4": (0.9, 0.5, None)}
        for p, (a, b, c) in rows.items():
            for j, v in (("s", a), ("j", b), ("a", c)):
                if v is not None:
                    db.execute("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?)", (p, "benign", "md", j, "regex", "i", v, None, 1.0))
        load = {(x, "regex") for x in "sja"}
        latest = {x: ("i", 0) for x in "sja"}
        s, _ = sla_plan._rows(db, "md", load, latest, {"s>j>a": ["s", "j", "a"]}, 0.5, ["regex"], (0.2, 0.8))
        got = {p: s.get((p, "benign", "s>j>a", "regex")) for p in rows}
        self.assertEqual(got, {"p1": (0.0, None), "p2": (0.95, None), "p3": (0.3, None), "p4": None})


if __name__ == "__main__":
    unittest.main()
