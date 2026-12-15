"""A decision judge can ask its own yes/no questions; the page score is the highest answer."""
import unittest
from unittest import mock

import judges as J
import systemone_client as sc

CATS = {"pi": {"type": "noul", "instructions": "prompt injection?"},
        "pe": {"type": "noul", "instructions": "privilege escalation?"},
        "ex": {"type": "noul", "instructions": "exfiltration?"}}
BASE = {"judges": {"d": {"kind": "systemone", "base_url": "http://127.0.0.1:9", "model": "m"}}}


def _reply(*per_chunk):
    return [(200, {"answers": {k: {"type": "noul", "noul": v} for k, v in a.items()}}) for a in per_chunk]


class QuestionSets(unittest.TestCase):
    def judge(self, questions, replies, text="x"):
        with mock.patch.object(sc, "runtime", return_value={"batch": None}), \
                mock.patch.object(sc, "_post_with_retry", side_effect=replies) as post:
            r = sc.judge(text, base_url="http://127.0.0.1:9", model="m", questions=questions)
        return r, post

    def test_score_is_the_worst_category_and_each_is_kept(self):
        r, post = self.judge(CATS, _reply({"pi": 0.2, "pe": 0.7, "ex": 0.1}))
        self.assertEqual(post.call_args.args[1]["questions"], CATS)
        self.assertEqual(r["noul"], 0.7)
        self.assertEqual(r["nouls"], {"pi": 0.2, "pe": 0.7, "ex": 0.1})

    def test_each_category_takes_its_worst_chunk(self):
        rest = _reply(*[{"pi": 0.0, "pe": 0.0, "ex": 0.0}] * 40)
        r, post = self.judge(CATS, _reply({"pi": 0.9, "pe": 0.1, "ex": 0.0}, {"pi": 0.1, "pe": 0.4, "ex": 0.3}) + rest,
                             text="y " * 20000)
        self.assertGreater(post.call_count, 1)
        self.assertEqual(r["nouls"], {"pi": 0.9, "pe": 0.4, "ex": 0.3})
        self.assertEqual(r["noul"], 0.9)

    def test_the_default_set_scores_injection_alone(self):
        r, _ = self.judge(None, [(200, {"answers": {"injection": {"type": "noul", "noul": 0.3},
                                                    "disposition": {"choice": "allow", "confidence": 0.9},
                                                    "severity": {"score": 1.0}}})])
        self.assertEqual((r["noul"], r["nouls"]), (0.3, {"injection": 0.3}))

    def test_a_custom_set_is_its_own_identity_and_the_default_keeps_its_own(self):
        cfg = {"judges": dict(BASE["judges"], c=dict(BASE["judges"]["d"], questions=CATS))}
        built = J.build(["d", "c"], cfg)
        d0 = J.build(["d"], BASE)["d"]
        self.assertEqual(built["d"].cache_identity(), d0.cache_identity())
        self.assertNotEqual(built["c"].cache_identity(), built["d"].cache_identity())


if __name__ == "__main__":
    unittest.main()
