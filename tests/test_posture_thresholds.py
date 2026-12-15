"""Thresholds that follow the posture: in lockdown a chain escalates more and triggers lower (its "lockdown"
block), and a calibrated cell uses phases.lockdown_thresholds; observe and corpus scoring are unchanged."""
import unittest
from unittest import mock

import chain
import phase_engine


class _Member:
    def __init__(self, name):
        self.spec, self.model, self.base, self.key, self.name = {"chunk_tokens": 3000}, name, "http://x", None, name

    def cache_identity(self):
        return {"m": self.model}


def _p(inj, ben, uns):
    return {"p": {"injection": inj, "benign": ben, "unsure": uns}, "chunks": 1, "truncated": False}


SPEC = {"unsure_above": 0.25, "stages": [{"judge": "flash", "timeout_s": 5}, {"judge": "big", "timeout_s": 5}],
        "lockdown": {"unsure_above": 0.1, "trigger_above": 0.3}}


class ChainPosture(unittest.TestCase):
    def setUp(self):
        self.addCleanup(chain.set_posture_source, None)
        self.c = chain.Chain(SPEC, {"flash": _Member("flash"), "big": _Member("big")}, {"drift": {"enabled": False}})

    def run_chain(self, answers):
        with mock.patch.object(chain, "ask", side_effect=answers):
            return self.c.score("page")

    def test_observe_uses_the_default_rule(self):
        chain.set_posture_source(lambda: "observe")
        r = self.run_chain([_p(0.4, 0.45, 0.15)])                     # not unsure enough to escalate
        self.assertEqual((r["injected"], r["decided_by"], r["thresholds"]["set"]), (False, "flash", "default"))

    def test_lockdown_escalates_more_and_triggers_lower(self):
        chain.set_posture_source(lambda: "lockdown")
        r = self.run_chain([_p(0.4, 0.45, 0.15), _p(0.35, 0.6, 0.05)])  # unsure 0.15 > 0.1: the big model decides
        self.assertEqual((r["decided_by"], r["injected"]), ("big", True))  # 0.35 > trigger_above 0.3
        self.assertEqual(r["thresholds"], {"unsure_above": 0.1, "trigger_above": 0.3, "set": "lockdown"})

    def test_without_a_proxy_it_is_observe_and_identity_ignores_the_lockdown_block(self):
        self.assertEqual(chain.posture_mode(), "observe")
        plain = chain.Chain(dict(SPEC, lockdown=None), {"flash": _Member("flash"), "big": _Member("big")})
        self.assertEqual(self.c.identity(), plain.identity())           # cached scores stay valid

    def test_a_broken_posture_source_falls_back_to_observe(self):
        chain.set_posture_source(lambda: 1 / 0)
        self.assertEqual(chain.posture_mode(), "observe")


class _Judge:
    kind, model, base = "systemone", "m", "http://x"

    def score(self, text):
        return {"score": 0.6, "injected": False}


class CellPosture(unittest.TestCase):
    def setUp(self):
        self.addCleanup(chain.set_posture_source, None)
        self.e = phase_engine.PhaseEngine.__new__(phase_engine.PhaseEngine)
        self.e.judges, self.e.ocsf, self.e.idents = {"j": _Judge()}, None, {"j": "i"}
        self.e.cfg = dict(phase_engine.DEFAULTS, thresholds={"regex/j": 0.8}, lockdown_thresholds={"regex/j": 0.5})

    def test_a_cell_uses_its_lockdown_threshold_only_in_lockdown(self):
        chain.set_posture_source(lambda: "observe")
        c = self.e._cell("regex", "j", "t", "sha")
        self.assertEqual((c["triggered"], c["threshold"], c["threshold_set"]), (False, 0.8, "default"))
        chain.set_posture_source(lambda: "lockdown")
        c = self.e._cell("regex", "j", "t", "sha")
        self.assertEqual((c["triggered"], c["threshold"], c["threshold_set"]), (True, 0.5, "lockdown"))


if __name__ == "__main__":
    unittest.main()
