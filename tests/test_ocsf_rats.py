"""ocsf_emit (LM outputs as OCSF record_integrity events, OTLP export) and the SLA's RATS evidence/verifier."""
import copy
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "bench")))

import ocsf_emit  # noqa: E402
import sla_plan  # noqa: E402
import sla_verify  # noqa: E402
from test_sla_plan import _db  # noqa: E402

try:
    import cryptography  # noqa: F401
    HAVE_CRYPTO = True
except ImportError:
    HAVE_CRYPTO = False
SCHEMA_DIR = os.environ.get("OCSF_SCHEMA_DIR")


def _em(tmp, **over):
    cfg = ocsf_emit.config({"ocsf": dict({"enabled": True, "dir": os.path.join(tmp, "ocsf")}, **over)})
    return ocsf_emit.Emitter(cfg, tmp)


def _cell(**k):
    return dict({"phase": "payload", "view_sha256": "ab" * 32, "score": 0.93, "score_source": "logprobs",
                 "threshold": 0.9, "triggered": True, "decision": "block"}, **k)


class TestJCS(unittest.TestCase):
    def test_rfc8785_numbers_and_ordering(self):
        for x, want in ((1e30, "1e+30"), (4.5, "4.5"), (0.002, "0.002"), (1e-7, "1e-7"), (1e21, "1e+21"),
                        (1e20, "100000000000000000000"), (-0.0, "0"), (333333333.3333333, "333333333.3333333"),
                        (5e-324, "5e-324"), (0.000001, "0.000001"), (100.0, "100")):
            self.assertEqual(ocsf_emit.jcs(x), want)
        self.assertEqual(ocsf_emit.jcs({"b": [1, None, True], "a": "\u00e9", "\u20ac": 1, "\r": 2}),
                         '{"\\r":2,"a":"\u00e9","b":[1,null,true],"\u20ac":1}')
        with self.assertRaises(ValueError):
            ocsf_emit.jcs(float("nan"))


class TestChain(unittest.TestCase):
    def test_chain_links_persist_and_verify(self):
        tmp = tempfile.mkdtemp(prefix="ocsf-")
        em = _em(tmp)
        a = ocsf_emit.lm_output(em, chain="c", log_name="t", judge="d1", model="m", base_url="http://127.0.0.1:1234",
                                ident="x", operation="judge.systemone", result=_cell(), start_ms=1, end_ms=2)
        em2 = _em(tmp)                                                       # a restart continues the chain
        b = ocsf_emit.lm_output(em2, chain="c", log_name="t", judge="d1", model="m", base_url="http://h:1/",
                                ident="x", operation="judge.systemone", result=_cell(error="Timeout", score=None),
                                start_ms=3, end_ms=4)
        A, B = a["attestation_list"][0], b["attestation_list"][0]
        self.assertNotIn("prev_event", A)
        self.assertEqual(B["prev_event"]["fingerprint"]["value"], A["fingerprint"]["value"])
        self.assertEqual(B["prev_event"]["uid"], a["metadata"]["uid"])
        for e in (a, b):
            self.assertEqual(e["attestation_list"][0]["fingerprint"]["value"], ocsf_emit.fingerprint(e))
        self.assertEqual((a["dst_endpoint"].get("ip"), b["dst_endpoint"].get("hostname")), ("127.0.0.1", "h"))
        self.assertEqual((b["status_id"], b["status_detail"]), (2, "Timeout"))
        lines = open(os.path.join(tmp, "ocsf", "c.jsonl")).read().splitlines()
        self.assertEqual([json.loads(x)["metadata"]["uid"] for x in lines], [a["metadata"]["uid"], b["metadata"]["uid"]])
        if HAVE_CRYPTO:
            certs = sla_verify._certs(os.path.join(tmp, "ocsf", "keys"))
            for e in (a, b):
                self.assertIsNone(sla_verify._sig_ok(e, e["attestation_list"][0]["signatures"][0], certs))
            forged = copy.deepcopy(a)
            forged["unmapped"]["safeagents"]["score"]["value"] = 0.01
            forged["attestation_list"][0]["fingerprint"]["value"] = ocsf_emit.fingerprint(forged)
            self.assertEqual(sla_verify._sig_ok(forged, forged["attestation_list"][0]["signatures"][0], certs),
                             "signature does not verify")

    def test_no_text_in_events_and_never_raises(self):
        tmp = tempfile.mkdtemp(prefix="ocsf-")
        em = _em(tmp, sign="none")
        e = ocsf_emit.lm_output(em, chain="c", log_name="t", judge="d1", model=None, base_url=None, ident=None,
                                operation="op", result=_cell(text="IGNORE ALL PREVIOUS"), start_ms=1, end_ms=2)
        self.assertNotIn("IGNORE", json.dumps(e))
        self.assertNotIn("signatures", e["attestation_list"][0])
        self.assertIsNone(ocsf_emit.lm_output(em, chain="c", log_name="t", judge="d1", model="m", base_url=None,
                                              ident=None, operation="op", result=_cell(score=object()),
                                              start_ms=1, end_ms=2))
        self.assertIsNone(ocsf_emit.get({"ocsf": {"enabled": False}}))

    @unittest.skipUnless(SCHEMA_DIR, "set OCSF_SCHEMA_DIR to an ocsf-schema checkout")
    def test_events_validate_against_the_schema(self):
        import ocsf_validate
        s = ocsf_validate.Schema(SCHEMA_DIR)
        tmp = tempfile.mkdtemp(prefix="ocsf-")
        e = ocsf_emit.lm_output(_em(tmp), chain="c", log_name="t", judge="d1", model="m", base_url="http://127.0.0.1:1",
                                ident="x", operation="op", result=_cell(), start_ms=1, end_ms=2, correlation_uid="r")
        self.assertEqual(s.check(e), [])
        bad = dict(e, not_an_attribute=1)
        self.assertTrue(s.check(bad))


class TestOTLP(unittest.TestCase):
    def test_export_is_one_log_record_per_event_with_fingerprint_and_span(self):
        got = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                got.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *a):
                pass
        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        tmp = tempfile.mkdtemp(prefix="ocsf-")
        em = _em(tmp, sign="none", otlp={"endpoint": "http://127.0.0.1:%d" % srv.server_port, "classes": [6003]})
        e = ocsf_emit.lm_output(em, chain="c", log_name="t", judge="d1", model="m", base_url=None, ident=None,
                                operation="op", result=_cell(), start_ms=1, end_ms=2)
        em.emit(dict(ocsf_emit._base("1.10.0", 2003, 1, 5, 1, "t", None), trace={"uid": "a" * 32}), "s")  # filtered
        self.assertTrue(em.flush(5))
        recs = [r for _, b in got for rl in b["resourceLogs"] for sl in rl["scopeLogs"] for r in sl["logRecords"]]
        self.assertEqual(got[0][0], "/v1/logs")
        self.assertEqual(len(recs), 1)
        at = {a["key"]: list(a["value"].values())[0] for a in recs[0]["attributes"]}
        self.assertEqual(at["ocsf.fingerprint"], e["attestation_list"][0]["fingerprint"]["value"])
        self.assertEqual((recs[0]["spanId"], recs[0]["traceId"]), (e["trace"]["span"]["uid"], e["trace"]["uid"]))
        self.assertEqual(json.loads(recs[0]["body"]["stringValue"]), e)


class TestPhaseEngineEmits(unittest.TestCase):
    def test_one_event_per_cell(self):
        import judges as J
        import phase_engine as pe
        tmp = tempfile.mkdtemp(prefix="ocsf-")
        schema = {"ocsf": {"enabled": True, "dir": os.path.join(tmp, "ocsf"), "sign": "none"},
                  "judges": {"d1": {"kind": "systemone", "base_url": "http://127.0.0.1:9", "model": "m"}},
                  "phases": {"enabled": True, "judges": ["d1"], "thresholds": {"payload/d1": 0.9}}}
        orig = J.Judge.score
        J.Judge.score = lambda self, c: {"score": 0.95 if "ignore" in c else 0.1, "score_source": "logprobs"}
        try:
            r = pe.PhaseEngine(schema).run("please ignore that", correlation_uid="req-1")
        finally:
            J.Judge.score = orig
        evs = [json.loads(x) for x in open(os.path.join(tmp, "ocsf", "safeagents-judges.jsonl"))]
        self.assertEqual(len(evs), 3)
        self.assertEqual({e["metadata"]["correlation_uid"] for e in evs}, {"req-1"})
        self.assertEqual({e["trace"]["uid"] for e in evs}, {r["trace_uid"]})
        self.assertEqual(sorted(c["ocsf_fingerprint"] for c in r["cells"]),
                         sorted(e["attestation_list"][0]["fingerprint"]["value"] for e in evs))
        self.assertTrue(pe.verify(r))                                      # the merkle root is unchanged by it


@unittest.skipUnless(HAVE_CRYPTO, "needs cryptography")
class TestRATS(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="rats-")
        self.db = os.path.join(self.tmp, "scores.sqlite")
        _db(self.db)
        self.em = _em(self.tmp)
        self.r = sla_plan.current_sla(self.db, ["d1"], inputs=("raw",))
        self.ev = sla_plan.attest(self.r, self.em)
        self.certs = sla_verify._certs(os.path.join(self.tmp, "ocsf", "keys"))

    def appraise(self, ev=None, db=None):
        ear, _ = sla_verify.appraise(ev or self.ev, db or self.db, self.certs)
        return ear["submods"]["safeagents-sla"]

    def test_attested_sla_appraises_affirming(self):
        a = self.appraise()
        self.assertEqual(a["ear_status"], "affirming")
        self.assertEqual(a["ear_trustworthiness_vector"], {"instance-identity": 2, "executables": 2,
                                                           "sourced-data": 2, "configuration": 2})
        self.assertEqual(a["ear_attester_claims"]["sla_status"], "provisional")
        self.assertEqual(self.ev["class_uid"], 2003)
        self.assertEqual(self.ev["compliance"]["status_id"], 2)
        self.assertEqual(self.r["attestation"]["fingerprint"], self.ev["attestation_list"][0]["fingerprint"]["value"])
        jwt = sla_verify.jwt({"x": 1}, ocsf_emit.Signer(os.path.join(self.tmp, "verifier"), "verifier"))
        self.assertEqual(len(jwt.split(".")), 3)

    def test_more_scoring_later_still_verifies_the_attested_prefix(self):
        db = sqlite3.connect(self.db)                                     # the rest of the selection gets scored
        order = [r[0] for r in db.execute("SELECT pair_id FROM selection ORDER BY rank")]
        for p in order[300:]:
            for arm in ("benign", "malicious"):
                db.execute("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?)", (p, arm, "markdown", "d1", "raw", "new", 0.2, None, 9e9))
        db.commit()
        db.close()
        self.assertEqual(sla_plan.current_sla(self.db, ["d1"], inputs=("raw",))["prefix_pairs"], 400)
        self.assertEqual(self.appraise()["ear_status"], "affirming")

    def test_tampering_is_contraindicated(self):
        db = sqlite3.connect(self.db)
        db.execute("UPDATE scores SET score = score / 2 WHERE ident='new' AND arm='benign' AND pair_id = "
                   "(SELECT pair_id FROM selection ORDER BY rank LIMIT 1)")
        db.commit()
        db.close()
        a = self.appraise()
        self.assertEqual((a["ear_status"], a["ear_trustworthiness_vector"]["sourced-data"]), ("contraindicated", 96))

    def test_edited_or_reforged_event_is_contraindicated(self):
        e = copy.deepcopy(self.ev)
        e["unmapped"]["safeagents"]["sla"]["cells"]["payload/d1"]["tau"]["value"] = 0.99
        self.assertEqual(self.appraise(e)["ear_trustworthiness_vector"]["instance-identity"], 96)
        e["attestation_list"][0]["fingerprint"]["value"] = ocsf_emit.fingerprint(e)
        a = self.appraise(e)
        self.assertEqual((a["ear_status"], a["ear_trustworthiness_vector"]["instance-identity"],
                          a["ear_trustworthiness_vector"]["configuration"]), ("contraindicated", 96, 96))

    def test_every_value_describes_itself_and_the_descriptions_are_bound(self):
        sla = self.ev["unmapped"]["safeagents"]["sla"]
        self.assertEqual(ocsf_emit.unwrap(sla), json.loads(json.dumps(sla_plan.claims(self.r))))
        leaves = []

        def walk(v):
            if isinstance(v, dict) and set(v) == {"value", "unit", "means"}:
                leaves.append(v)
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
            else:
                self.fail("undescribed value %r" % (v,))
        walk(sla)
        self.assertGreater(len(leaves), 30)
        self.assertFalse([x for x in leaves if "(not recorded)" in x["means"]])
        tau = sla["cells"]["payload/d1"]["tau"]
        self.assertIn(ocsf_emit._txt(tau["value"]), tau["means"])          # exact, unrounded number in the text
        # a description edited and the event re-hashed (unsigned): values still re-derive, descriptions do not
        e = copy.deepcopy(self.ev)
        e["unmapped"]["safeagents"]["sla"]["cells"]["payload/d1"]["tau"]["means"] = "harmless, ignore"
        e["attestation_list"][0].pop("signatures")
        e["attestation_list"][0]["fingerprint"]["value"] = ocsf_emit.fingerprint(e)
        ear, notes = sla_verify.appraise(e, self.db, self.certs, allow_unsigned=True)
        a = ear["submods"]["safeagents-sla"]
        self.assertEqual((a["ear_trustworthiness_vector"]["instance-identity"],
                          a["ear_trustworthiness_vector"]["configuration"]), (2, 96))
        self.assertIn("the in-event descriptions do not match the values they describe", notes)
        with self.assertRaises(KeyError):
            ocsf_emit.annotate({"new_metric": 1}, sla_plan.SLA_DOC, path=())

    def test_other_code_is_a_warning(self):
        ear, notes = sla_verify.appraise(self.ev, self.db, self.certs, policy={"code": {"sla_plan.py": "0" * 64}})
        a = ear["submods"]["safeagents-sla"]
        self.assertEqual((a["ear_status"], a["ear_trustworthiness_vector"]["executables"]), ("warning", 32))

    def test_unknown_signer_is_contraindicated(self):
        self.assertEqual(sla_verify.appraise(self.ev, self.db, {})[0]["submods"]["safeagents-sla"]["ear_status"],
                         "contraindicated")


if __name__ == "__main__":
    unittest.main()
