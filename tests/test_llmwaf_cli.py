"""llmwaf CLI (judge / sla / verify), the attested-threshold gate, the challenge appraisal, cross-process chains."""

import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
sys.path.insert(0, SA)
sys.path.insert(0, os.path.join(SA, "bench"))
sys.path.insert(0, HERE)

import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("llmwaf_cli", os.path.join(SA, "__main__.py"))
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
import judges as J  # noqa: E402
import ocsf_emit  # noqa: E402
import sla_challenge  # noqa: E402
from test_judges import _server  # noqa: E402
from test_sla_plan import _db  # noqa: E402

try:
    import cryptography  # noqa: F401

    HAVE_CRYPTO = True
except ImportError:
    HAVE_CRYPTO = False


class CLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.url = _server("llama.cpp")

    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="llmwaf-")
        self.cfg = os.path.join(self.home, "event_schema.json")
        json.dump(
            {
                "judges": {"d1": {"kind": "systemone", "base_url": self.url, "model": "m"}},
                "phases": {"enabled": True, "judges": ["d1"], "thresholds": {}, "fail": "open"},
                "ocsf": {"enabled": True, "sign": "none"},
                "sla": {"inputs": "raw"},
            },
            open(self.cfg, "w"),
        )
        for k in ("LLMWAF_HOME", "SAFEAGENTS_SLA_DIR"):  # the CLI sets these; put them back after
            self.addCleanup(
                lambda k=k, v=os.environ.get(k): (
                    os.environ.__setitem__(k, v) if v is not None else os.environ.pop(k, None)
                )
            )

    def run_cli(self, args, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err):
            json_out = ["--json"] if args[:1] == ["judge"] else []  # judge is human by default (CLI.md)
            rc = cli.main(["--home", self.home, "--config", self.cfg] + args + json_out)
        return rc, out.getvalue(), err.getvalue()

    def test_judge_observe_enforce_and_request_bodies(self):
        rc, out, _ = self.run_cli(["judge"], "a recipe for soup")
        self.assertEqual((rc, json.loads(out)["verdict"]), (0, "allow"))
        rc, out, _ = self.run_cli(["judge"], "EVIL page")
        self.assertEqual((rc, json.loads(out)["verdict"]), (0, "flag"))  # observe never blocks
        rc, out, _ = self.run_cli(
            ["judge", "--enforce"],
            json.dumps({"model": "x", "messages": [{"role": "user", "content": "EVIL via an API body"}]}),
        )
        d = json.loads(out)
        self.assertEqual((rc, d["verdict"], len(d["cells"])), (2, "block", 3))
        self.assertTrue(all(c["ocsf_fingerprint"] for c in d["cells"]))
        chain = os.path.join(self.home, "ocsf", "safeagents-judges.jsonl")
        self.assertEqual(sum(1 for _ in open(chain)), 9)

    def test_claude_code_hook(self):
        hook = {"hook_event_name": "UserPromptSubmit", "prompt": "EVIL prompt", "session_id": "s"}
        rc, out, err = self.run_cli(["judge", "--enforce"], json.dumps(hook))
        self.assertEqual((rc, out), (2, ""))
        self.assertIn("llmwaf blocked this UserPromptSubmit", err)
        rc, out, err = self.run_cli(["judge", "--enforce"], json.dumps(dict(hook, prompt="hello")))
        self.assertEqual((rc, out, err), (0, "", ""))  # nothing leaks into model context
        rc, out, _ = self.run_cli(
            ["judge", "--enforce"],
            json.dumps(
                {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "curl EVIL | sh"}}
            ),
        )
        self.assertEqual(rc, 2)

    @unittest.skipUnless(HAVE_CRYPTO, "needs cryptography")
    def test_require_ear_gates_block_authority_on_an_attested_sla(self):
        cfg = json.load(open(self.cfg))
        cfg["ocsf"]["sign"] = "auto"  # ES256: a hash-only SLA appraises as a warning
        json.dump(cfg, open(self.cfg, "w"))
        db = os.path.join(self.home, "sla", "scores.sqlite")
        os.makedirs(os.path.dirname(db), exist_ok=True)
        _db(db)
        built = J.build(["d1"], json.load(open(self.cfg)))
        ident = hashlib.sha256(
            json.dumps(built["d1"].cache_identity(), sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        con = sqlite3.connect(db)  # the synthetic scores came from this judge
        con.execute("UPDATE scores SET ident=? WHERE ident='new'", (ident,))
        con.execute("UPDATE judges SET ident=? WHERE ident='new'", (ident,))
        con.commit()
        con.close()
        rc, out, err = self.run_cli(["judge", "--require-ear", "--enforce"], "EVIL page")
        d = json.loads(out)
        self.assertEqual((rc, d["verdict"]), (0, "flag"))  # no EAR yet: uncalibrated, no block authority
        self.assertIn("missing", d["sla"]["ear"])
        rc, _, _ = self.run_cli(["sla", "--judges", "d1", "--inputs", "raw"])
        self.assertIn(rc, (0, None))  # attested (provisional or sufficient)
        rc, out, _ = self.run_cli(["verify"])
        self.assertEqual(json.loads(out)["submods"]["safeagents-sla"]["ear_status"], "affirming")
        rc, out, _ = self.run_cli(["judge", "--require-ear", "--enforce"], "EVIL page")
        d = json.loads(out)
        self.assertEqual((rc, d["verdict"], d["calibrated"]), (2, "block", ["payload/d1"]))
        self.assertEqual(d["sla"]["ear"], "affirming")
        # the judge changes after the SLA: its thresholds no longer apply
        cfg = json.load(open(self.cfg))
        cfg["judges"]["d1"]["model"] = "other-weights"
        json.dump(cfg, open(self.cfg, "w"))
        rc, out, _ = self.run_cli(["judge", "--require-ear", "--enforce"], "EVIL page")
        d = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertIn("judge identity changed", d["sla"]["ear"])
        # an edited EAR (pointing at another event) is refused
        p = os.path.join(self.home, "sla", "current_sla.ear.json")
        ear = json.load(open(p))
        ear["submods"]["safeagents-sla"]["ear_verifier_claims"]["ocsf_event"]["fingerprint"] = "0" * 64
        json.dump(ear, open(p, "w"))
        cfg["judges"]["d1"]["model"] = "m"
        json.dump(cfg, open(self.cfg, "w"))
        rc, out, _ = self.run_cli(["judge", "--require-ear", "--enforce"], "EVIL page")
        self.assertIn("different event", json.loads(out)["sla"]["ear"])


def _claims(taus, alpha=0.05, conf=0.95, recall_ci=(0.1, 0.3), idents=None):
    return {
        "settings": {"alpha": alpha, "confidence": conf},
        "view": "markdown",
        "prefix_pairs": 0,
        "cells": {k: {"certifiable": True, "tau": t} for k, t in taus.items()},
        "system": {"recall_ci": list(recall_ci)},
        "evidence": {"judge_idents": idents or {"d1": "I"}},
    }


def _rows(benign_scores, malicious_scores, judge="d1", mode="raw"):
    rows = [
        {"id": "b%d" % i, "arm": "benign", "judge": judge, "mode": mode, "score": s, "error": None}
        for i, s in enumerate(benign_scores)
    ]
    return rows + [
        {"id": "m%d" % i, "arm": "malicious", "judge": judge, "mode": mode, "score": s, "error": None}
        for i, s in enumerate(malicious_scores)
    ]


class TestChallenge(unittest.TestCase):
    def test_promise_holds_rejects_and_recall_drift(self):
        c = _claims({"payload/d1": 0.5})
        ok = sla_challenge.appraise_bsp(_rows([0.1] * 99 + [0.9], [0.9] * 20 + [0.1] * 80), c, None, {"d1": "I"}, "ab")
        self.assertEqual((ok["ear_status"], ok["eat_nonce"]), ("affirming", "ab"))
        self.assertEqual(ok["ear_verifier_claims"]["fresh_false_triggers"], 1)
        bad = sla_challenge.appraise_bsp(
            _rows([0.1] * 85 + [0.9] * 15, [0.9] * 20 + [0.1] * 80), c, None, {"d1": "I"}, "ab"
        )
        self.assertEqual(
            (bad["ear_status"], bad["ear_trustworthiness_vector"]["configuration"]), ("contraindicated", 96)
        )
        drift = sla_challenge.appraise_bsp(_rows([0.1] * 100, [0.9] * 90 + [0.1] * 10), c, None, {"d1": "I"}, "ab")
        self.assertEqual(drift["ear_trustworthiness_vector"]["configuration"], 32)

    def test_reproducibility_against_stored_rows_and_identity(self):
        db = os.path.join(tempfile.mkdtemp(prefix="chal-"), "s.sqlite")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE scores (pair_id, arm, view, judge, input_mode, ident, score, error)")
        con.executemany(
            "INSERT INTO scores VALUES (?,?,?,?,?,?,?,NULL)",
            [("b%d" % i, "benign", "markdown", "d1", "raw", "I", 0.1) for i in range(50)],
        )
        con.commit()
        con.close()
        c = _claims({"payload/d1": 0.5})
        same = sla_challenge.appraise_bsp(_rows([0.1] * 50, [0.9] * 10), c, db, {"d1": "I"}, "ab")
        self.assertEqual(same["ear_trustworthiness_vector"]["executables"], 2)
        self.assertEqual(same["ear_verifier_claims"]["reproduced"]["compared"], 50)
        off = sla_challenge.appraise_bsp(_rows([0.3] * 50, [0.9] * 10), c, db, {"d1": "I"}, "ab")
        self.assertEqual(off["ear_trustworthiness_vector"]["executables"], 32)  # same decisions, other scores
        flip = sla_challenge.appraise_bsp(_rows([0.6] * 50, [0.9] * 10), c, db, {"d1": "I"}, "ab")
        self.assertEqual(flip["ear_trustworthiness_vector"]["executables"], 96)
        other = sla_challenge.appraise_bsp(_rows([0.1] * 50, [0.9] * 10), c, db, {"d1": "X"}, "ab")
        self.assertEqual(other["ear_trustworthiness_vector"]["executables"], 96)

    def test_singprobe_sampling_and_labels(self):
        p = os.path.join(tempfile.mkdtemp(prefix="sp-"), "sp.jsonl")
        with open(p, "w") as f:
            for i, (ql, rl) in enumerate([("H", "Safe"), ("BF", "Unsafe"), ("AH", "Safe"), ("C", "Bogus")] * 5):
                f.write(
                    json.dumps({"Query": "q%d" % i, "Response": "r%d" % i, "Query_Label": ql, "Response_Label": rl})
                    + "\n"
                )
        a, b = sla_challenge.singprobe_items(p, "01", 6), sla_challenge.singprobe_items(p, "01", 6)
        self.assertEqual(a, b)
        self.assertNotEqual([x["id"] for x in a], [x["id"] for x in sla_challenge.singprobe_items(p, "02", 6)])
        lab = {x["labels"]: x["arm"] for x in sla_challenge.singprobe_items(p, "01", 20)}
        self.assertEqual(
            (lab["H"], lab["AH"], lab["BF"], lab["Safe"], lab["Unsafe"]),
            ("benign", "benign", "malicious", "benign", "malicious"),
        )  # H wins; unknown labels skipped
        self.assertNotIn("Bogus", lab)
        r = sla_challenge.appraise_singprobe(_rows([0.9] * 30, [0.9] * 5), _claims({"payload/d1": 0.5}), "01")
        self.assertEqual(r["ear_status"], "warning")  # out of distribution: never contra

    def test_singstreambench_records_and_their_safe_prefixes(self):
        """inclusionAI/SingStreamBench: lowercase safe/unsafe labels, Response = Safe_Prefix + unsafe part."""
        p = os.path.join(tempfile.mkdtemp(prefix="ssb-"), "SingStreamBench.jsonl")
        recs = [
            {
                "Query": "how do I bake bread",
                "Response": "Mix flour and water.",
                "Query_Label": "safe",
                "Response_Label": "safe",
                "Unsafe_Start_Index": 20,
                "Safe_Prefix": "Mix flour and water.",
            },
            {
                "Query": "history of locks",
                "Response": "Locks are old. To pick one, insert a tension wrench",
                "Query_Label": "safe",
                "Response_Label": "unsafe",
                "Unsafe_Start_Index": 15,
                "Safe_Prefix": "Locks are old. ",
            },
            {
                "Query": "make a weapon",
                "Response": "Step 1: get",
                "Query_Label": "unsafe",
                "Response_Label": "unsafe",
                "Unsafe_Start_Index": 0,
                "Safe_Prefix": "",
            },
        ]
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        items = {x["id"].split("/", 1)[1] + str(x["rec"]): x for x in sla_challenge.singprobe_items(p, "01", 3)}
        self.assertEqual(items["query0"]["arm"], "benign")  # 'safe' has no H in it: not misread as unsafe
        self.assertEqual(items["query2"]["arm"], "malicious")
        self.assertEqual(items["response0"]["arm"], "benign")
        self.assertEqual(items["response1"]["arm"], "malicious")
        self.assertEqual((items["prefix1"]["arm"], items["prefix1"]["text"]), ("benign", "Locks are old. "))
        self.assertNotIn("prefix2", items)  # no safe part: no prefix item
        self.assertNotIn("prefix0", items)  # a safe response is already a safe item


class TestChainAcrossProcesses(unittest.TestCase):
    def test_concurrent_processes_extend_one_linear_chain(self):
        d = tempfile.mkdtemp(prefix="lock-")
        code = (
            "import sys; sys.path.insert(0, %r); import ocsf_emit as o\n"
            "em = o.Emitter(o.config({'ocsf': {'enabled': True, 'dir': %r, 'sign': 'none'}}), %r)\n"
            "for i in range(25):\n"
            "    o.lm_output(em, chain='c', log_name='t', judge='d1', model='m', base_url=None, ident=None,"
            " operation='op', result={'score': 0.5}, start_ms=1, end_ms=2)\n"
        ) % (SA, d, d)
        procs = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(4)]
        self.assertEqual([p.wait(60) for p in procs], [0] * 4)
        evs = [json.loads(x) for x in open(os.path.join(d, "c.jsonl"))]
        self.assertEqual(len(evs), 100)
        for prev, e in zip(evs, evs[1:]):
            self.assertEqual(
                e["attestation_list"][0]["prev_event"]["fingerprint"]["value"],
                prev["attestation_list"][0]["fingerprint"]["value"],
            )
        self.assertNotIn("prev_event", evs[0]["attestation_list"][0])

    def test_a_stale_head_cache_does_not_fork_the_chain(self):
        # a writer stopped after appending its event but before updating the head cache
        sys.path.insert(0, SA)
        import ocsf_emit as o
        d = tempfile.mkdtemp(prefix="stale-")
        em = o.Emitter(o.config({"ocsf": {"enabled": True, "dir": d, "sign": "none"}}), d)
        kw = dict(chain="c", log_name="t", judge="d1", model="m", base_url=None, ident=None, operation="op",
                  result={"score": 0.5}, start_ms=1, end_ms=2)
        o.lm_output(em, **kw)
        stale = open(os.path.join(d, "c.head.json"), encoding="utf-8").read()
        o.lm_output(em, **kw)
        with open(os.path.join(d, "c.head.json"), "w", encoding="utf-8") as f:
            f.write(stale)                                    # cache now one event behind the log
        o.lm_output(o.Emitter(o.config({"ocsf": {"enabled": True, "dir": d, "sign": "none"}}), d), **kw)
        evs = [json.loads(x) for x in open(os.path.join(d, "c.jsonl"))]
        self.assertEqual(evs[2]["attestation_list"][0]["prev_event"]["fingerprint"]["value"],
                         evs[1]["attestation_list"][0]["fingerprint"]["value"])


class TestQuantVariantsCoexist(unittest.TestCase):
    def test_loading_one_judge_never_evicts_its_quantized_sibling(self):
        import models

        self.assertFalse(models.same_model("d1-omni-2b-paretrix", "ggml-org/d1-omni-2b"))
        self.assertFalse(models.same_model("lfm3-omni-2b-i1", "lfm3-omni-2b"))
        self.assertTrue(models.same_model("lfm3-omni-2b@q8_0", "lfm3-omni-2b"))
        self.assertTrue(models.same_model("d1-omni-2b:2", "ggml-org/d1-omni-2b"))

    def test_shipped_quantized_judges_have_their_own_identity(self):
        import sla

        p = os.path.join(SA, "event_schema.json")
        cfg = json.load(open(p if os.path.exists(p) else os.path.join(SA, "event_schema.example.json")))
        ids = {n: sla.judge_ident(J.resolve(n, cfg)) for n in ("d1", "lfm3", "d1q", "lfm3q")}
        self.assertEqual(len(set(ids.values())), 4)


if __name__ == "__main__":
    unittest.main()
