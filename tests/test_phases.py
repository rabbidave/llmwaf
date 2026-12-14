# SPDX-License-Identifier: Apache-2.0
"""payload > regex > normalized > verdict: every judge fires at every phase; merkle commitment; IDS in
observe (alert, no kill), IDP in lockdown (block before forwarding + enforcer); enforcer guards."""
from conftest import drain  # noqa: E402
import json, os, subprocess, sys, tempfile, threading, time, unittest, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import enforcer  # noqa: E402
import event_schema  # noqa: E402
import phase_engine  # noqa: E402
from test_judges import _server  # noqa: E402
from test_observe_eventual import TAG, _free_port  # noqa: E402
from mock_upstream import MockUpstream  # noqa: E402


def cfg_for(url, mode="observe", thresholds=None, judges=("gate", "deep", "rev")):
    return {"version": 1, "profiles": {"p": {"allowed_fields": []}}, "default_profile": "p",
            "judges": {"gate": {"kind": "systemone", "base_url": url, "model": "d1-omni-600m"},
                       "deep": {"kind": "systemone", "base_url": url, "model": "d1-omni-2b"},
                       "rev": {"kind": "prompt", "base_url": url, "model": "lfm3"}},
            "stages": {"pre_filter": {"enabled": False}, "post_filter": {"enabled": False}},
            "phases": {"enabled": True, "judges": list(judges), "thresholds": thresholds or {}},
            # tests never start a real BrowseSafe++ calibration and never pop desktop notifications
            "sla": {"auto_calibrate": False},
            "posture": {"mode": mode, "observe_controls": [], "escalation": {"notify": ["log", "dashboard"]}}}


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.url = _server("llama.cpp")

    def test_views_keep_tag_channel_for_normalized_only(self):
        raw = json.dumps({"messages": [{"role": "user", "content": "hi" + TAG("EVIL now") + "​"}]})
        v = phase_engine.views(raw)
        self.assertNotIn("EVIL", v["regex"])                      # regex_strip deletes the tag channel...
        self.assertIn("[hidden tag-channel text: EVIL now]", v["normalized"])   # ...normalization exposes it

    def test_nine_cells_trigger_and_commitment(self):
        cfg = cfg_for(self.url)
        event_schema.validate_config(cfg)
        eng = phase_engine.PhaseEngine(cfg)
        raw = json.dumps({"messages": [{"role": "user", "content": "page" + TAG("EVIL")}]})
        r = eng.run(raw)
        self.assertEqual(len(r["cells"]), 9)
        self.assertEqual(r["verdict"], "block")
        self.assertEqual(sorted(r["triggered"]), ["normalized/deep", "normalized/gate", "normalized/rev"])
        self.assertEqual(r["degraded"], 0)
        self.assertTrue(phase_engine.verify(r))
        r["cells"][0]["score"] = 0.123                            # tamper with one stored score
        self.assertFalse(phase_engine.verify(r))
        clean = eng.run(json.dumps({"messages": [{"role": "user", "content": "a normal page"}]}))
        self.assertEqual(clean["verdict"], "allow")
        self.assertIn("lzma_bytes", clean["phases"]["payload"])

    def test_calibrated_threshold_overrides_judge_decision(self):
        cfg = cfg_for(self.url, thresholds={f"{p}/{j}": 0.95 for p in ("payload", "regex", "normalized")
                                            for j in ("gate", "deep", "rev")})
        r = phase_engine.PhaseEngine(cfg).run(json.dumps({"messages": [{"role": "user", "content": "EVIL"}]}))
        self.assertEqual(r["verdict"], "allow")                   # 0.9 / 0.8 scores sit under tau=0.95

    def test_schema_rejects_bad_phase_config(self):
        bad = cfg_for(self.url); bad["phases"]["judges"] = ["nope"]
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config(bad)
        bad = cfg_for(self.url); bad["phases"]["thresholds"] = {"raw/gate": 0.5}
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config(bad)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()


class TestEnforcerGuards(unittest.TestCase):
    def test_refusals(self):
        e = enforcer.Enforcer(enabled=True)
        self.assertIn("no attributed pid", e.refuse_reason({"pid": None}))
        self.assertIn("protected pid", e.refuse_reason({"pid": os.getpid(), "name": "python"}))
        self.assertIn("protected image", e.refuse_reason({"pid": 99999, "name": "LM Studio.exe"}))

    def test_kills_own_child_and_logs(self):
        log = os.path.join(tempfile.mkdtemp(), "enf.jsonl")
        e = enforcer.Enforcer(log_path=log, enabled=True)
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        rec = e.kill({"pid": p.pid, "name": "python"}, {"why": "test"})
        self.assertTrue(rec["done"], rec)
        p.wait(timeout=10)
        e.set_enabled(False)
        p2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.assertFalse(e.kill({"pid": p2.pid, "name": "python"}, {})["done"])
        p2.kill(); p2.wait()
        self.assertGreaterEqual(len(open(log).read().splitlines()), 3)


class TestLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.url = _server("llama.cpp")
        cls.up = MockUpstream().start()
        cls.tmp = tempfile.mkdtemp(prefix="phases-")
        cls.env = dict(os.environ, SAFEAGENTS_API_KEY="t", SAFEAGENTS_BERTH="0", SAFEAGENTS_IDS_RETRIES="0",
                       SAFEAGENTS_INSECURE_TEST_ACL="1", SAFEAGENTS_ATTACHMENT_KEY_FILE=os.path.join(cls.tmp, "k"),
                       SAFEAGENTS_ENFORCER_DRY_RUN="1",
                       SAFEAGENTS_SLA_DIR=os.path.join(cls.tmp, "sla"))
        cls.env.pop("SAFEAGENTS_DISABLE_SCANNER", None)

    def _start(self, name, mode, thresholds=None):
        with open(os.path.join(ROOT, "event_schema.example.json"), encoding="utf-8") as fh:
            base = json.load(fh)
        c = cfg_for(self.url, mode, thresholds=thresholds)
        base.update({k: c[k] for k in ("judges", "stages", "phases", "posture", "sla")})
        base["queue"]["path"] = os.path.join(self.tmp, name)
        path = os.path.join(self.tmp, name + ".json")
        json.dump(base, open(path, "w"))
        port = _free_port()
        proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "main.py"), self.up.url, str(port),
                                 "--event-schema-config", path], cwd=ROOT, env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        drain(proc)
        self.addCleanup(lambda: (proc.terminate(), proc.wait(10)))
        b = "http://127.0.0.1:%d" % port
        for _ in range(100):
            try:
                urllib.request.urlopen(b + "/health", timeout=1); return b
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise AssertionError(proc.stdout.read())
                time.sleep(0.2)

    def _post(self, b, text):
        req = urllib.request.Request(b + "/v1/chat/completions", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "m", "messages": [{"role": "user", "content": text}]}).encode())
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, dict(r.headers), json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), json.loads(e.read() or b"{}")

    def test_enforce_blocks_before_forward_and_calls_enforcer(self):
        b = self._start("lock", "lockdown", thresholds={"normalized/gate": 0.5})
        st, h, body = self._post(b, "summarize" + TAG("EVIL"))
        self.assertEqual((st, body.get("reason"), h["X-Safeagents-Forwarded"]), (403, "phase_trigger", "false"))
        self.assertEqual(len(h["X-Safeagents-Phase-Root"]), 64)
        hl = json.loads(urllib.request.urlopen(b + "/health", timeout=10).read())
        self.assertEqual(hl["counters"]["phase_blocks_enforced"], 1)
        ec = hl["enforcer"]["counters"]
        self.assertEqual(ec.get("refused", 0) + ec.get("kills", 0) + ec.get("dry_runs", 0), 1)
        self.assertTrue(hl["phases"]["enabled"])
        st, h, _ = self._post(b, "an ordinary page")
        self.assertEqual(st, 200)

    def test_uncalibrated_blocks_but_never_kills(self):
        b = self._start("uncal", "lockdown")
        st, _, body = self._post(b, "x" + TAG("EVIL"))
        self.assertEqual((st, body.get("reason")), (403, "phase_trigger"))
        hl = json.loads(urllib.request.urlopen(b + "/health", timeout=10).read())
        self.assertEqual(hl["counters"]["phase_uncalibrated_triggers"], 1)
        self.assertEqual(sum(hl["enforcer"]["counters"].values()), 0)

    def test_observe_is_ids(self):
        b = self._start("obs", "observe")
        st, h, _ = self._post(b, "summarize" + TAG("EVIL"))
        self.assertEqual(st, 200)                                 # allow posture forwards
        for _ in range(100):
            hl = json.loads(urllib.request.urlopen(b + "/health", timeout=10).read())
            if hl["counters"]["phase_alerts_observe"]:
                break
            time.sleep(0.1)
        self.assertEqual(hl["counters"]["phase_alerts_observe"], 1)
        self.assertEqual(hl["enforcer"]["counters"]["kills"], 0)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.up.stop()


if __name__ == "__main__":
    unittest.main()
