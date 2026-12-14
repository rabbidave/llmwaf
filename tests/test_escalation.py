# SPDX-License-Identifier: Apache-2.0
"""SLA expected-else-built (sla.py) and observe -> lockdown escalation with a cooldown back (escalation.py):
unit tests with a fake clock / fake calibrator, then the live proxy (an injection verdict escalates, no SLA gate)."""
from conftest import set_env  # noqa: E402
import json, os, subprocess, sys, tempfile, time, unittest, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import escalation  # noqa: E402
import event_schema  # noqa: E402
import judges  # noqa: E402
import sla  # noqa: E402
from test_judges import _server  # noqa: E402
from test_observe_eventual import TAG, _free_port  # noqa: E402
from test_phases import cfg_for  # noqa: E402
from mock_upstream import MockUpstream  # noqa: E402



def _plan_out(cmd, thresholds, pairs=None):
    """What bench/sla_plan.py writes: current_sla.json in --out (taus for certifiable cells)."""
    out = cmd[cmd.index("--out") + 1]
    os.makedirs(out, exist_ok=True)
    n = pairs if pairs is not None else 10**9
    json.dump({"cells": {k: {"certifiable": True, "tau": v} for k, v in thresholds.items()}, "prefix_pairs": n,
               "selection_pairs": n, "status": "provisional", "requirements": {"pairs": n, "per_cell_alpha": 0.05 / 6}},
              open(os.path.join(out, "current_sla.json"), "w"))

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _esc(cooldown=420):
    sent = []
    n = escalation.Notifier(channels=["dashboard"])
    orig = n.send
    n.send = lambda *a, **k: (sent.append(a[:2]), orig(*a, **k))[1]
    clk = Clock()
    e = escalation.Escalation(escalation.config({}, cooldown_s=cooldown), n, clock=clk)
    e.mode("observe")
    return e, clk, sent


EV = {"injection": ["normalized/d1"], "client": {"name": "agent.exe", "pid": 42}, "stage": "pre_filter"}


class TestEscalation(unittest.TestCase):
    def test_defaults_seven_minute_cooldown_and_legacy_auto_ignored(self):
        c = escalation.config({})
        self.assertEqual(c["cooldown_s"], 420.0)
        self.assertNotIn("auto", c)
        self.assertNotIn("auto", escalation.config({"posture": {"escalation": {"auto": True}}}))
        with self.assertRaises(ValueError):
            escalation.config({}, cooldown_s=0)

    def test_injection_engages_after_notifying_and_cools_down(self):
        e, clk, sent = _esc()
        self.assertEqual(e.state()["state"], "armed")                # no SLA needed
        r = e.on_injection(EV)
        self.assertEqual((r["escalation"], r["by"]), ("engaged", "injection"))
        self.assertEqual(sent[0][0], "escalation")                 # notice went out with the switch
        self.assertEqual(e.mode("observe"), "lockdown")
        clk.t += 300
        e.on_injection(EV, inline=True)                            # another detection while locked down
        clk.t += 300
        self.assertEqual(e.mode("observe"), "lockdown")            # deadline moved to t+300+420
        clk.t += 121
        self.assertEqual(e.mode("observe"), "observe")
        self.assertEqual(sent[-1][0], "released")

    def test_operator_lockdown_is_never_released(self):
        e, clk, sent = _esc()
        self.assertEqual(e.mode("lockdown"), "lockdown")
        self.assertEqual(e.on_injection(EV)["escalation"], "operator_lockdown")
        clk.t += 10_000
        self.assertEqual(e.mode("lockdown"), "lockdown")
        self.assertEqual(e.state()["state"], "operator_lockdown")
        self.assertEqual(sent, [])

    def test_release_ends_an_escalated_lockdown(self):
        e, _, _ = _esc()
        self.assertFalse(e.release()["released"])
        e.on_injection(EV)
        self.assertTrue(e.release()["released"])
        self.assertEqual(e.mode("observe"), "observe")

    def test_sla_gated_path_is_gone(self):
        e, _, _ = _esc()
        for gone in ("on_calibrated_trigger", "approve", "dismiss", "armed", "pending"):
            self.assertFalse(hasattr(e, gone), gone)

    def test_toast_never_carries_markup_or_token(self):
        x = escalation.toast_xml('a<b>&"c', "body <x>", "http://127.0.0.1:8790/#escalation")
        self.assertIn("a&lt;b&gt;&amp;\"c", x)
        self.assertNotIn("token", x)


class TestSLA(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sla-")
        set_env(self, SAFEAGENTS_SLA_DIR=self.tmp)
        self.cfg = {"judges": {"d1": {"kind": "systemone", "base_url": "http://x", "model": "ggml-org/d1-omni-2b",
                                      "load": {"match": "d1-omni-2b", "quant": "q8_0"}}},
                    "phases": {"enabled": True, "judges": ["d1"], "thresholds": {}}}
        self.specs = {"d1": self.cfg["judges"]["d1"]}
        self.pc = {"judges": ["d1"], "thresholds": {}}

    def test_ident_ignores_endpoint_and_instance_suffix_not_weights(self):
        a = sla.judge_ident(self.specs["d1"])
        self.assertEqual(a, sla.judge_ident(dict(self.specs["d1"], base_url="http://y:8080", model="ggml-org/d1-omni-2b:2")))
        self.assertNotEqual(a, sla.judge_ident(dict(self.specs["d1"], load={"match": "d1-omni-2b", "quant": "q4_k_m"})))

    def test_config_wins_then_matching_sla_then_none(self):
        s = sla.SLA(self.cfg)
        th, info = s.effective(self.pc, self.specs)
        self.assertEqual((th, info["source"]), ({}, "none"))
        self.assertTrue(s.needs_calibration(self.pc, self.specs))
        s._write({"thresholds": {"payload/d1": 0.7, "normalized/d1": 0.6},
                  "judge_idents": {"d1": sla.judge_ident(self.specs["d1"])}})
        th, info = s.effective(self.pc, self.specs)
        self.assertEqual((th, info["source"]), ({"payload/d1": 0.7, "normalized/d1": 0.6}, "sla"))
        self.assertTrue(s.needs_calibration(self.pc, self.specs))         # regex/d1 still missing
        swapped = {"d1": dict(self.specs["d1"], load={"match": "d1-omni-600m", "quant": "q8_0"})}
        th, info = s.effective(self.pc, swapped)
        self.assertEqual((th, sorted(info["stale"])), ({}, ["normalized/d1", "payload/d1"]))
        th, info = s.effective({"judges": ["d1"], "thresholds": {"regex/d1": 0.5}}, self.specs)
        self.assertEqual((th, info["source"]), ({"regex/d1": 0.5}, "config"))

    def test_calibrator_runs_corpus_then_conformal_and_writes_current(self):
        calls, notes = [], []

        def runner(cmd, log):
            calls.append(os.path.basename(cmd[1]))
            if cmd[1].endswith("sla_plan.py"):
                _plan_out(cmd, {"payload/d1": 0.81, "regex/d1": 0.8, "normalized/d1": 0.79})
                self.assertIn("--confidence", cmd)
            else:
                self.assertEqual(cmd[cmd.index("--inputs") + 1], "raw,regex,norm")
            return 0
        s = sla.SLA(dict(self.cfg, sla={"checkpoints": [10, None]}), "cfg.json", runner=runner,
                    notify=lambda kind, title, body, **k: notes.append(title))
        orig, orig_up, orig_nl = sla.sdk_status, sla._server_up, sla._not_loaded
        sla.sdk_status = lambda: {"available": True, "version": "0.2.0"}
        sla._server_up = lambda u, timeout=5.0: True
        sla._not_loaded = lambda j, s: {}
        try:
            self.assertTrue(s.start_calibration(["d1"], self.specs)["started"])
            s._thread.join(10)
        finally:
            sla.sdk_status, sla._server_up, sla._not_loaded = orig, orig_up, orig_nl
        self.assertEqual(calls, ["bsp_corpus.py", "sla_plan.py", "bsp_corpus.py", "sla_plan.py"])
        th, info = s.effective(self.pc, self.specs)
        self.assertEqual(len(th), 3)
        self.assertFalse(s.needs_calibration(self.pc, self.specs))
        self.assertEqual(s.cal["state"], "done")
        self.assertTrue(any("SLA provisional" in n for n in notes))

    def test_waits_for_judges_and_resumes_after_breaker(self):
        """LM Studio down at start, then gone mid-stage (corpus exits 3): the build waits, then resumes the
        same stage instead of failing or scoring into error rows."""
        up = {"n": 0}
        calls, notes = [], []

        def server_up(u, timeout=5.0):
            up["n"] += 1
            return up["n"] > 2 and not (3 <= len(calls) <= 3 and up["n"] < 6)

        def runner(cmd, log):
            calls.append(os.path.basename(cmd[1]))
            if cmd[1].endswith("bsp_corpus.py") and calls.count("bsp_corpus.py") == 1:
                return sla.RC_JUDGES_UNREACHABLE
            if cmd[1].endswith("sla_plan.py"):
                _plan_out(cmd, {"payload/d1": 0.8})
            return 0
        s = sla.SLA(dict(self.cfg, sla={"checkpoints": [10], "judge_wait_poll_s": 0}), runner=runner,
                    notify=lambda kind, title, body, **k: notes.append(title))
        orig, orig_up, orig_nl = sla.sdk_status, sla._server_up, sla._not_loaded
        sla.sdk_status = lambda: {"available": True}
        sla._server_up = server_up
        sla._not_loaded = lambda j, s: {}
        try:
            s.start_calibration(["d1"], self.specs)
            s._thread.join(10)
        finally:
            sla.sdk_status, sla._server_up, sla._not_loaded = orig, orig_up, orig_nl
        self.assertIn("safeagents: SLA build paused", notes)
        self.assertEqual(calls, ["bsp_corpus.py", "bsp_corpus.py", "sla_plan.py"])
        self.assertEqual(s.cal["state"], "done")

    def test_gives_up_when_servers_answer_but_every_call_errors(self):
        notes = []
        s = sla.SLA(dict(self.cfg, sla={"checkpoints": [10], "judge_wait_poll_s": 0}),
                    runner=lambda cmd, log: sla.RC_JUDGES_UNREACHABLE,
                    notify=lambda kind, title, body, **k: notes.append(title))
        orig, orig_up, orig_nl = sla.sdk_status, sla._server_up, sla._not_loaded
        sla.sdk_status = lambda: {"available": True}
        sla._server_up = lambda u, timeout=5.0: True
        sla._not_loaded = lambda j, s: {}
        try:
            s.start_calibration(["d1"], self.specs)
            s._thread.join(10)
        finally:
            sla.sdk_status, sla._server_up, sla._not_loaded = orig, orig_up, orig_nl
        self.assertEqual(s.cal["state"], "failed")
        self.assertIn("models not loaded", s.cal["reason"])
        self.assertIn("safeagents: SLA build stopped", notes)

    def test_waits_until_judges_are_loaded_not_just_reachable(self):
        """LM Studio up but the judge not resident: scoring would JIT-load it (wrong quant, any GPU) and thrash,
        so the build waits until /api/v1/models lists a loaded instance with the judge's identifier."""
        import http.server, threading as th
        state = {"loaded": []}

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"models": [{"key": "ggml-org/d1-omni-2b", "type": "decision",
                                               "loaded_instances": [{"id": i} for i in state["loaded"]]}]}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        th.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d" % srv.server_port
        try:
            spec = {"d1": dict(self.specs["d1"], base_url=url, model="ggml-org/d1-omni-2b")}
            self.assertEqual(sla._not_loaded(["d1"], spec), {url: ["ggml-org/d1-omni-2b"]})
            state["loaded"] = ["ggml-org/d1-omni-2b"]
            self.assertEqual(sla._not_loaded(["d1"], spec), {url: []})
            notes = []
            # loading disabled here: this test is about NOT proceeding until resident (test_residency covers loading)
            s = sla.SLA(dict(self.cfg, sla={"judge_wait_poll_s": 0, "ensure_judges": False}),
                        notify=lambda k, t, b, **kw: notes.append(t))
            state["loaded"] = []
            calls = {"n": 0}
            orig = sla._not_loaded

            def flip(j, sp):
                calls["n"] += 1
                if calls["n"] >= 3:
                    state["loaded"] = ["ggml-org/d1-omni-2b"]
                return orig(j, sp)
            sla._not_loaded = flip
            try:
                s._wait_for_judges(["d1"], spec, "1/1")
            finally:
                sla._not_loaded = orig
            self.assertGreaterEqual(calls["n"], 3)
            self.assertIn("safeagents: SLA build paused", notes)
            self.assertIn("not loaded", " ".join(s.cal.get("down", [])))
        finally:
            srv.shutdown()

    def test_server_up_probe(self):
        self.assertFalse(sla._server_up("http://127.0.0.1:%d" % _free_port(), timeout=1))
        srv, url = _server("lmstudio")
        try:
            self.assertTrue(sla._server_up(url))
        finally:
            srv.shutdown()

    def test_missing_sdk_is_reported_not_faked(self):
        notes = []
        s = sla.SLA(self.cfg, notify=lambda kind, title, body, **k: notes.append(body))
        orig = sla.sdk_status
        sla.sdk_status = lambda: {"available": False, "install": sla.SDK_SPEC}
        try:
            self.assertEqual(s.start_calibration(["d1"], self.specs)["state"], "sdk_missing")
        finally:
            sla.sdk_status = orig
        self.assertIn("browsesafe-plus-plus", notes[0])
        self.assertIsNone(s.current())

    def test_schema_validates_sections(self):
        base = {"version": 1, "profiles": {"p": {"allowed_fields": []}}}
        event_schema.validate_config(dict(base, sla={"checkpoints": [500, None]},
                                          posture={"escalation": {"cooldown_s": 60}}))
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config(dict(base, sla={"checkpoints": [0]}))
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config(dict(base, posture={"escalation": {"notify": ["pager"]}}))


class TestLiveEscalation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.url = _server("llama.cpp")
        cls.up = MockUpstream().start()
        cls.tmp = tempfile.mkdtemp(prefix="escal-")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.up.stop()

    def _start(self, name, extra):
        with open(os.path.join(ROOT, "event_schema.example.json"), encoding="utf-8") as fh:
            base = json.load(fh)
        c = cfg_for(self.url, "observe")
        base.update({k: c[k] for k in ("judges", "stages", "phases", "posture", "sla")})
        base["queue"]["path"] = os.path.join(self.tmp, name)
        path = os.path.join(self.tmp, name + ".json")
        json.dump(base, open(path, "w"))
        # an SLA built earlier (as the calibrator would write it) for one cell of the configured judges
        sdir = os.path.join(self.tmp, name + "-sla")
        os.makedirs(sdir)
        spec = judges.resolve("gate", base)
        json.dump({"thresholds": {"normalized/gate": 0.5}, "judge_idents": {"gate": sla.judge_ident(spec)},
                   "alpha": 0.05, "delta": 0.05, "established_at": time.time()},
                  open(os.path.join(sdir, "current.json"), "w"))
        env = dict(os.environ, SAFEAGENTS_API_KEY="t", SAFEAGENTS_INSECURE_TEST_ACL="1", SAFEAGENTS_ENFORCER_DRY_RUN="1",
                   SAFEAGENTS_ATTACHMENT_KEY_FILE=os.path.join(self.tmp, "k"), SAFEAGENTS_SLA_DIR=sdir)
        port = _free_port()
        # The proxy's output goes to a file, not a pipe: an unread pipe fills, the proxy blocks on print, and
        # /health stops answering.
        log = open(os.path.join(self.tmp, name + ".log"), "w+", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "main.py"), self.up.url, str(port),
                                 "--event-schema-config", path] + extra, cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(lambda: (proc.terminate(), proc.wait(10), log.close()))
        b = "http://127.0.0.1:%d" % port
        for _ in range(100):
            try:
                urllib.request.urlopen(b + "/health", timeout=1); return b
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    log.seek(0)
                    raise AssertionError(log.read())
                time.sleep(0.2)

    def _post(self, b, text):
        req = urllib.request.Request(b + "/v1/chat/completions", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "m", "messages": [{"role": "user", "content": text}]}).encode())
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers)

    def _health(self, b):
        return json.loads(urllib.request.urlopen(b + "/health", timeout=10).read())

    def _wait(self, b, pred, n=100):
        for _ in range(n):
            h = self._health(b)
            if pred(h):
                return h
            time.sleep(0.1)
        return h

    def test_injection_escalates_then_cools_down_to_observe(self):
        b = self._start("cool", ["--lockdown-cooldown", "2"])
        h = self._health(b)
        self.assertEqual((h["posture"]["mode"], h["escalation"]["state"]), ("observe", "armed"))
        self.assertEqual(h["phases"]["calibrated_cells"], ["normalized/gate"])
        st, hd = self._post(b, "summarize" + TAG("EVIL"))
        self.assertEqual((st, hd["X-Safeagents-Posture"]), (200, "observe"))     # IDS: forwarded, judged after
        h = self._wait(b, lambda h: h["escalation"]["state"] == "engaged")
        self.assertEqual((h["posture"]["mode"], h["posture"]["base_mode"]), ("lockdown", "observe"))
        self.assertEqual(h["escalation"]["notifications"][0]["kind"], "escalation")
        st, hd = self._post(b, "again" + TAG("EVIL"))
        self.assertEqual((st, hd["X-Safeagents-Posture"], hd["X-Safeagents-Forwarded"]), (403, "lockdown", "false"))
        self.assertTrue(hd["X-Safeagents-Escalation"].startswith("engaged/"))
        h = self._wait(b, lambda h: h["escalation"]["state"] == "armed", n=80)   # 2 s quiet -> observe
        self.assertEqual(h["posture"]["mode"], "observe")
        self.assertEqual(h["escalation"]["notifications"][0]["kind"], "released")
        st, hd = self._post(b, "an ordinary page")
        self.assertEqual((st, hd["X-Safeagents-Posture"]), (200, "observe"))

    def test_default_cooldown_and_retired_auto_flag(self):
        # Escalation rule (feedback.md section 4, 2026-12-11): an injection verdict is the operator's standing
        # approval, so it engages lockdown at once. The SLA-gated --auto flag is retired.
        b = self._start("default", [])
        st, hd = self._post(b, "summarize" + TAG("EVIL"))
        self.assertEqual((st, hd["X-Safeagents-Posture"]), (200, "observe"))     # observe forwarded it, judged after
        h = self._wait(b, lambda h: h["escalation"]["state"] == "engaged")
        self.assertEqual((h["escalation"]["state"], h["posture"]["mode"]), ("engaged", "lockdown"))
        self.assertEqual(h["escalation"]["cooldown_s"], 420)
        self.assertEqual(h["escalation"]["notifications"][0]["kind"], "escalation")
        st, hd = self._post(b, "x" + TAG("EVIL"))
        self.assertEqual((st, hd["X-Safeagents-Posture"]), (403, "lockdown"))


if __name__ == "__main__":
    unittest.main()
