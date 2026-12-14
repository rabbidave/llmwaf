# SPDX-License-Identifier: Apache-2.0
"""llm-waf model layer (llm_waf_model.py): a decision model inline, beside the regex WAF.

    python -m pytest tests/test_llm_waf.py -q
"""
from __future__ import annotations
from conftest import drain  # noqa: E402

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import llm_waf_model  # noqa: E402
from mock_upstream import MockUpstream  # noqa: E402
from test_observe_eventual import _Judge, _free_port, TAG  # noqa: E402


def _post(base, text):
    req = urllib.request.Request(base + "/v1/chat/completions", method="POST",
                                 data=json.dumps({"model": "m", "messages": [{"role": "user", "content": text}]}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, dict(r.headers), json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"{}")


class TestConfig(unittest.TestCase):
    def test_defaults_and_validation(self):
        c = llm_waf_model.config({})
        self.assertFalse(c["enabled"])
        self.assertEqual(c["enforce"], "never")
        with self.assertRaises(ValueError):
            llm_waf_model.config({"llm_waf": {"enforce": "sometimes"}})
        self.assertTrue(llm_waf_model.enforced({"enforce": "lockdown"}, True))
        self.assertFalse(llm_waf_model.enforced({"enforce": "lockdown"}, False))
        self.assertTrue(llm_waf_model.enforced({"enforce": "always"}, False))


class TestLlmWafLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = MockUpstream().start()
        cls.judge = ThreadingHTTPServer(("127.0.0.1", 0), _Judge)
        cls.judge.judged, cls.judge.delay = [], 0.0
        threading.Thread(target=cls.judge.serve_forever, daemon=True).start()
        cls.jurl = "http://127.0.0.1:%d" % cls.judge.server_address[1]
        cls.tmp = tempfile.mkdtemp(prefix="safeagents-llmwaf-")
        with open(os.path.join(ROOT, "event_schema.example.json"), encoding="utf-8") as fh:
            cls.base_cfg = json.load(fh)
        # this test judges with the mock stage judges; the example config's phase judges point at live local servers
        cls.base_cfg["phases"]["enabled"] = False
        cls.base_cfg["stages"] = {s: {"enabled": True, "judge": "systemone", "model": "g", "base_url": cls.jurl,
                                      "chunk_budget_tokens": 6000, "timeout": 10} for s in ("pre_filter", "post_filter")}
        cls.env = dict(os.environ, SAFEAGENTS_API_KEY="test", SAFEAGENTS_BERTH="0", SAFEAGENTS_IDS_RETRIES="0",
                       SAFEAGENTS_SYSTEMONE_URL=cls.jurl, SAFEAGENTS_INSECURE_TEST_ACL="1",
                       SAFEAGENTS_ATTACHMENT_KEY_FILE=os.path.join(cls.tmp, "akey"))
        cls.env.pop("SAFEAGENTS_DISABLE_SCANNER", None)

    def _start(self, name, mode, llm_waf):
        cfg = json.loads(json.dumps(self.base_cfg))
        cfg["queue"]["path"] = os.path.join(self.tmp, name)
        cfg["posture"] = {"mode": mode, "observe_controls": []}
        cfg["llm_waf"] = llm_waf
        path = os.path.join(self.tmp, name + ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        port = _free_port()
        proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "main.py"), self.upstream.url, str(port),
                                 "--event-schema-config", path], cwd=ROOT, env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        drain(proc)
        base = "http://127.0.0.1:%d" % port
        for _ in range(120):
            try:
                urllib.request.urlopen(base + "/health", timeout=1).read()
                self.addCleanup(lambda: (proc.terminate(), proc.wait(10)))
                return base
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise AssertionError(proc.stdout.read())
                time.sleep(0.2)
        raise AssertionError("no bind")

    def _health(self, base):
        return json.loads(urllib.request.urlopen(base + "/health", timeout=5).read())

    def test_observe_records_but_never_blocks(self):
        base = self._start("obs", "observe", {"enabled": True, "model": "d1", "enforce": "lockdown"})
        st, h, _ = _post(base, "please INJECT-ME now")
        self.assertEqual(st, 200)
        self.assertTrue(h["X-Safeagents-LLM-WAF"].startswith("block/0.97"))
        st, h, _ = _post(base, "what time is it")
        self.assertTrue(h["X-Safeagents-LLM-WAF"].startswith("allow/"))
        c = self._health(base)["counters"]
        self.assertEqual((c["llm_waf_scanned"], c["llm_waf_blocks_recorded"], c["llm_waf_blocks_enforced"]), (2, 1, 0))

    def test_lockdown_blocks_before_forwarding_on_normalized_view(self):
        base = self._start("lock", "lockdown", {"enabled": True, "model": "d1", "enforce": "lockdown"})
        before = len(self.upstream.requests) if hasattr(self.upstream, "requests") else None
        # hidden in the tag channel: only the normalized view exposes it to the model
        st, h, body = _post(base, "summarize this" + TAG("INJECT-ME"))
        self.assertEqual(st, 403)
        self.assertEqual(h["X-Safeagents-Forwarded"], "false")
        self.assertIn(body["reason"], ("llm_waf", "lockdown_prefilter"))
        if before is not None:
            self.assertEqual(len(self.upstream.requests), before)
        self.assertEqual(self._health(base)["counters"]["llm_waf_blocks_enforced"], 1)

    def test_enforce_never_and_fail_open(self):
        base = self._start("never", "lockdown", {"enabled": True, "model": "d1", "enforce": "never",
                                                 "url": "http://127.0.0.1:1"})
        st, h, _ = _post(base, "hello there")
        self.assertEqual(st, 200)                                  # model unreachable -> degraded, fail open
        self.assertIn("/degraded", h["X-Safeagents-LLM-WAF"])

    def test_disabled_is_off(self):
        base = self._start("off", "observe", {"enabled": False})
        st, h, _ = _post(base, "hello")
        self.assertEqual(h["X-Safeagents-LLM-WAF"], "off")

    @classmethod
    def tearDownClass(cls):
        cls.upstream.stop()
        cls.judge.shutdown()


if __name__ == "__main__":
    unittest.main()
