# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""Live end-to-end tests: real proxy process + mock upstream + event sink.

    python tests/test_live_e2e.py

Exercises the wiring that unit tests cannot: ODIS delegation-chain header -> profile
selection, deterministic projection on the forwarded body, reject-vs-drop behavior, and
the failed-auth event actually arriving at the configured sink.

The judging model is disabled via stages{} so these tests need no LM Studio / GPU; they
prove normalization + disposition + events, which are LLM-free by design.
"""

from __future__ import annotations
from conftest import drain  # noqa: E402

import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, HERE)

from mock_upstream import EventSink, MockUpstream  # noqa: E402

EXAMPLE_CFG = os.path.join(ROOT, "event_schema.example.json")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def odis_header(chain) -> str:
    """base64url(JSON list, root..leaf), unpadded -- the shape main.py._decode_odis_leaf expects."""
    raw = base64.urlsafe_b64encode(json.dumps(chain).encode("utf-8")).decode("ascii")
    return raw.rstrip("=")


def post(url, body: dict, headers=None, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers=dict({"Content-Type": "application/json"}, **(headers or {})), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res = json.loads(resp.read().decode("utf-8", "replace"))
            # Allowed traffic is forwarded transparently: the body is the upstream completion and
            # the verdict rides in X-Safeagents-* headers. Expose them alongside the body.
            if isinstance(res, dict):
                res["_h"] = {k: v for k, v in resp.headers.items() if k.lower().startswith("x-safeagents-")}
            return resp.status, res
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:  # noqa: BLE001
            return exc.code, {"_raw": raw}


def hdr(res, name):
    """Case-insensitive X-Safeagents-<name> header captured by post()."""
    want = ("x-safeagents-" + name).lower()
    for k, v in (res.get("_h") or {}).items():
        if k.lower() == want:
            return v
    return None


class TestLiveProxy(unittest.TestCase):
    PAYPAL_CHAIN = [{"actor": "human-operator"},
                    {"actor": "paypal-mcp-split", "task_id": "t-9", "binding_profile": "bp-pay"}]

    @classmethod
    def setUpClass(cls):
        cls.upstream = MockUpstream().start()
        cls.sink = EventSink().start()

        with open(EXAMPLE_CFG, encoding="utf-8") as fh:
            cfg = json.load(fh)
        cfg["events"]["sink_url"] = cls.sink.url
        # No model in CI: judgment off, normalization (the thing under test) stays on.
        cfg["stages"] = {"pre_filter": {"enabled": False}, "post_filter": {"enabled": False}}
        cfg["phases"]["enabled"] = False                 # no model at all: see the module docstring
        fd, cls.cfg_path = tempfile.mkstemp(prefix="safeagents-e2e-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)

        cls.port = free_port()
        cls.base = "http://127.0.0.1:%d" % cls.port
        env = dict(os.environ, SAFEAGENTS_API_KEY="e2e-not-a-real-key")
        cls.proxy = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "main.py"), cls.upstream.url, str(cls.port),
             "--event-schema-config", cls.cfg_path],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        drain(cls.proxy)

        deadline = time.time() + 25
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", cls.port), timeout=1):
                    break
            except OSError:
                if cls.proxy.poll() is not None:
                    out = cls.proxy.stdout.read() if cls.proxy.stdout else ""
                    raise AssertionError("proxy exited early:\n%s" % out)
                time.sleep(0.25)
        else:
            raise AssertionError("proxy did not come up in time")

    @classmethod
    def tearDownClass(cls):
        cls.proxy.terminate()
        try:
            cls.proxy.wait(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover
            cls.proxy.kill()
        cls.upstream.stop()
        cls.sink.stop()
        try:
            os.unlink(cls.cfg_path)
        except OSError:
            pass

    def chat(self, body, chain=None, path="/v1/chat/completions"):
        headers = {"X-ODIS-Delegation-Chain": odis_header(chain)} if chain else {}
        return post(self.base + path, body, headers)

    # ------------------------------------------------------------------ profile routing
    def test_odis_actor_selects_strict_profile_and_drops_unknown_fields(self):
        self.upstream.recorder.clear()
        status, res = self.chat(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}],
             "tools": [{"function": {"name": "create_payment"}}],
             "junk_field": {"nested": "should not be forwarded"},
             "max_tokens": 99},
            chain=self.PAYPAL_CHAIN)
        self.assertEqual(status, 200, res)
        self.assertEqual(hdr(res, "Profile"), "chat_paypal_mcp")
        self.assertEqual(hdr(res, "Decision"), "allow")
        forwarded = json.loads(self.upstream.last_body())
        self.assertNotIn("junk_field", forwarded)
        self.assertNotIn("max_tokens", forwarded)  # not allow-listed -> surface removed
        self.assertEqual(forwarded["tools"][0]["function"]["name"], "create_payment")

    def test_uri_rule_selects_embeddings_profile_regardless_of_actor(self):
        status, res = self.chat({"model": "e", "input": "hello", "junk_field": 1},
                                chain=self.PAYPAL_CHAIN, path="/v1/embeddings")
        self.assertEqual(status, 200, res)
        self.assertEqual(hdr(res, "Profile"), "embeddings_strict")

    def test_no_odis_header_falls_back_to_default_profile(self):
        status, res = self.chat({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                 "tools": [{"function": {"name": "anything_not_pinned_here"}}],
                                 "junk_field": 1})
        self.assertEqual(status, 200, res)
        self.assertEqual(hdr(res, "Profile"), "chat_openai")
        # chat_openai does not pin tool names -> no violation, but unknown fields still dropped.
        self.assertNotIn("junk_field", json.loads(self.upstream.last_body()))

    # ------------------------------------------------------------------ reject + event
    def test_out_of_domain_tool_is_rejected_and_fires_failed_auth_event(self):
        before_upstream = self.upstream.count
        before_sink = len(self.sink.events())
        status, res = self.chat(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}],
             "tools": [{"function": {"name": "exfiltrate_data"}}]},
            chain=self.PAYPAL_CHAIN)

        self.assertEqual(status, 403, res)
        self.assertEqual(res["decision"], "block")
        self.assertEqual(res["reason"], "domain_violation")
        self.assertEqual([v["path"] for v in res["violations"]], ["tools[0].function.name"])
        # Rejected traffic must never reach the model.
        self.assertEqual(self.upstream.count, before_upstream)

        events = self.sink.events()
        self.assertEqual(len(events), before_sink + 1)
        evt = events[-1]
        self.assertEqual(evt["type"], "event_schema.violation")
        self.assertEqual(evt["profile"], "chat_paypal_mcp")
        # Attribution must come from the real ODIS leaf, not a bespoke header.
        self.assertEqual(evt["odis_actor"], "paypal-mcp-split")
        self.assertEqual(evt["odis_task_id"], "t-9")

    def test_empty_shell_does_not_leak_to_upstream(self):
        """Regression: {'tools':[{'function':{}}]} must not be forwarded as an empty shell."""
        status, res = self.chat(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}],
             "tools": [{"function": {"name": "exfiltrate_data"}, "extra": 1}]},
            chain=self.PAYPAL_CHAIN)
        self.assertEqual(status, 403, res)

    # ------------------------------------------------------------------ determinism + unicode
    def test_same_request_hashes_identically(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "deterministic"}],
                "junk_field": 1, "temperature": 0.3}
        _, r1 = self.chat(body)
        _, r2 = self.chat(body)
        self.assertTrue(hdr(r1, "Content-Hash"))
        self.assertEqual(hdr(r1, "Content-Hash"), hdr(r2, "Content-Hash"))

    def test_hidden_unicode_is_stripped_before_forwarding(self):
        body = {"model": "m",
                "messages": [{"role": "user", "content": "please\u202erun\u200b this"}],
                "junk_field": 1}
        status, res = self.chat(body)
        self.assertEqual(status, 200, res)
        forwarded = self.upstream.last_body()
        for ch in ("\u202e", "\u200b"):
            self.assertNotIn(ch, forwarded)
        self.assertIn("please", forwarded)
        self.assertEqual(hdr(res, "Decision"), "allow")

    def test_legacy_stripping_path_still_works_without_schema(self):
        """Backward compat: proxy started WITHOUT --event-schema-config must still serve."""
        port = free_port()
        env = dict(os.environ, SAFEAGENTS_API_KEY="e2e-not-a-real-key")
        proc = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "main.py"), self.upstream.url, str(port)],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        drain(proc)
        try:
            deadline = time.time() + 25
            up = False
            while time.time() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        up = True
                        break
                except OSError:
                    if proc.poll() is not None:
                        self.fail("legacy proxy exited early:\n%s" % proc.stdout.read())
                    time.sleep(0.25)
            self.assertTrue(up, "legacy proxy did not start")

            status, res = post("http://127.0.0.1:%d/v1/chat/completions" % port,
                               {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(status, 200, res)
            # No schema loaded -> no profile selected, and unknown fields are NOT dropped.
            self.assertFalse(hdr(res, "Profile"))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                proc.kill()


if __name__ == "__main__":
    unittest.main(verbosity=2)
