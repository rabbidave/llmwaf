"""llmwaf start / the runtime poller: discovery, canonical BOM digests, signed binding events, drift-only re-validation,
loaded-first routing, upstream journal anchoring, and that local keys never leave loopback."""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import endpoints
import ocsf_emit
import runtimes

GGUF = os.path.join(os.path.abspath(os.sep), "m", "acme", "tiny-7b-GGUF", "tiny-7b-Q4_K_M.gguf")   # absolute on any OS


class _LlamaCpp(BaseHTTPRequestHandler):
    model_path = GGUF
    n_ctx, slots = 8192, 2

    def log_message(self, *a):
        pass

    def _json(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/props":
            return self._json(200, {"model_path": type(self).model_path, "build_info": "b1-test",
                                    "default_generation_settings": {"n_ctx": type(self).n_ctx},
                                    "total_slots": type(self).slots})
        if self.path == "/v1/models":
            return self._json(200, {"data": [{"id": type(self).model_path}]})
        return self._json(404, {})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        return self._json(400 if self.path in ("/v1/chat/completions", "/v1/completions") else 404, {})


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1]


class _Home(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="rt-")
        p = mock.patch.dict(os.environ, {"LLMWAF_HOME": self.home, "LLMWAF_ENDPOINTS": "", "OPENAI_BASE_URL": "",
                                         "ANTHROPIC_BASE_URL": "", "GOOGLE_GEMINI_BASE_URL": "",
                                         "LLMWAF_RUNTIMES": ""})
        p.start()
        self.addCleanup(p.stop)
        c = mock.patch("localize.catalog", return_value={"endpoints": []})
        c.start()
        self.addCleanup(c.stop)
        self.cfg = {"ocsf": {"enabled": True, "sign": "none"}}
        self.journal = os.path.join(self.home, "calls.jsonl")

    def chain(self):
        path = os.path.join(self.home, "ocsf", runtimes.CHAIN + ".jsonl")
        return [json.loads(x) for x in open(path, encoding="utf-8")] if os.path.exists(path) else []

    def bind(self, extra, **kw):
        endpoints._CACHE.clear()
        return runtimes.bind_all(self.cfg, extra=extra, install=False, bom=False, journal=self.journal, **kw)


class Bind(_Home):
    def test_a_runtime_is_found_bound_signed_and_routed_by_every_name(self):
        srv, base = _serve(_LlamaCpp)
        self.addCleanup(srv.shutdown)
        with open(self.journal, "w", encoding="utf-8") as f:
            f.write(json.dumps({"attestation": {"uid": "u1", "fingerprint": {"value": "ab" * 32}}}) + "\n")
        r = self.bind([base])
        self.assertEqual([x["server"] for x in r["runtimes"]], ["llama.cpp"])
        ev = self.chain()
        self.assertEqual([e["type_uid"] for e in ev], [502001])
        att = ev[0]["attestation_list"][0]
        self.assertEqual(ocsf_emit.fingerprint(ev[0]), att["fingerprint"]["value"])
        self.assertEqual(ev[0]["unmapped"]["llmwaf"]["upstream_head"]["fingerprint"], "ab" * 32)
        routes = json.load(open(runtimes.routes_path(), encoding="utf-8"))["routes"]
        for name in (GGUF, "tiny-7b-Q4_K_M.gguf", "tiny-7b@q4_k_m", "tiny-7b"):
            self.assertEqual(routes[name], base, name)
        self.assertEqual(runtimes.route_for("tiny-7b"), base)
        self.assertIsNone(runtimes.route_for("not-bound"))

    def test_an_llmwaf_proxy_is_not_a_runtime(self):
        class Proxy(_LlamaCpp):
            def do_GET(self):
                if self.path == "/health":
                    return self._json(200, {"posture": {"mode": "observe"}, "phases": {}})
                return super().do_GET()
        srv, base = _serve(Proxy)
        self.addCleanup(srv.shutdown)
        self.assertEqual(self.bind([base])["runtimes"], [])


class Revalidate(_Home):
    def test_only_drift_is_evidence(self):
        srv, base = _serve(_LlamaCpp)
        self.addCleanup(srv.shutdown)
        self.bind([base])
        self.assertEqual(self.bind([base], only_changes=True)["events"], 0)      # same models: re-validated quietly
        self.assertEqual(len(self.chain()), 1)
        _LlamaCpp.model_path = GGUF.replace("Q4_K_M", "Q8_0")                     # the runtime now serves another file
        self.addCleanup(setattr, _LlamaCpp, "model_path", GGUF)
        self.assertEqual(self.bind([base], only_changes=True)["events"], 1)
        change = self.chain()[-1]["unmapped"]["llmwaf"]["change"]
        self.assertEqual((change["kind"], change["models_removed"]), ("changed", [GGUF]))
        srv.shutdown()
        srv.server_close()
        self.assertEqual(self.bind([base], only_changes=True)["events"], 1)      # gone
        last = self.chain()[-1]
        self.assertEqual((last["unmapped"]["llmwaf"]["change"]["kind"], last["severity_id"]), ("gone", 3))
        self.assertEqual(json.load(open(runtimes.routes_path(), encoding="utf-8"))["routes"], {})

    def test_a_new_context_size_is_drift_with_the_same_files(self):
        srv, base = _serve(_LlamaCpp)
        self.addCleanup(srv.shutdown)
        self.bind([base])
        self.assertEqual(self.chain()[0]["unmapped"]["llmwaf"]["runtime"]["loaded"][0]["context_length"], 8192)
        _LlamaCpp.n_ctx, _LlamaCpp.slots = 32768, 4                                # reloaded: same model, new settings
        self.addCleanup(setattr, _LlamaCpp, "n_ctx", 8192)
        self.addCleanup(setattr, _LlamaCpp, "slots", 2)
        self.assertEqual(self.bind([base], only_changes=True)["events"], 1)
        ev = self.chain()[-1]["unmapped"]["llmwaf"]
        self.assertEqual((ev["change"]["models_removed"], ev["change"]["loaded_was"][0]["parallel"]), ([], 2))
        self.assertEqual((ev["runtime"]["loaded"][0]["context_length"], ev["runtime"]["loaded"][0]["parallel"]), (32768, 4))
        self.assertEqual(self.bind([base], only_changes=True)["events"], 0)      # and settles once bound

    def test_the_poller_is_off_at_zero_and_never_raises(self):
        self.assertFalse(runtimes.Poller({"runtimes": {"poll_s": 0}}).start())
        p = runtimes.Poller({"runtimes": {"poll_s": 60}})
        with mock.patch.object(runtimes, "bind_all", side_effect=OSError("disk")):
            self.assertEqual(p.run_once()["error"], "OSError")


class Digest(unittest.TestCase):
    def test_the_same_inventory_has_the_same_digest(self):
        a = [{"name": "x.gguf", "type": "machine-learning-model", "bom-ref": "random-1"}, {"name": "CrewAI", "bom-ref": "r2"}]
        b = [{"name": "CrewAI", "bom-ref": "r9"}, {"name": "x.gguf", "type": "machine-learning-model", "bom-ref": "random-7"}]
        self.assertEqual(runtimes.canonical(a), runtimes.canonical(b))
        self.assertTrue(all(c["bom-ref"].startswith("sha256:") for c in runtimes.canonical(a)))


class Routing(unittest.TestCase):
    def test_a_loaded_copy_wins_over_one_that_is_only_listed(self):
        path = os.path.join(tempfile.mkdtemp(), "r.json")
        r = runtimes.write_routes([
            {"base_url": "http://127.0.0.1:1234", "server": "lmstudio", "dialects": [], "models": ["tiny-7b"],
             "lmstudio": {"tiny-7b": {"loaded": False}}, "bom_sha256": None, "event": "e1"},
            {"base_url": "http://127.0.0.1:8080", "server": "llama.cpp", "dialects": [], "models": [GGUF],
             "bom_sha256": None, "event": "e2"}], path)
        self.assertEqual(r["tiny-7b"], "http://127.0.0.1:8080")

    def test_local_keys_only_go_to_loopback(self):
        self.assertTrue(endpoints.loopback("http://127.0.0.1:1234"))
        self.assertFalse(endpoints.loopback("https://api.example.com"))
        with mock.patch("systemone_client.resolve_api_key", return_value="local-key"):
            self.assertEqual(endpoints._key_for("http://localhost:1234"), "local-key")
            self.assertIsNone(endpoints._key_for("https://api.example.com"))


if __name__ == "__main__":
    unittest.main()
