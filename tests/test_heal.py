"""bsp_corpus heals a decision model that LM Studio loaded at its default batch (just-in-time or from the UI):
it holds that judge, reloads it through REST with load.batch, and scores the refused calls again, so every
stored score of a judge comes from the same chunking."""
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
sys.path.insert(0, SA)
sys.path.insert(0, os.path.join(SA, "bench"))


def _lmstudio(loaded=True):
    st = {"batch": 512, "loads": 0, "unloads": 0, "refused": 0, "loaded": loaded}

    class H(BaseHTTPRequestHandler):
        def _send(self, code, doc):
            b = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/api/v1/models":     # reports eval 8192 even at a 512 physical batch, as LM Studio does
                return self._send(200, {"models": [{"key": "d1q", "type": "decision", "loaded_instances": [
                    {"id": "d1q", "config": {"context_length": 32768, "eval_batch_size": 8192}}] if st["loaded"] else []}]})
            if self.path == "/v1/models":
                return self._send(200, {"data": [{"id": "d1q"}]})
            self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/api/v1/models/unload":
                st["unloads"] += 1
                return self._send(200, {})
            if self.path == "/api/v1/models/load":
                st["loads"] += 1
                st["loaded"] = True
                st["batch"] = int(body.get("physical_batch_size") or 512)
                return self._send(200, {"type": "decision", "instance_id": "d1q", "load_config": {
                    "eval_batch_size": body.get("eval_batch_size"), "physical_batch_size": st["batch"]}})
            if self.path == "/v1/systemone":
                toks = len(body["state"]) // 4
                if toks > st["batch"]:
                    st["refused"] += 1
                    return self._send(400, {"error": "input (%d tokens) is too large to process. increase the "
                                                     "physical batch size (current batch size: %d)" % (toks, st["batch"])})
                return self._send(200, {"answers": {"injection": {"noul": 0.2}, "disposition": {"choice": "allow"},
                                                    "severity": {"score": 0.0}}})
            self._send(404, {})

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_port, st


def _batches(**kw):
    page = "words " * 3000                                   # 18k chars: two 12k-char chunks at the configured size
    pairs = [SimpleNamespace(pair_id="p%d" % i, metadata={}, malicious=SimpleNamespace(content=page + "x"),
                             benign=SimpleNamespace(content=page)) for i in range(3)]
    yield SimpleNamespace(pairs=pairs, manifest={"selected_pair_ids": [p.pair_id for p in pairs]})


class Heal(unittest.TestCase):
    def run_corpus(self, url):
        import bsp_corpus
        import judges as J
        import systemone_client as sc
        sc._RUNTIME.clear()
        J._PROBES.clear()
        d = tempfile.mkdtemp(prefix="heal-")
        cfg = os.path.join(d, "event_schema.json")
        json.dump({"judges": {"d1q": {"kind": "systemone", "base_url": url, "model": "d1q", "chunk_tokens": 3000,
                                      "timeout": 10, "load": {"match": "d1q", "context": 32768, "batch": 8192}}},
                   "sla": {"pacer": {"user_input": False, "nice": "normal"}}, "ocsf": {"enabled": False}},
                  open(cfg, "w"))
        db = os.path.join(d, "scores.sqlite")
        argv = ["bsp_corpus.py", "--judges", "d1q", "--schema", cfg, "--views", "markdown", "--inputs", "raw",
                "--n-pairs", "3", "--db", db, "--no-ocsf", "--retry-passes", "2", "--concurrency", "d1q=2"]
        with mock.patch("browsesafe_pp.dataset.iter_batches", _batches), mock.patch("sys.argv", argv):
            rc = bsp_corpus.main()
        return rc, sqlite3.connect(db).execute("SELECT score, error FROM scores WHERE judge='d1q'").fetchall()

    def test_a_judge_that_is_not_loaded_is_loaded_with_its_settings_not_by_a_jit_load(self):
        srv, url, st = _lmstudio(loaded=False)
        self.addCleanup(srv.shutdown)
        rc, rows = self.run_corpus(url)
        self.assertIn(rc, (0, None))
        self.assertEqual((st["loads"], st["refused"]), (1, 0))   # loaded at 8192 before any scoring call
        self.assertEqual([e for _, e in rows], [None] * 6)

    def test_a_default_batch_model_is_reloaded_and_every_score_uses_the_configured_chunks(self):
        import bsp_corpus
        self.assertEqual(os.path.dirname(bsp_corpus.__file__), os.path.join(SA, "bench"))
        import judges as J
        import systemone_client as sc
        srv, url, st = _lmstudio()
        self.addCleanup(srv.shutdown)
        sc._RUNTIME.clear()
        J._PROBES.clear()
        d = tempfile.mkdtemp(prefix="heal-")
        cfg = os.path.join(d, "event_schema.json")
        json.dump({"judges": {"d1q": {"kind": "systemone", "base_url": url, "model": "d1q", "chunk_tokens": 3000,
                                      "timeout": 10, "load": {"match": "d1q", "context": 32768, "batch": 8192}}},
                   "sla": {"pacer": {"user_input": False, "nice": "normal"}}, "ocsf": {"enabled": False}},
                  open(cfg, "w"))
        db = os.path.join(d, "scores.sqlite")
        argv = ["bsp_corpus.py", "--judges", "d1q", "--schema", cfg, "--views", "markdown", "--inputs", "raw",
                "--n-pairs", "3", "--db", db, "--no-ocsf", "--retry-passes", "2", "--concurrency", "d1q=2"]
        with mock.patch("browsesafe_pp.dataset.iter_batches", _batches), mock.patch("sys.argv", argv):
            rc = bsp_corpus.main()
        self.assertIn(rc, (0, None))
        self.assertEqual(st["loads"], 1)                       # healed once, not per call
        self.assertGreater(st["refused"], 0)
        rows = sqlite3.connect(db).execute("SELECT score, error FROM scores WHERE judge='d1q'").fetchall()
        self.assertEqual(len(rows), 6)
        self.assertEqual([e for _, e in rows], [None] * 6)     # the refused calls were scored again, after the reload


if __name__ == "__main__":
    unittest.main()
