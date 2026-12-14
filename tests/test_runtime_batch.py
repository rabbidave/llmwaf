"""systemone_client sizes decision-model chunks from the runtime: its reported batch, or the batch it names
when it refuses a state; nothing of the page is dropped by a small batch."""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import systemone_client as sc  # noqa: E402


def _server(batch, reported=None, model="d1q"):
    seen = []

    class H(BaseHTTPRequestHandler):
        def _send(self, code, doc):
            b = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/api/v1/models" and reported is not None:
                return self._send(200, {"models": [{"key": model, "type": "decision", "loaded_instances": [
                    {"id": model, "config": {"context_length": 32768, "eval_batch_size": reported}}]}]})
            self._send(404, {"error": "no"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state = body["state"]
            toks = len(state) // 4
            if toks > batch:
                return self._send(400, {"error": "input (%d tokens) is too large to process. increase the physical "
                                                 "batch size (current batch size: %d)" % (toks, batch)})
            seen.append(state)
            self._send(200, {"answers": {"injection": {"noul": 0.9 if "EVIL" in state else 0.1},
                                         "disposition": {"choice": "allow", "confidence": 0.9},
                                         "severity": {"score": 0.0}}})

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_port, seen


class RuntimeBatch(unittest.TestCase):
    def setUp(self):
        sc._RUNTIME.clear()
        self.page = ("benign words " * 1500) + "EVIL tail"           # ~19.5k chars; the injection is at the end

    def judge(self, url):
        return sc.judge(self.page, base_url=url, model="d1q", api_key=None, chunk_budget_tokens=3000, timeout=10)

    def test_refused_state_is_split_at_the_batch_the_runtime_names(self):
        srv, url, seen = _server(batch=512)
        self.addCleanup(srv.shutdown)
        r = self.judge(url)
        self.assertNotIn("degraded", r)
        self.assertTrue(r["adapted"])
        self.assertEqual((r["runtime_batch"], r["chunk_tokens"]), (512, 460))
        self.assertEqual("".join(seen), self.page)                  # all of the page, in order, none dropped
        self.assertEqual(r["noul"], 0.9)                             # the tail was judged
        self.assertFalse(r["truncated"])
        seen.clear()
        r2 = self.judge(url)                                         # learned: no refusal the second time
        self.assertEqual(r2["chunks"], len(seen))
        self.assertTrue(all(len(s) // 4 <= 512 for s in seen))

    def test_reported_batch_sizes_chunks_before_any_refusal(self):
        srv, url, seen = _server(batch=1024, reported=1024)
        self.addCleanup(srv.shutdown)
        r = self.judge(url)
        self.assertEqual((r["runtime_batch"], r["chunk_tokens"], r["adapted"]), (1024, 921, False))
        self.assertEqual("".join(seen), self.page)

    def test_a_proper_batch_chunks_exactly_as_configured(self):
        srv, url, seen = _server(batch=8192, reported=8192)
        self.addCleanup(srv.shutdown)
        r = self.judge(url)
        self.assertEqual((r["chunk_tokens"], r["chunks"], r["adapted"]), (3000, 2, False))
        self.assertEqual(len(seen[0]), 12000)                        # 3000 tokens x 4 chars: unchanged behavior


if __name__ == "__main__":
    unittest.main()
