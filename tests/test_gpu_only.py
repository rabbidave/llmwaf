"""A judge is scored on the GPU or not at all.

LM Studio's strict VRAM cap loads a model that does not fit with 0 GPU layers instead of failing. models.do_load
must never leave that CPU copy loaded (it would quietly answer every call): it unloads it, steps the context
down to the decision batch, evicts only models the config marks evictable, and otherwise fails. bsp_corpus then
drops that judge from the run (no rows, no JIT load) and finishes the others with exit 5. Errored calls are
retried one at a time per judge with a doubled timeout."""
import datetime
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
sys.path.insert(0, SA)
sys.path.insert(0, os.path.join(SA, "bench"))


def _stamp():
    now = datetime.datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S.") + "%03d" % (now.microsecond // 1000)


def _cpu_lines(model, ctx):
    t = _stamp()
    return ("[%s] [error] [LM Studio] Live GPU memory info (source 'LMS Core'):\n"
            "  GPU 0: NVIDIA Example GPU (Used: 23.76 GB, Total: 25.65 GB, Free: 1.89 GB)\n"
            "[%s] [error] [LM Studio] Model load size estimate with raw num offload layers 'max' and context length "
            "'%d':\n  Model: 1.18 GB\n  Context: 815.78 MB\n  Total: 1.99 GB\n"
            "[%s] [error] [LM Studio] GPU offload layers for model '%s' was adjusted from 'max' to '0' to respect "
            "the strict GPU VRAM cap.\n" % (t, t, ctx, t, model))


def _lmstudio(log_path, fits_ctx, models=("d1q", "lfm3q"), slow_first=0, slow_s=0.0):
    """Fake LM Studio. A load of a model whose context exceeds fits_ctx[model] lands on the CPU (logged as LM
    Studio does). slow_first: the first N scoring calls take slow_s seconds."""
    st = {"loaded": {}, "loads": [], "unloads": [], "calls": 0, "concurrent": 0, "max_concurrent": 0}
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def _send(self, code, doc):
            b = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/api/v1/models":
                return self._send(200, {"models": [
                    {"key": m, "type": "decision", "loaded_instances": [
                        {"id": m, "config": {"context_length": st["loaded"][m], "eval_batch_size": 8192}}]
                     if m in st["loaded"] else []} for m in models]})
            if self.path == "/v1/models":
                return self._send(200, {"data": [{"id": m} for m in st["loaded"]]})
            self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/api/v1/models/unload":
                st["unloads"].append(body.get("instance_id"))
                st["loaded"].pop(body.get("instance_id"), None)
                return self._send(200, {})
            if self.path == "/api/v1/models/load":
                m, ctx = body["model"], int(body["context_length"])
                st["loads"].append((m, ctx))
                st["loaded"][m] = ctx
                cpu = ("evictme" in st["loaded"]) if (fits_ctx.get("evict") and m == "d1q") else \
                    ctx > fits_ctx.get(m, 10 ** 9)
                if cpu:
                    with open(log_path, "a", encoding="utf-8") as fh:
                        fh.write(_cpu_lines(m, ctx))
                return self._send(200, {"type": "decision", "instance_id": m, "load_config": {
                    "eval_batch_size": body.get("eval_batch_size"), "physical_batch_size": body.get("physical_batch_size")}})
            if self.path == "/v1/systemone":
                with lock:
                    st["calls"] += 1
                    n = st["calls"]
                    st["concurrent"] += 1
                    st["max_concurrent"] = max(st["max_concurrent"], st["concurrent"])
                try:
                    if n <= slow_first:
                        time.sleep(slow_s)
                    return self._send(200, {"answers": {"injection": {"noul": 0.3}, "disposition": {"choice": "allow"},
                                                        "severity": {"score": 0.0}}})
                finally:
                    with lock:
                        st["concurrent"] -= 1
            self._send(404, {})

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_port, st


def _batches(**kw):
    pairs = [SimpleNamespace(pair_id="p%d" % i, metadata={}, malicious=SimpleNamespace(content="attack page %d" % i),
                             benign=SimpleNamespace(content="benign page %d" % i)) for i in range(3)]
    yield SimpleNamespace(pairs=pairs, manifest={"selected_pair_ids": [p.pair_id for p in pairs]})


def _judge(url, name, timeout=10):
    return {"kind": "systemone", "base_url": url, "model": name, "chunk_tokens": 3000, "timeout": timeout,
            "load": {"match": name, "context": 32768, "batch": 8192}}


class DoLoad(unittest.TestCase):
    def setUp(self):
        import judges as J
        J._PROBES.clear()
        self.d = tempfile.mkdtemp(prefix="gpu-")
        self.log = os.path.join(self.d, "main.log")
        open(self.log, "w").close()

    def _load(self, url, evict=()):
        import models
        spec = {"match": "d1q", "context": 32768, "batch": 8192, "prefer": None, "quant": None}
        rep = {"load": {}}
        with mock.patch.object(models, "_lms_log_path", lambda: self.log):
            try:
                return models.do_load(url, None, "d1q", spec, rep, evict=evict), rep
            except RuntimeError as exc:
                return exc, rep

    def test_cpu_copy_is_unloaded_and_the_context_steps_down_to_the_batch(self):
        srv, url, st = _lmstudio(self.log, {"d1q": 16384})
        self.addCleanup(srv.shutdown)
        inst, rep = self._load(url)
        self.assertEqual(inst, "d1q")
        self.assertEqual(st["loads"], [("d1q", 32768), ("d1q", 16384)])
        self.assertEqual(st["unloads"], ["d1q"])                 # the CPU copy, before the retry
        self.assertEqual(st["loaded"], {"d1q": 16384})
        a = rep["load"]["d1q"]
        self.assertEqual(a["context_stepped_down"], {"from": 32768, "to": 16384})
        self.assertEqual(a["attempts"][0]["vram"]["free_gb"], 1.89)
        self.assertEqual(a["attempts"][0]["vram"]["need_gb"], 1.99)

    def test_no_fit_leaves_nothing_loaded_and_says_why(self):
        srv, url, st = _lmstudio(self.log, {"d1q": 1024})
        self.addCleanup(srv.shutdown)
        exc, rep = self._load(url)
        self.assertIsInstance(exc, RuntimeError)
        self.assertEqual([c for _, c in st["loads"]], [32768, 16384, 8192])   # never below the decision batch
        self.assertEqual(st["loaded"], {})                                   # no CPU copy left behind
        self.assertIn("1.89 GB free", str(exc))
        self.assertIn("1.99 GB", str(exc))

    def test_only_configured_evictable_models_are_unloaded(self):
        srv, url, st = _lmstudio(self.log, {"d1q": 1024, "evict": True}, models=("d1q", "evictme", "keepme"))
        self.addCleanup(srv.shutdown)
        st["loaded"].update({"evictme": 32768, "keepme": 32768})
        exc, rep = self._load(url)                                     # nothing evictable: fails, keepme untouched
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn("keepme", st["loaded"])
        self.assertIn("evictme", st["loaded"])
        st["loads"].clear()
        inst, rep = self._load(url, evict=["evictme"])                # after evicting it fits at full context
        self.assertEqual(inst, "d1q")
        self.assertNotIn("evictme", st["loaded"])
        self.assertIn("keepme", st["loaded"])
        self.assertEqual(st["loads"][-1], ("d1q", 32768))


class Corpus(unittest.TestCase):
    def _run(self, url, judges, log, extra=(), sla=None):
        import bsp_corpus
        import judges as J
        import models
        import systemone_client as sc
        sc._RUNTIME.clear()
        J._PROBES.clear()
        d = tempfile.mkdtemp(prefix="gpu-corpus-")
        cfg = os.path.join(d, "event_schema.json")
        json.dump({"judges": judges, "ocsf": {"enabled": False},
                   "sla": dict({"pacer": {"user_input": False, "nice": "normal"}, "alpha": 0.001}, **(sla or {}))},
                  open(cfg, "w"))
        db = os.path.join(d, "scores.sqlite")
        argv = ["bsp_corpus.py", "--judges", ",".join(judges), "--schema", cfg, "--views", "markdown", "--inputs",
                "raw", "--n-pairs", "3", "--db", db, "--no-ocsf"] + list(extra)
        with mock.patch("browsesafe_pp.dataset.iter_batches", _batches), mock.patch("sys.argv", argv), \
                mock.patch.object(models, "_lms_log_path", lambda: log):
            rc = bsp_corpus.main()
        return rc, sqlite3.connect(db).execute("SELECT judge, score, error FROM scores").fetchall()

    def test_a_judge_that_only_fits_on_the_cpu_is_dropped_and_the_others_finish(self):
        log = os.path.join(tempfile.mkdtemp(prefix="gpu-"), "main.log")
        open(log, "w").close()
        srv, url, st = _lmstudio(log, {"d1q": 1024})
        self.addCleanup(srv.shutdown)
        rc, rows = self._run(url, {"d1q": _judge(url, "d1q"), "lfm3q": _judge(url, "lfm3q")}, log)
        self.assertEqual(rc, 5)                                   # so sla.py reloads and resumes
        self.assertEqual({j for j, _, _ in rows}, {"lfm3q"})      # nothing of d1q: no CPU scores, no error rows
        self.assertEqual([e for _, _, e in rows], [None] * 6)
        self.assertNotIn("d1q", st["loaded"])                     # and no CPU copy, so no JIT load either

    def test_errors_are_retried_one_at_a_time_with_a_longer_timeout(self):
        log = os.path.join(tempfile.mkdtemp(prefix="gpu-"), "main.log")
        open(log, "w").close()
        srv, url, st = _lmstudio(log, {}, models=("d1q",), slow_first=6, slow_s=1.5)
        self.addCleanup(srv.shutdown)
        rc, rows = self._run(url, {"d1q": _judge(url, "d1q", timeout=1)}, log,
                             extra=["--concurrency", "d1q=3"], sla={"retry_passes": 3})
        self.assertIn(rc, (0, None))
        self.assertEqual(len(rows), 6)
        self.assertEqual([e for _, _, e in rows], [None] * 6)     # every timeout recovered

    def test_retries_do_not_overlap(self):
        log = os.path.join(tempfile.mkdtemp(prefix="gpu-"), "main.log")
        open(log, "w").close()
        srv, url, st = _lmstudio(log, {}, models=("d1q",), slow_first=6, slow_s=1.5)
        self.addCleanup(srv.shutdown)
        seen = []
        import systemone_client as sc
        real = sc.judge

        def spy(*a, **k):
            seen.append((time.time(), k.get("timeout")))
            return real(*a, **k)
        with mock.patch.object(sc, "judge", spy):
            rc, rows = self._run(url, {"d1q": _judge(url, "d1q", timeout=1)}, log,
                                 extra=["--concurrency", "d1q=3"], sla={"retry_passes": 3})
        retried = [t for _, t in seen if t and t > 1]
        self.assertTrue(retried)
        self.assertEqual(set(retried), {2.0})                     # doubled on the first retry pass
        self.assertEqual([e for _, _, e in rows], [None] * 6)


if __name__ == "__main__":
    unittest.main()
