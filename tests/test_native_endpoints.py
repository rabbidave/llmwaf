"""localize.py / endpoints.py / serve.py / jit._run_source: binaries named by their files, endpoints found by
probing (any dialect), llama.cpp launched only when nothing serves the binary, identity = the binary."""
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import endpoints as E  # noqa: E402
import jit  # noqa: E402
import judges as J  # noqa: E402
import localize as L  # noqa: E402
import serve  # noqa: E402

ENTRY = {"repo": "netprojects/Clef-2-GGUF", "gguf": "Clef-2-Q2_K_XL.gguf", "dialect": "systemone"}


class ModelIdTest(unittest.TestCase):
    def test_ids_come_from_the_binary_file_name(self):
        self.assertEqual(L.model_id("Clef-2-Q2_K_XL.gguf"), "clef-2@q2_k_xl")
        self.assertEqual(L.model_id("clairic-flash.Q2_K.gguf"), "clairic-flash@q2_k")
        self.assertEqual(L.model_id("Clef-Flash-Q4_K_M.gguf"), "clef-flash@q4_k_m")
        self.assertEqual(L.model_id("pplx-decider-v1.3-27B-IQ3_M.gguf"), "pplx-decider-v1.3-27b@iq3_m")
        self.assertEqual(L.model_id("Big-Q4_K_M-00001-of-00003.gguf"), "big@q4_k_m")
        self.assertEqual(L.model_id("model.gguf"), "model")


class SeedTest(unittest.TestCase):
    def test_a_file_already_on_disk_is_hard_linked_not_downloaded_again(self):
        with tempfile.TemporaryDirectory() as seed, tempfile.TemporaryDirectory() as dest:
            src = os.path.join(seed, "netprojects", "Clef-2-GGUF")
            os.makedirs(src)
            with open(os.path.join(src, "Clef-2-Q2_K_XL.gguf"), "wb") as f:
                f.write(b"GGUF....")
            linked = L._seed({"seed_dirs": [seed]}, ENTRY, dest, ["Clef-2-Q2_K_XL.gguf", "clef2_mlx/*", "absent.bin"])
            self.assertEqual(linked, ["Clef-2-Q2_K_XL.gguf"])
            self.assertTrue(os.path.samefile(os.path.join(src, "Clef-2-Q2_K_XL.gguf"),
                                             os.path.join(dest, "Clef-2-Q2_K_XL.gguf")))


class ServingTest(unittest.TestCase):
    def test_llama_cpp_serves_it_when_model_path_is_the_binary(self):
        info = {"up": True, "server": "llama.cpp", "dialects": ["chat", "systemone"],
                "model_path": r"C:\m\Clef-2-Q2_K_XL.gguf", "models": ["clef-2@q2_k_xl"]}
        self.assertEqual(E.serving(info, ENTRY, "systemone"), "clef-2@q2_k_xl")
        self.assertIsNone(E.serving(dict(info, model_path="/m/other.gguf"), ENTRY, "systemone"))

    def test_a_server_without_the_dialect_does_not_serve_it(self):
        info = {"up": True, "server": "llama.cpp", "dialects": ["chat"], "model_path": "/m/Clef-2-Q2_K_XL.gguf",
                "models": ["x"]}
        self.assertIsNone(E.serving(info, ENTRY, "systemone"))

    def test_lm_studio_listing_it_as_an_llm_cannot_answer_systemone(self):
        info = {"up": True, "server": "lmstudio", "dialects": ["chat", "systemone"],
                "lmstudio": {"clef-2": {"type": "llm"}}}
        self.assertIsNone(E.serving(info, ENTRY, "systemone"))
        info["lmstudio"] = {"clef-2@q2_k_xl": {"type": "decision"}}
        self.assertEqual(E.serving(info, ENTRY, "systemone"), "clef-2@q2_k_xl")

    def test_openai_compatible_matches_the_binary_id(self):
        info = {"up": True, "server": "openai-compatible", "dialects": ["systemone"], "models": ["Clef-2@Q2_K_XL"]}
        self.assertEqual(E.serving(info, ENTRY, "systemone"), "Clef-2@Q2_K_XL")


class _Fake(BaseHTTPRequestHandler):
    """A llama.cpp-like server: /props, /v1/models, chat present, /v1/systemone 501 (not a decision model)."""

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/props":
            return self._send(200, {"model_path": "/m/askmdb.gguf", "build_info": "b1"})
        if self.path == "/v1/models":
            return self._send(200, {"data": [{"id": "askmdb"}]})
        self._send(404, {})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/v1/systemone":
            return self._send(501, {"error": "This model is not a decision model"})
        if self.path in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
            return self._send(400, {"error": "messages required"})
        self._send(404, {})

    def log_message(self, *a):
        pass


class DetectTest(unittest.TestCase):
    def test_dialects_and_family_are_probed_and_501_is_not_support(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            info = E.detect("http://127.0.0.1:%d" % srv.server_port, key="", fresh=True)
        finally:
            srv.shutdown()
        self.assertEqual(info["server"], "llama.cpp")
        self.assertEqual(sorted(info["dialects"]), ["chat", "completions", "messages"])
        self.assertEqual(info["models"], ["askmdb"])

    def test_nothing_listening_is_down(self):
        self.assertFalse(E.detect("http://127.0.0.1:9", key="", fresh=True)["up"])


def _source_judge():
    spec = {"name": "clef", "kind": "systemone", "source": "clef-2", "base_url": "auto", "timeout": 60,
            "jit_ttl": 900, "chunk_tokens": 3000}
    return types.SimpleNamespace(spec=spec, kind="systemone", base="auto", model="clef-2@q2_k_xl", key=None,
                                 timeout=60.0)


class RunSourceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        mock.patch.object(jit, "STATE_DIR", self.tmp.name).start()
        mock.patch.object(L, "catalog", lambda path=None: {"models": {"clef-2": ENTRY}, "root": self.tmp.name}).start()
        mock.patch.object(serve, "running", lambda cat=None: {}).start()
        self.touched = []
        mock.patch.object(serve, "touch", lambda n, cat=None: self.touched.append(n)).start()

    def tearDown(self):
        mock.patch.stopall()
        self.tmp.cleanup()

    def test_a_running_endpoint_that_serves_the_binary_is_used_without_launching(self):
        mock.patch.object(E, "resolve", lambda e, d, extra=None, fresh=False: {
            "base_url": "http://127.0.0.1:1234", "model": "clef-2@q2_k_xl", "dialect": d, "server": "lmstudio"}).start()
        up = mock.patch.object(serve, "up").start()
        ens = mock.patch.object(jit, "ensure", return_value={"state": "warm"}).start()
        j = _source_judge()
        jit.run(j, lambda c: {"score": 0.5}, "page")
        up.assert_not_called()
        # LM Studio lists models it has not loaded: it is loaded by lms with the TTL first, outside the gate
        self.assertEqual(ens.call_args[0][3], "clef-2@q2_k_xl")
        self.assertEqual(ens.call_args[0][0]["jit_ttl"], 900)
        self.assertEqual(j.base, "http://127.0.0.1:1234")
        self.assertEqual(self.touched, [])

    def test_nothing_serving_it_launches_its_runtime_and_scales_for_paging(self):
        mock.patch.object(E, "resolve", lambda *a, **k: None).start()
        mock.patch.object(serve, "up", lambda n, ttl, load_timeout, cat=None: {
            "base_url": "http://127.0.0.1:51186", "model": "clef-2@q2_k_xl", "runtime": "rt", "paging": True}).start()
        j = _source_judge()
        jit.run(j, lambda c: {"score": 0.9}, "page")
        self.assertEqual((j.base, j.model, j.timeout), ("http://127.0.0.1:51186", "clef-2@q2_k_xl", 240.0))
        self.assertEqual(self.touched, ["clef-2"])

    def test_an_endpoint_that_went_away_is_deferred_and_forgotten(self):
        mock.patch.object(E, "resolve", lambda *a, **k: None).start()
        mock.patch.object(serve, "up", lambda n, ttl, load_timeout, cat=None: {
            "base_url": "http://127.0.0.1:51186", "model": "m", "runtime": "rt", "paging": False}).start()
        forgot = mock.patch.object(E, "detect").start()

        def gone(c):
            raise J.JudgeDegraded("chunk 0: http_0 URLError: [WinError 10061] refused")
        with self.assertRaises(J.JudgeDeferred) as cm:
            jit.run(_source_judge(), gone, "page")
        self.assertIn("unloaded", str(cm.exception))
        forgot.assert_called_once()

    def test_a_launch_still_building_is_deferred(self):
        mock.patch.object(E, "resolve", lambda *a, **k: None).start()

        def building(*a, **k):
            raise J.JudgeDeferred("loading: building runtime", retry_after=600)
        mock.patch.object(serve, "up", building).start()
        with self.assertRaises(J.JudgeDeferred):
            jit.run(_source_judge(), lambda c: {}, "page")


class IdentityTest(unittest.TestCase):
    def test_a_catalogued_judge_is_its_binary_not_its_endpoint_or_lifecycle(self):
        bid = {"repo": "r", "revision": "c0ffee", "sha256": "ab" * 32, "model_id": "m@q", "runtime": "rt"}
        with mock.patch.object(J.Judge, "binary_identity", lambda self: bid), \
             mock.patch.object(L, "describe_model", lambda n, cat=None: {"model_id": "m@q"}):
            a = J.Judge({"name": "clef", "kind": "systemone", "source": "clef-2", "base_url": "auto", "jit_ttl": 900,
                         "_comment": "x"})
            b = J.Judge({"name": "clef", "kind": "systemone", "source": "clef-2", "base_url": "http://h:1", "jit_ttl": 60,
                         "_comment": "y", "timeout": 5})
            self.assertEqual(a.cache_identity(), b.cache_identity())
            self.assertEqual(a.cache_identity()["binary"], bid)


if __name__ == "__main__":
    unittest.main()
