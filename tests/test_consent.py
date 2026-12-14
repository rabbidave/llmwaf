"""serve.py consent: stock runtimes run without asking; a fork / patch / companion needs an approved fingerprint."""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judges as J  # noqa: E402
import localize  # noqa: E402
import serve  # noqa: E402


def _cat(root):
    return {"root": root, "seed_dirs": [], "endpoints": [], "default_runtime": "stock",
            "runtimes": {"stock": {"git": "https://github.com/ggml-org/llama.cpp", "ref": "b1", "commit": "c1",
                                   "dir": "runtimes/stock", "binary": "llama-server.exe"},
                         "patched": {"git": "https://github.com/ggml-org/llama.cpp", "ref": "b1", "commit": "c1",
                                     "dir": "runtimes/patched", "binary": "llama-server.exe",
                                     "patches": [{"model": "two", "file": "fix.patch"}]}},
            "models": {"one": {"repo": "org/one-GGUF", "revision": "r", "gguf": "one-Q4_K_M.gguf"},
                       "two": {"repo": "org/two-GGUF", "revision": "r", "gguf": "two-Q2_K.gguf", "runtime": "patched",
                               "companion": "head", "env": {"X": "1"}}},
            "corpora": {}}


class Consent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cat = _cat(self.tmp.name)
        env = mock.patch.dict(os.environ, {"LLMWAF_LOCALIZE_ROOT": self.tmp.name})   # the env root outranks the catalogue's
        env.start()
        self.addCleanup(env.stop)
        d = localize.describe_model("two", self.cat)["dir"]
        os.makedirs(os.path.join(d, "pkg"), exist_ok=True)
        open(os.path.join(d, "fix.patch"), "w").write("--- a\n+++ b\n")
        open(os.path.join(d, "pkg", "server.py"), "w").write("print(1)\n")
        self.d = d
        os.environ["LLMWAF_NONINTERACTIVE"] = "1"

    def tearDown(self):
        os.environ.pop("LLMWAF_NONINTERACTIVE", None)
        self.tmp.cleanup()

    def test_stock_needs_no_approval(self):
        c = serve.classify("one", self.cat)
        self.assertEqual(c["class"], "stock")
        self.assertEqual(serve.require_consent("one", self.cat)["class"], "stock")

    def test_fork_defers_until_approved_and_notifies_once(self):
        c = serve.classify("two", self.cat)
        self.assertEqual(c["class"], "fork")
        self.assertTrue(any("patch fix.patch" in w for w in c["why"]))
        self.assertTrue(any("companion head" in w for w in c["why"]))
        with mock.patch.object(serve, "_notify") as note:
            for _ in range(2):
                with self.assertRaises(J.JudgeDeferred) as cm:
                    serve.require_consent("two", self.cat)
                self.assertIn("consent", str(cm.exception))
            self.assertEqual(note.call_count, 1)
        serve.approve("two", self.cat)
        self.assertEqual(serve.require_consent("two", self.cat)["class"], "fork")

    def test_changed_patch_or_companion_asks_again(self):
        serve.approve("two", self.cat)
        open(os.path.join(self.d, "fix.patch"), "a").write("+evil\n")
        with mock.patch.object(serve, "_notify"):
            with self.assertRaises(J.JudgeDeferred):
                serve.require_consent("two", self.cat)
        serve.approve("two", self.cat)
        open(os.path.join(self.d, "pkg", "server.py"), "a").write("print(2)\n")
        with mock.patch.object(serve, "_notify"):
            with self.assertRaises(J.JudgeDeferred):
                serve.require_consent("two", self.cat)

    def test_revoke(self):
        serve.approve("two", self.cat)
        serve.approve("two", self.cat, revoke=True)
        with mock.patch.object(serve, "_notify"):
            with self.assertRaises(J.JudgeDeferred):
                serve.require_consent("two", self.cat)

    def test_launch_checks_consent_before_building(self):
        open(localize.describe_model("two", self.cat)["gguf"], "wb").write(b"GGUF")
        with mock.patch.object(serve, "_notify"), mock.patch.object(serve.subprocess, "Popen") as po:
            with self.assertRaises(J.JudgeDeferred) as cm:
                serve._launch("two", 600, 10, self.cat)
            self.assertIn("consent", str(cm.exception))
            po.assert_not_called()


if __name__ == "__main__":
    unittest.main()
