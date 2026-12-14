"""The runtime build is the same argv steps on every OS (a tag or a bare commit, then the catalogue's patches, then
cmake); the hf CLI falls back to `uvx hf`; serve's consent toast obeys LLMWAF_NOTIFY_DESKTOP like every other notice."""
import os
import unittest
from unittest import mock

import localize
import serve

CAT = {"root": None, "models": {"m": {"repo": "org/m-GGUF", "gguf": "m.gguf", "files": ["x.patch"]}},
       "runtimes": {
           "tagged": {"git": "https://example.org/llama.cpp", "ref": "b1", "dir": "rt/tagged", "binary": "build/bin/llama-server.exe"},
           "pinned": {"git": "https://example.org/llama.cpp", "commit": "c0ffee" * 6 + "c0ff", "dir": "rt/pinned",
                      "binary": "build/bin/llama-server.exe", "patches": [{"model": "m", "file": "x.patch"}], "cuda": False}}}


class Steps(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(localize, "localize_model")          # the patch file "is there": no download
        self.loc = p.start()
        self.addCleanup(p.stop)
        q = mock.patch("os.path.isfile", side_effect=lambda f: f.endswith("x.patch"))
        q.start()
        self.addCleanup(q.stop)

    def test_a_tag_is_a_shallow_clone(self):
        s = serve.build_steps(CAT, "tagged")
        self.assertEqual(s[0][:5], ["git", "clone", "--depth", "1", "--branch"])
        self.assertEqual(s[-1][:2], ["cmake", "--build"])

    def test_a_bare_commit_is_fetched_patched_and_built_without_cuda_when_told(self):
        s = serve.build_steps(CAT, "pinned")
        self.assertEqual([a[0:4] for a in s[:3]], [["git", "init", s[0][2]], ["git", "-C", s[0][2], "fetch"],
                                                   ["git", "-C", s[0][2], "checkout"]])
        self.assertIn(CAT["runtimes"]["pinned"]["commit"], s[1])
        self.assertTrue(s[3][-1].endswith(os.path.join("org", "m-GGUF", "x.patch")))
        self.assertFalse(any(a.startswith("-DGGML_CUDA") for a in s[4]))
        self.loc.assert_not_called()

    def test_the_binary_has_no_exe_suffix_off_windows(self):
        with mock.patch.object(serve.os, "name", "posix"):
            self.assertFalse(serve.runtime(CAT, "tagged")["exe"].endswith(".exe"))


class HfCli(unittest.TestCase):
    def test_uvx_stands_in_for_a_missing_hf(self):
        which = {"hf": None, "uvx": "/bin/uvx"}
        with mock.patch.object(localize.shutil, "which", side_effect=which.get):
            self.assertEqual(localize.hf_cmd(), ["/bin/uvx", "hf"])
        with mock.patch.object(localize.shutil, "which", return_value=None):
            self.assertRaises(SystemExit, localize.hf_cmd)


class Toast(unittest.TestCase):
    def test_no_toast_when_desktop_notices_are_off(self):
        with mock.patch.dict(os.environ, {"LLMWAF_NOTIFY_DESKTOP": "0"}), \
                mock.patch.object(serve.subprocess, "Popen") as pop:
            serve._notify("t", "b")
        pop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
