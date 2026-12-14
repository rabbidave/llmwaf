"""Corpora track the latest revision: re-resolved on every localize, the commit used recorded. Models stay locked
to their first commit (their code and weights run here). BrowseSafe++ runs resolve `main` and record the commit."""
import os
import tempfile
import unittest
from unittest import mock

import bsp_corpus
import localize

CAT = {"root": None, "models": {"m": {"repo": "org/model", "files": ["m.gguf"]}},
       "corpora": {"c": {"repo": "org/corpus", "type": "dataset", "files": ["c.jsonl"], "dir": "corpora"}}}


class Latest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="loc-")
        p = mock.patch.dict(os.environ, {"LLMWAF_LOCALIZE_ROOT": self.root, "LLMWAF_HOME": self.root})
        p.start()
        self.addCleanup(p.stop)
        self.heads = iter(["c1" * 20, "c2" * 20, "m1" * 20, "m2" * 20])
        r = mock.patch.object(localize, "resolve_revision", side_effect=lambda repo, kind: next(self.heads))
        r.start()
        self.addCleanup(r.stop)
        self.fetched = []
        d = mock.patch.object(localize, "_download", side_effect=lambda e, f, rev, dest, t: self.fetched.append(rev))
        d.start()
        self.addCleanup(d.stop)

    def test_a_corpus_follows_upstream_and_records_the_commit(self):
        self.assertEqual(localize.localize_corpus("c", CAT)["revision"], "c1" * 20)
        self.assertEqual(localize.localize_corpus("c", CAT)["revision"], "c2" * 20)     # upstream moved: so do we
        self.assertEqual(self.fetched, ["c1" * 20, "c2" * 20])
        self.assertEqual(localize.lock(CAT)["corpus:c"]["revision"], "c2" * 20)

    def test_a_model_stays_on_its_first_commit(self):
        next(self.heads), next(self.heads)
        self.assertEqual(localize._pin(CAT, "m", CAT["models"]["m"], "model"), "m1" * 20)
        self.assertEqual(localize._pin(CAT, "m", CAT["models"]["m"], "model"), "m1" * 20)


class BrowseSafeRevision(unittest.TestCase):
    def test_main_resolves_to_a_commit_and_offline_keeps_the_name(self):
        self.assertEqual(bsp_corpus.DEFAULT_REVISION, "main")
        with mock.patch("browsesafe_pp.dataset._resolve_revision", return_value="ab" * 20) as r:
            self.assertEqual(bsp_corpus.resolve_revision("main"), "ab" * 20)
            self.assertEqual(r.call_args.args[1:], ("main", None, False))
        with mock.patch("browsesafe_pp.dataset._resolve_revision", side_effect=OSError("offline")):
            self.assertEqual(bsp_corpus.resolve_revision("main"), "main")


if __name__ == "__main__":
    unittest.main()
