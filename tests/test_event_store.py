# SPDX-License-Identifier: Apache-2.0
"""Offline tests for event_store.py (no network, no models).

Stdlib unittest, matching the rest of this suite -- see requirements.txt ("Tests are stdlib unittest
too"). A test module that dies on ImportError silently removes coverage from the security layer it
is supposed to protect, which is exactly how this one regressed once already.

Run: python -m unittest tests.test_event_store
  with zvec exercised: uv run --no-project --with zvec python -m unittest tests.test_event_store
The zvec-dependent cases skip cleanly when zvec is not importable; the store must work without it.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import event_store  # noqa: E402

try:                                                   # optional dependency: coverage only
    import zvec as _zvec                               # noqa: F401
    HAS_ZVEC = True
except Exception:                                      # ImportError, native-load failure, ...
    HAS_ZVEC = False


class EventStoreTestCase(unittest.TestCase):
    """Provides a fresh store directory per test (pytest's tmp_path equivalent)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="safeagents-store-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, name):
        """A distinct store directory, so a second EventStore never reopens an open collection."""
        return os.path.join(self.tmp, name)

    def make_store(self, name="store", config=None):
        return event_store.EventStore(self.path(name), config)

    @property
    def store(self):
        """The fixture store: window_s=300, max_inflight=2 (created lazily, once per test)."""
        if getattr(self, "_fixture", None) is None:
            self._fixture = self.make_store("store", {"window_s": 300, "max_inflight": 2})
        return self._fixture


class TestDigest(EventStoreTestCase):
    def test_digest_is_stable_and_hex(self):
        h1 = event_store.content_digest("hello")
        self.assertEqual(h1, event_store.content_digest("hello"))
        self.assertEqual(len(h1), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in h1))


class TestLifecycle(EventStoreTestCase):
    def test_begin_assigns_uuid_and_processing_state(self):
        store = self.store
        rec = store.begin("hash-a", "chat_openai")
        self.assertEqual(rec["state"], event_store.STATE_PROCESSING)
        self.assertEqual(len(rec["event_uuid"]), 36)               # RATS-style per-event UUID
        got = store.lookup("hash-a")
        self.assertTrue(got)
        self.assertEqual(got["event_uuid"], rec["event_uuid"])

    def test_lookup_miss_returns_none(self):
        self.assertIsNone(self.store.lookup("nope"))

    def test_complete_moves_to_ready_and_records_evidence(self):
        store = self.store
        store.begin("hash-b", "chat_paypal_mcp")
        out = store.complete("hash-b", "allow", {"judge_model": "clef-flash", "pre_decision": "allow"})
        self.assertEqual(out["state"], event_store.STATE_READY)
        self.assertEqual(out["disposition"], "allow")
        self.assertEqual(out["evidence"]["judge_model"], "clef-flash")

    def test_block_disposition_bans_the_hash(self):
        store = self.store
        store.begin("hash-c", "chat_openai")
        store.complete("hash-c", "block", {"pre_decision": "block"})
        banned = store.is_banned("hash-c")
        self.assertTrue(banned)
        self.assertEqual(banned["disposition"], "block")

    def test_allow_disposition_does_not_ban(self):
        store = self.store
        store.begin("hash-d", "chat_openai")
        store.complete("hash-d", "flag", {})
        self.assertIsNone(store.is_banned("hash-d"))

    def test_append_log_is_jsonl_and_parseable(self):
        store = self.store
        store.begin("hash-f", "chat_openai")
        store.complete("hash-f", "allow", {})
        with open(store.log_path, "r", encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh if x.strip()]
        self.assertEqual(len(lines), 2)                            # begin + complete appended
        self.assertEqual(lines[-1]["state"], event_store.STATE_READY)

    def test_stats_shape(self):
        store = self.store
        store.begin("hash-i", "chat_openai")
        st = store.stats()
        for key in ("events", "states", "banned_hashes", "zvec", "degraded", "counters"):
            self.assertIn(key, st)
        self.assertEqual(st["events"], 1)


class TestDurability(EventStoreTestCase):
    def test_store_rehydrates_from_append_log(self):
        path = self.path("rehydrate")
        s1 = event_store.EventStore(path, {})
        r = s1.begin("hash-e", "chat_openai")
        s1.complete("hash-e", "block", {"why": "injection"})
        del s1

        s2 = event_store.EventStore(path, {})                      # fresh process simulation
        got = s2.lookup("hash-e")
        self.assertTrue(got)
        self.assertEqual(got["state"], event_store.STATE_READY)
        self.assertEqual(got["event_uuid"], r["event_uuid"])       # identity survives restart
        self.assertIsNotNone(s2.is_banned("hash-e"))               # ban list rebuilt from the log

    def test_corrupt_tail_line_does_not_break_rehydration(self):
        path = self.path("torn")
        s1 = event_store.EventStore(path, {})
        s1.begin("hash-j", "chat_openai")
        with open(s1.log_path, "a", encoding="utf-8") as fh:
            fh.write("{ this line is torn because the process died mid-write\n")
        s2 = event_store.EventStore(path, {})                      # must not raise
        self.assertIsNotNone(s2.lookup("hash-j"))


class TestPruningAndBackpressure(EventStoreTestCase):
    def test_prune_expires_stale_processing(self):
        store = self.store
        store.window_s = 0.05
        store.begin("hash-g", "chat_openai")
        time.sleep(0.08)
        self.assertEqual(store.prune(), 1)
        self.assertEqual(store.lookup("hash-g")["state"], "expired")

    def test_ready_events_are_not_pruned(self):
        store = self.store
        store.window_s = 0.05
        store.begin("hash-h", "chat_openai")
        store.complete("hash-h", "allow", {})
        time.sleep(0.08)
        self.assertEqual(store.prune(), 0)
        self.assertEqual(store.lookup("hash-h")["state"], event_store.STATE_READY)

    def test_max_inflight_is_reported_not_silently_dropped(self):
        store = self.store
        store.max_inflight = 2
        store.begin("h1", "p")
        store.begin("h2", "p")
        third = store.begin("h3", "p")
        self.assertIs(third["overloaded"], True)                   # backpressure is a fact, not a drop


@unittest.skipUnless(HAS_ZVEC, "zvec not importable; the store must (and does) work without it")
class TestZvec(EventStoreTestCase):
    def test_zvec_roundtrip_when_available(self):
        st = self.make_store("sz", {"embed_dim": 8})
        self.assertIsNotNone(st.coll, f"zvec collection failed: {st.degraded}")
        rec = st.begin("hash-k", "chat_openai")
        st.complete("hash-k", "allow", {}, embedding=[0.1] * 8)
        matches = st.near_matches([0.1] * 8, topk=3)
        self.assertEqual(len(matches), 1)
        # near_matches normalizes zvec's Doc rows into plain dicts so callers can serialize them.
        self.assertIsInstance(matches[0], dict)
        self.assertEqual(matches[0]["id"], rec["event_uuid"])
        # Scalar fields ride along, so a near-match is actionable: which bytes, which disposition.
        self.assertEqual(matches[0]["fields"].get("content_hash"), "hash-k")
        self.assertEqual(matches[0]["fields"].get("disposition"), "allow")

    def test_zvec_vectors_survive_reopen(self):
        """Reopening uses zvec.open(); create_and_open on an existing dir raises, which silently lost
        every embedding on restart while bans survived via the JSONL log."""
        path = self.path("reopen")
        s1 = event_store.EventStore(path, {"embed_dim": 8})
        self.assertIsNotNone(s1.coll, f"first open failed: {s1.degraded}")
        rec = s1.begin("hash-m", "chat_openai")
        s1.complete("hash-m", "allow", {}, embedding=[0.3] * 8)
        del s1

        s2 = event_store.EventStore(path, {"embed_dim": 8})
        self.assertIsNotNone(s2.coll, f"reopen failed: {s2.degraded}")
        matches = s2.near_matches([0.3] * 8, topk=3)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["id"], rec["event_uuid"])


class TestVerdictPrimacy(EventStoreTestCase):
    """Async deep inspection governs; a later inline verdict cannot overwrite it. Transitions are
    nullifications (appended, never rewritten in place) because the prior threshold plus the subsequent
    attestation is itself a change of state."""

    def test_async_nullifies_a_prior_inline_verdict(self):
        st = self.make_store("prim1", {})
        st.begin("h", "chat_paypal_mcp")
        st.complete("h", "flag", {"source": "inline"})
        out = st.complete("h", "block", {"source": "async", "noul": 0.93}, authoritative=True)
        self.assertEqual(out["disposition"], "block")
        self.assertEqual(out["prior_disposition"], "flag")          # the nullified verdict is kept visible
        self.assertEqual(out["verdict_source"], "async")
        self.assertIn("nullified_at", out)
        self.assertEqual(st.stats()["counters"]["nullifications"], 1)

    def test_nullification_moves_the_ban_with_the_verdict(self):
        st = self.make_store("prim2", {})
        st.begin("h", "chat_paypal_mcp")
        st.complete("h", "block", {"source": "inline"})
        self.assertIsNotNone(st.is_banned("h"))                      # banned by the inline verdict
        st.complete("h", "flag", {"source": "async", "noul": 0.2}, authoritative=True)
        self.assertIsNone(st.is_banned("h"))                         # async governs, so the ban is lifted
        self.assertEqual(st.stats()["counters"]["unbans"], 1)

    def test_inline_cannot_overwrite_an_async_verdict(self):
        st = self.make_store("prim3", {})
        st.begin("h", "chat_paypal_mcp")
        st.complete("h", "block", {"source": "async"}, authoritative=True)
        out = st.complete("h", "allow", {"source": "inline"})       # inline dissents
        self.assertEqual(out["disposition"], "block")               # async holds primacy
        self.assertEqual(st.stats()["counters"]["verdict_conflicts"], 1)
        self.assertEqual(out["conflicting_verdicts"][0]["disposition"], "allow")   # dissent is recorded
        self.assertIsNotNone(st.is_banned("h"))                      # ban not silently walked back

    def test_transition_is_appended_not_rewritten(self):
        st = self.make_store("prim4", {})
        st.begin("h", "chat_paypal_mcp")
        st.complete("h", "flag", {"source": "inline"})
        st.complete("h", "block", {"source": "async"}, authoritative=True)
        with open(st.log_path, "r", encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh if x.strip()]
        self.assertEqual(len(lines), 3)                              # begin, flag, block -- one append each
        self.assertEqual([l["disposition"] for l in lines[1:]], ["flag", "block"])    # both survive
        self.assertNotIn("prior_disposition", lines[1])              # the inline record is untouched
        self.assertEqual(lines[-1]["prior_disposition"], "flag")     # the nullification cites what it voids

    def test_verdict_source_survives_restart(self):
        path = self.path("prim5")
        s1 = event_store.EventStore(path, {})
        s1.begin("h", "chat_paypal_mcp")
        s1.complete("h", "flag", {"source": "inline"})
        s1.complete("h", "block", {"source": "async"}, authoritative=True)
        del s1
        s2 = event_store.EventStore(path, {})
        got = s2.lookup("h")
        self.assertEqual(got["verdict_source"], "async")             # primacy survives the process
        self.assertEqual(got["disposition"], "block")

    def test_idempotent_restatement_is_not_a_nullification(self):
        st = self.make_store("prim6", {})
        st.begin("h", "chat_paypal_mcp")
        st.complete("h", "block", {"source": "async"}, authoritative=True)
        st.complete("h", "block", {"source": "async"}, authoritative=True)
        self.assertEqual(st.stats()["counters"]["nullifications"], 0)
        self.assertEqual(st.stats()["counters"]["bans"], 1)          # re-ban is not double-counted


class TestPinnedBans(EventStoreTestCase):
    """ban_on keys off a stochastic judge verdict; ban_hashes is the deterministic policy path."""

    def test_pinned_digest_bans_without_any_event_or_verdict(self):
        st = self.make_store("pin", {"ban_hashes": ["deadbeef"]})
        got = st.is_banned("deadbeef")                       # no begin(), no complete(), no model
        self.assertTrue(got)
        self.assertEqual(got["disposition"], "block")
        self.assertEqual(got["ban_source"], "pinned_hash")

    def test_pinning_is_case_insensitive_and_whitespace_tolerant(self):
        st = self.make_store("pin2", {"ban_hashes": ["  DEADBEEF "]})
        self.assertIsNotNone(st.is_banned("deadbeef"))
        self.assertIsNotNone(st.is_banned("DEADBEEF"))

    def test_empty_pin_list_preserves_existing_behaviour(self):
        store = self.store                                   # fixture config has no ban_hashes
        self.assertEqual(store.pinned_bans, set())
        store.begin("hash-n", "chat_openai")                 # a processing event is not a ban
        self.assertIsNone(store.is_banned("hash-n"))

    def test_non_pinned_hash_is_unaffected(self):
        st = self.make_store("pin3", {"ban_hashes": ["deadbeef"]})
        self.assertIsNone(st.is_banned("cafe0000"))

    def test_stats_reports_pin_count(self):
        st = self.make_store("pin4", {"ban_hashes": ["a", "b", "  "]})
        self.assertEqual(st.stats()["pinned_bans"], 2)       # blank entries are not pins


class TestDegradation(EventStoreTestCase):
    def test_store_survives_zvec_import_failure(self):
        """A filter that dies on ImportError protects nothing: no zvec must mean degraded, not dead."""
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *a, **kw):
            if name == "zvec":
                raise ImportError("simulated missing zvec")
            return real_import(name, *a, **kw)

        builtins.__import__ = fake_import                          # patch, restore in finally
        try:
            st = self.make_store("nozvec", {})
        finally:
            builtins.__import__ = real_import

        self.assertIsNone(st.coll)
        self.assertTrue(any("zvec" in d for d in st.degraded))
        rec = st.begin("hash-l", "chat_openai")                    # full lifecycle still works
        st.complete("hash-l", "block", {"pre_decision": "block"})
        self.assertIsNotNone(st.is_banned("hash-l"))
        self.assertEqual(st.near_matches([0.1] * 8), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
