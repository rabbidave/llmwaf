"""Observe-queue incidents are RATS evidence: each one is a signed OCSF Application Error [6008] on the
safeagents-observe record_integrity chain, and none carries request content."""
import json
import os
import tempfile
import unittest
from unittest import mock

import sla_verify
from test_observe_eventual import _sealer
from test_ocsf_rats import HAVE_CRYPTO, _em

import observe_queue
import ocsf_emit

SECRET = "SECRET-PLAINTEXT"


class QueueIncidents(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qatt-")
        self.em = _em(self.tmp)
        self.journal = os.path.join(self.tmp, "observe_journal.jsonl")

    def queue(self, process, sealer, **kw):
        return observe_queue.ObserveQueue(self.journal, sealer, process, backoff_s=0.0,
                                          on_event=lambda k, f: ocsf_emit.queue_incident(self.em, k, f), **kw)

    def chain(self):
        path = os.path.join(self.tmp, "ocsf", "safeagents-observe.jsonl")
        return [json.loads(line) for line in open(path, encoding="utf-8")]

    def test_every_incident_is_a_signed_linked_6008_without_content(self):
        sealer = _sealer()
        q1 = self.queue(lambda j: "allow", sealer, autostart=False)       # never runs: a crash with a backlog
        q1.enqueue({"content_hash_pre": "h-replay", "raw_input": SECRET})

        def boom(job):
            raise RuntimeError(SECRET)                                    # the message must not reach the evidence
        with mock.patch("observe_queue._replace", side_effect=PermissionError(5, "Access is denied")), \
                mock.patch("observe_queue._retry_sleep"):
            q2 = self.queue(boom, sealer, max_attempts=2)
        self.assertTrue(q2.wait_idle(5))
        events = self.chain()
        kinds = [e["unmapped"]["observe_queue"]["kind"] for e in events]
        self.assertEqual(kinds, ["compaction_skipped", "replayed", "process_error", "process_error", "gave_up"])
        self.assertNotIn(SECRET, json.dumps(events))
        for i, e in enumerate(events):
            self.assertEqual((e["class_uid"], e["activity_id"], e["type_uid"]), (6008, 1, 600801))
            self.assertEqual(e["attestation_list"][0]["fingerprint"]["value"], ocsf_emit.fingerprint(e))
            if i:
                self.assertEqual(e["attestation_list"][0]["prev_event"]["uid"], events[i - 1]["metadata"]["uid"])
        gave_up = events[-1]
        self.assertEqual((gave_up["severity_id"], gave_up["metadata"]["correlation_uid"]), (4, "h-replay"))
        if HAVE_CRYPTO:
            certs = sla_verify._certs(os.path.join(self.tmp, "ocsf", "keys"))
            for e in events:
                self.assertIsNone(sla_verify._sig_ok(e, e["attestation_list"][0]["signatures"][0], certs))

    def test_an_unreadable_journal_entry_is_evidence(self):
        q1 = self.queue(lambda j: "allow", _sealer(), autostart=False)
        q1.enqueue({"content_hash_pre": "h-x", "raw_input": SECRET})
        q2 = self.queue(lambda j: self.fail("judged garbage"), _sealer())  # a different key: cannot unseal
        self.assertTrue(q2.wait_idle(5))
        e = next(e for e in self.chain() if e["unmapped"]["observe_queue"]["kind"] == "journal_unreadable")
        self.assertEqual((e["severity_id"], e["metadata"]["correlation_uid"]), (4, "h-x"))

    def test_a_failing_reporter_never_stops_the_queue(self):
        def broken(kind, fields):
            raise OSError("disk full")
        q = observe_queue.ObserveQueue(self.journal, _sealer(), lambda j: 1 / 0, backoff_s=0.0, max_attempts=1,
                                       on_event=broken)
        q.enqueue({"content_hash_pre": "h"})
        self.assertTrue(q.wait_idle(5))
        self.assertEqual(q.stats()["counters"]["incident_report_errors"], 2)   # process_error + gave_up


if __name__ == "__main__":
    unittest.main()
