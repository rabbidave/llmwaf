# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""observe_queue.py - the durable, eventually consistent judge queue behind observe posture.

The contract observe makes: every forwarded request is judged, LATER. Forwarding first is a deliberate
trade (agents never wait on the guardian), and it is only honest if "later" actually happens.

The first implementation broke that contract: one judge at a time behind a non-blocking semaphore, so
any request that arrived while the guardian was busy was counted as `observe_judge_skipped_busy` and
NEVER judged. Under exactly the load where injection matters (an agent looping over fetched pages),
most traffic went uninspected. A process restart lost whatever was in flight, too.

This queue replaces it:
  * write-ahead journal: a job is appended (sealed with the attachment key, AES-256-GCM when
    `cryptography` is present) BEFORE it is acknowledged, and a `done` record is appended after its
    verdict is stored. On start the journal is replayed, so a crash/reboot/GPU reset loses nothing:
    pending jobs are judged when the proxy comes back.
  * one worker, FIFO: the guardian still shares the GPU with the agents, so judging stays serial; the
    backlog grows instead of work being dropped. Depth, oldest age and verdict lag are reported.
  * judge outages are retried, not finalized: if the judge is unreachable/degraded the job goes back
    to the head of the queue with exponential backoff (cap 5 min), up to max_attempts; only then is a
    degraded verdict recorded (as today: flag, never silent allow).
  * bounded memory: at most `max_memory` jobs are held in RAM; the rest wait in the journal and are
    paged in as the queue drains.
If no sealing key is available the journal is disabled and the queue says so (`durable: false`) --
plaintext agent traffic is never written to disk to buy durability.
"""
from __future__ import annotations

import base64
import collections
import json
import os
import statistics
import threading
import time
import uuid
from typing import Any, Callable, Dict, Optional

RETRY = "retry"
_replace = os.replace          # the journal-compaction rename (a seam: tests make it fail without touching os)
_retry_sleep = time.sleep


class ObserveQueue:
    def __init__(self, journal_path: Optional[str], sealer, process: Callable[[Dict[str, Any]], Any], *,
                 max_memory: int = 2000, max_attempts: int = 8, backoff_s: float = 2.0, backoff_cap_s: float = 300.0,
                 autostart: bool = True, on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None):
        """on_event(kind, fields) is called, outside the queue's locks, for every incident that bears on whether
        each request got its verdict: process_error, gave_up, journal_write_error, dropped_no_journal,
        journal_unreadable, compaction_skipped, replayed. The proxy turns them into signed OCSF Application
        Error events, so the queue's failures are evidence, not just counters. Fields never carry job content."""
        self.on_event = on_event
        self.journal_path = journal_path if (journal_path and sealer is not None) else None
        self.sealer = sealer
        self.process = process
        self.max_memory = max(1, int(max_memory))
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_s, self.backoff_cap_s = float(backoff_s), float(backoff_cap_s)
        self._mem: "collections.deque[Dict[str, Any]]" = collections.deque()
        self._journal_only: "collections.OrderedDict[str, float]" = collections.OrderedDict()  # id -> enqueued
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._jlock = threading.Lock()
        self._inflight: Optional[Dict[str, Any]] = None
        self._lags = collections.deque(maxlen=1000)
        self.counters = collections.Counter()
        self._stop = False
        self._idle = threading.Event()
        self._idle.set()
        if self.journal_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.journal_path)), exist_ok=True)
            self._replay()
        self._thread = threading.Thread(target=self._run, name="observe-judge", daemon=True)
        if autostart:
            self._thread.start()

    # ------------------------------------------------------------------------------ journal
    def _seal(self, job_id: str, job: Dict[str, Any]) -> str:
        blob = self.sealer.seal(json.dumps(job, ensure_ascii=False).encode("utf-8"), aad=job_id.encode())
        return base64.b64encode(blob).decode("ascii")

    def _open(self, job_id: str, b64: str) -> Dict[str, Any]:
        return json.loads(self.sealer.open(base64.b64decode(b64), aad=job_id.encode()).decode("utf-8"))

    def _jappend(self, rec: Dict[str, Any]) -> None:
        if not self.journal_path:
            return
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._jlock:
            with open(self.journal_path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def _scan_journal(self):
        """Ordered pending adds: [(id, rec)] with no matching done."""
        adds: "collections.OrderedDict[str, Dict[str, Any]]" = collections.OrderedDict()
        try:
            with open(self.journal_path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        self.counters["journal_torn_lines"] += 1   # a crash mid-write: skip, never guess
                        continue
                    if r.get("op") == "add":
                        adds[r["id"]] = r
                    elif r.get("op") == "done":
                        adds.pop(r.get("id"), None)
        except FileNotFoundError:
            pass
        return list(adds.items())

    def _replay(self) -> None:
        pending = self._scan_journal()
        # Compact: rewrite with only the pending adds (atomic replace), so the journal stays small.
        tmp = self.journal_path + ".tmp"
        with self._jlock:
            with open(tmp, "w", encoding="utf-8") as fh:
                for _, rec in pending:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            # Windows refuses the rename while anything holds the journal open (a stopping worker's last
            # append, an AV or indexer scan of a fresh file). Compaction is only an optimization: retry
            # briefly, then keep the uncompacted journal, which replays the same pending set.
            for attempt in range(10):
                try:
                    _replace(tmp, self.journal_path)
                    break
                except PermissionError:
                    _retry_sleep(0.05 * (attempt + 1))
            else:
                self.counters["compaction_skipped"] += 1
                self._incident("compaction_skipped", error="PermissionError", pending=len(pending))
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        loaded = 0
        for job_id, rec in pending:
            if len(self._mem) < self.max_memory:
                try:
                    job = self._open(job_id, rec["blob"])
                except Exception as exc:  # noqa: BLE001 - wrong key / tampered: report, never judge garbage
                    self.counters["journal_unreadable"] += 1
                    self._incident("journal_unreadable", job_id=job_id, hash=rec.get("hash"), error=type(exc).__name__)
                    self._jappend({"op": "done", "id": job_id, "result": "unreadable"})
                    continue
                job["_id"], job["_attempts"] = job_id, 0
                self._mem.append(job)
                loaded += 1
            else:
                self._journal_only[job_id] = float(rec.get("t") or time.time())
        self.counters["replayed"] += len(pending)
        if pending:
            self._incident("replayed", count=len(pending), loaded=loaded)
        if pending:
            self._idle.clear()

    def _page_in(self) -> None:
        """Move journal-only jobs into memory as room frees up (caller holds self._lock)."""
        if not self._journal_only or not self.journal_path:
            return
        want = self.max_memory - len(self._mem)
        if want <= 0:
            return
        ids = list(self._journal_only.keys())[:want]
        recs = {i: r for i, r in self._scan_journal() if i in set(ids)}
        for i in ids:
            self._journal_only.pop(i, None)
            r = recs.get(i)
            if not r:
                continue
            try:
                job = self._open(i, r["blob"])
            except Exception:  # noqa: BLE001
                self.counters["journal_unreadable"] += 1
                continue
            job["_id"], job["_attempts"] = i, 0
            self._mem.append(job)

    # --------------------------------------------------------------------------------- API
    def _incident(self, kind: str, **fields: Any) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(kind, {k: v for k, v in fields.items() if v is not None})
        except Exception:  # noqa: BLE001 - reporting an incident must never become one
            self.counters["incident_report_errors"] += 1

    def enqueue(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Accept a job. Returns {"id", "durable", "position"}. Never blocks on the judge."""
        job = dict(job)
        job.setdefault("t_enqueued", time.time())
        job_id = uuid.uuid4().hex
        durable = False
        if self.journal_path and not job.get("no_journal"):
            try:
                self._jappend({"op": "add", "id": job_id, "t": job["t_enqueued"],
                               "hash": job.get("content_hash_pre"), "blob": self._seal(job_id, job)})
                durable = True
            except Exception as exc:  # noqa: BLE001 - disk/seal failure: keep the job in RAM, say so
                self.counters["journal_write_errors"] += 1
                self._incident("journal_write_error", hash=job.get("content_hash_pre"), error=type(exc).__name__)
        with self._cv:
            self.counters["enqueued"] += 1
            if len(self._mem) < self.max_memory or not durable:
                if not durable and len(self._mem) >= self.max_memory:
                    # Non-durable AND over the memory bound: the only case a job can be lost. Loud.
                    self.counters["dropped_no_journal"] += 1
                    dropped = True
                else:
                    dropped = False
                    job["_id"], job["_attempts"] = job_id, 0
                    self._mem.append(job)
            else:
                dropped = False
                self._journal_only[job_id] = job["t_enqueued"]
            if not dropped:
                self._idle.clear()
                pos = len(self._mem) + len(self._journal_only)
                self._cv.notify()
        if dropped:
            self._incident("dropped_no_journal", hash=job.get("content_hash_pre"), max_memory=self.max_memory)
            return {"id": job_id, "durable": False, "position": None, "dropped": True}
        return {"id": job_id, "durable": durable, "position": pos}

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._mem and not self._journal_only and not self._stop:
                    self._idle.set()
                    self._cv.wait()
                if self._stop:
                    return
                if not self._mem:
                    self._page_in()
                    if not self._mem:
                        self._journal_only.clear()       # nothing readable left
                        continue
                job = self._mem.popleft()
                self._inflight = job
            job["_attempts"] += 1
            try:
                result = self.process(job)
            except Exception as exc:  # noqa: BLE001 - a processor bug must not kill the worker
                self.counters["process_errors"] += 1
                self._incident("process_error", job_id=job["_id"], hash=job.get("content_hash_pre"),
                               attempt=job["_attempts"], error=type(exc).__name__)
                result = RETRY                   # at the attempt limit this becomes gave_up below, like any retry
            if result == RETRY and job["_attempts"] < self.max_attempts:
                self.counters["retries"] += 1
                delay = min(self.backoff_cap_s, self.backoff_s * (2 ** (job["_attempts"] - 1)))
                with self._cv:
                    self._mem.appendleft(job)          # head of line: FIFO order is the contract
                    self._inflight = None
                    self._cv.wait(timeout=delay)
                continue
            if result == RETRY:
                self.counters["gave_up"] += 1
                self._incident("gave_up", job_id=job["_id"], hash=job.get("content_hash_pre"), attempts=job["_attempts"])
            self._jappend({"op": "done", "id": job["_id"], "t": time.time()})
            with self._cv:
                self._inflight = None
                self.counters["judged"] += 1
                self._lags.append(time.time() - float(job.get("t_enqueued") or time.time()))

    def wait_idle(self, timeout: Optional[float] = None) -> bool:
        """For tests/benchmarks: block until nothing is queued or in flight."""
        deadline = None if timeout is None else time.time() + timeout
        while True:
            with self._lock:
                busy = bool(self._mem or self._journal_only or self._inflight)
            if not busy:
                return True
            if deadline is not None and time.time() >= deadline:
                return False
            time.sleep(0.05)

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            ages = [time.time() - float(j.get("t_enqueued") or time.time()) for j in self._mem]
            ages += [time.time() - t for t in self._journal_only.values()]
            lags = sorted(self._lags)
            inflight = self._inflight
        out = {"durable": bool(self.journal_path), "pending": len(ages) + (1 if inflight else 0),
               "in_memory": len(ages) - len(self._journal_only), "journal_only": len(self._journal_only),
               "oldest_pending_s": round(max(ages), 1) if ages else 0.0,
               "inflight_attempts": inflight.get("_attempts") if inflight else None,
               "counters": dict(self.counters)}
        if lags:
            out["verdict_lag_s"] = {"p50": round(statistics.median(lags), 2),
                                    "p95": round(lags[min(len(lags) - 1, int(0.95 * len(lags)))], 2),
                                    "max": round(lags[-1], 2), "n": len(lags)}
        return out
