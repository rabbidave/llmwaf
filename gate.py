# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""gate.py - one inference request in flight, machine-wide: the proxy, its judges and every test suite.

Bursts are fine; what hurts the UI is the GPU kept saturated by a full queue. So every POST to an inference
route (chat/completions, completions, responses, embeddings, /v1/systemone, messages) -- decision endpoint
and LM endpoint alike -- takes the one slot (gate.max_inflight, default 1), across processes. Everything
else waits in a queue ordered by priority, then arrival:

  interactive   the proxy forwarding an agent's request and judging it inline
  live          out-of-band judging of live traffic (observe posture)
  suite         scoring runs, challenges, tests -- the default for anything that does not say

A client can lower its own priority (X-Llmwaf-Priority: suite), never raise it.

Mechanics. In a process, waiters form a priority heap; only its head competes across processes, through one
ticket file per process in <dir>/tickets (name = priority, arrival, pid; stale tickets of dead processes
are removed). The head of all tickets takes a slot lock file (<dir>/slot0.lock ...; the OS drops the lock
if the holder dies). The response body is read inside the slot, so the slot covers the whole computation.

Admission (DDoS): the proxy admits a request before doing any work for it, and refuses it with GateFull
(429 + Retry-After) once gate.max_queue requests are admitted in this process, or max_queue_per_key with the
same ban key, or max_queue_per_host from the same (non-exempt) host, whatever priority it asked for. An
admitted request is never shed half-way: its inference calls wait for the slot. Suites and out-of-band
judging do not pass admission; they wait. Every event -- shed, queued, started, done (with wait and run ms) -- is recorded against the
request's ban key (banlist.py), and a host shed often enough becomes a flood ban.
"""
from __future__ import annotations

import contextlib
import contextvars
import heapq
import io
import itertools
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional

PRIO = {"interactive": 0, "live": 1, "suite": 2}
NAMES = {v: k for k, v in PRIO.items()}
DEFAULTS = {
    "enabled": True,
    "max_inflight": 1,
    "max_queue": 32,
    "max_queue_per_key": 2,
    "max_queue_per_host": 8,
    "max_connections": 64,            # proxy: concurrent connections; beyond, 429 before a thread is spent
    "retry_after_s": 2,
    "poll_s": 0.02,
    "stale_s": 5,                      # owners touch their ticket every second
    "dir": None,                      # default: LLMWAF_GATE_DIR, else ~/.llmwaf/gate (per user, every home)
    "default_priority": "suite",
}
ROUTES = ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/v1/responses", "/v1/embeddings",
          "/api/v1/chat", "/v1/systemone", "/v1/messages", "/api/v0/chat/completions", "/api/v0/completions")

_ctx: "contextvars.ContextVar[Dict[str, Any]]" = contextvars.ContextVar("llmwaf_gate", default={})


class GateFull(Exception):
    def __init__(self, why: str, retry_after: float):
        super().__init__(why)
        self.why, self.retry_after = why, retry_after


# ---------------------------------------------------------------------------------- context
@contextlib.contextmanager
def context(**kw):
    """Tag the inference calls made in this block: priority, key (banlist.BanKey), kind."""
    cur = dict(_ctx.get())
    if "priority" in kw and kw["priority"] is not None and cur.get("priority") is not None:
        kw["priority"] = max(kw["priority"], cur["priority"], key=lambda p: PRIO.get(p, 2))   # only ever lower
    cur.update({k: v for k, v in kw.items() if v is not None})
    tok = _ctx.set(cur)
    try:
        yield cur
    finally:
        _ctx.reset(tok)


def carry(fn: Callable, **over) -> Callable:
    """fn, to run in another thread with this thread's gate context (plus overrides)."""
    ctx = contextvars.copy_context()

    def run(*a, **k):
        def inner():
            with context(**over):
                return fn(*a, **k)
        return ctx.run(inner)
    return run


def current() -> Dict[str, Any]:
    return dict(_ctx.get())


# ---------------------------------------------------------------------------------- processes
def _alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _try_lock(path: str):
    fh = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError:
        fh.close()
        return None


def _unlock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


class _Waiter:
    __slots__ = ("prio", "seq", "t0", "key", "host", "kind")

    def __init__(self, prio, seq, key, kind):
        self.prio, self.seq, self.t0, self.key, self.kind = prio, seq, time.time(), key, kind
        p = getattr(key, "primary", None)
        self.host = p.hash if p is not None and not p.exempt else None

    def __lt__(self, o):
        return (self.prio, self.seq) < (o.prio, o.seq)


class Gate:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None, recorder=None):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.dir = os.path.abspath(os.path.expanduser(
            os.environ.get("LLMWAF_GATE_DIR") or self.cfg.get("dir") or os.path.join("~", ".llmwaf", "gate")))
        self.tdir = os.path.join(self.dir, "tickets")
        os.makedirs(self.tdir, exist_ok=True)
        self.n = max(1, int(self.cfg["max_inflight"]))
        self.recorder = recorder
        self.cv = threading.Condition()
        self.heap: list = []
        self.running = 0
        self.seq = itertools.count()
        self.tls = threading.local()
        self.ticket: Optional[str] = None
        self.ticket_for = None
        self.ticket_touch = 0.0
        self.counters: Dict[str, int] = {"admitted": 0, "queued": 0, "started": 0, "done": 0, "shed": 0,
                                         "max_waiting": 0, "max_admitted": 0}
        self.adm_total = 0
        self.adm_key: Dict[str, int] = {}
        self.adm_host: Dict[str, int] = {}

    # ----------------------------------------------------------------------- records
    def _record(self, key, event, prio, wait_ms=None, run_ms=None, kind=""):
        rec = self.recorder
        if rec is None:
            return
        try:
            rec.record_event(key, event, NAMES.get(prio, str(prio)), wait_ms, run_ms, kind)
            if event == "shed":
                rec.record_shed(key)
        except Exception:  # noqa: BLE001 - recording must never break inference
            pass

    # ----------------------------------------------------------------------- tickets
    def _put_ticket(self, w: _Waiter) -> str:
        if self.ticket_for is not w:
            self._drop_ticket()
            name = "%d-%020d-%d.t" % (w.prio, int(w.t0 * 1e9), os.getpid())
            path = os.path.join(self.tdir, name)
            with open(path, "w") as fh:
                fh.write(json.dumps({"pid": os.getpid(), "kind": w.kind}))
            self.ticket, self.ticket_for, self.ticket_touch = path, w, time.time()
        elif time.time() - self.ticket_touch > 1.0:
            try:
                os.utime(self.ticket)
            except FileNotFoundError:            # swept as stale by someone: put it back
                self.ticket_for = None
                return self._put_ticket(w)
            self.ticket_touch = time.time()
        return os.path.basename(self.ticket)

    def _drop_ticket(self):
        if self.ticket:
            try:
                os.remove(self.ticket)
            except FileNotFoundError:
                pass
        self.ticket = self.ticket_for = None

    def _head(self) -> Optional[str]:
        now, stale = time.time(), float(self.cfg["stale_s"])
        live = []
        for name in os.listdir(self.tdir):
            if not name.endswith(".t"):
                continue
            try:
                pid = int(name[:-2].rsplit("-", 1)[1])
                age = now - os.path.getmtime(os.path.join(self.tdir, name))
            except (ValueError, IndexError, FileNotFoundError):
                continue
            if pid != os.getpid() and (age > stale or not _alive(pid)):
                try:
                    os.remove(os.path.join(self.tdir, name))
                except OSError:
                    pass
                continue
            live.append(name)
        return min(live) if live else None

    # ----------------------------------------------------------------------- the slot
    @contextlib.contextmanager
    def slot(self, priority: Optional[str] = None, key=None, kind: str = ""):
        if not self.cfg.get("enabled") or getattr(self.tls, "depth", 0):
            self.tls.depth = getattr(self.tls, "depth", 0) + 1
            try:
                yield
            finally:
                self.tls.depth -= 1
            return
        ctx = _ctx.get()
        pname = priority or ctx.get("priority") or self.cfg["default_priority"]
        prio = PRIO.get(pname, 2)
        key = key if key is not None else ctx.get("key")
        kind = kind or ctx.get("kind") or ""
        w = _Waiter(prio, next(self.seq), key, kind)
        with self.cv:
            heapq.heappush(self.heap, w)
            self.counters["queued"] += 1
            self.counters["max_waiting"] = max(self.counters["max_waiting"], len(self.heap))
        self._record(key, "queued", prio, kind=kind)
        lock = None
        try:
            while lock is None:
                with self.cv:
                    while not (self.heap[0] is w and self.running < self.n):
                        if self.ticket_for is not None and self.ticket_for is not self.heap[0]:
                            self._drop_ticket()      # a more urgent local waiter took over the head
                        self.cv.wait(0.5)
                    mine = self._put_ticket(w)
                if self._head() == mine:
                    for i in range(self.n):
                        lock = _try_lock(os.path.join(self.dir, "slot%d.lock" % i))
                        if lock:
                            break
                if lock is None:
                    time.sleep(float(self.cfg["poll_s"]))
            with self.cv:
                # remove THIS waiter: a more urgent one may have become heap[0] since we checked
                self.heap.remove(w)
                heapq.heapify(self.heap)
                self.running += 1
                self._drop_ticket()
                self.counters["started"] += 1
                self.cv.notify_all()
        except BaseException:
            with self.cv:
                if w in self.heap:
                    self.heap.remove(w)
                    heapq.heapify(self.heap)
                if self.ticket_for is w:
                    self._drop_ticket()
                self.cv.notify_all()
            raise
        t1 = time.time()
        wait_ms = (t1 - w.t0) * 1000
        self._record(key, "started", prio, wait_ms=wait_ms, kind=kind)
        self.tls.depth = 1
        try:
            yield
        finally:
            self.tls.depth = 0
            _unlock(lock)
            with self.cv:
                self.running -= 1
                self.counters["done"] += 1
                self.cv.notify_all()
            self._record(key, "done", prio, wait_ms=wait_ms, run_ms=(time.time() - t1) * 1000, kind=kind)

    @contextlib.contextmanager
    def admit(self, key=None, priority: str = "interactive", kind: str = ""):
        """Admission for one proxied request: refuse it (GateFull) before any work if this process already
        holds max_queue requests, max_queue_per_key with its key, or max_queue_per_host from its host."""
        prio = PRIO.get(priority, 0)
        p = getattr(key, "primary", None)
        host = p.hash if p is not None and not p.exempt else None
        params = getattr(key, "params", None)
        if not self.cfg.get("enabled"):
            yield
            return
        with self.cv:
            why = None
            if self.adm_total >= int(self.cfg["max_queue"]):
                why = "queue full (%d requests admitted)" % self.adm_total
            elif params and self.adm_key.get(params, 0) >= int(self.cfg["max_queue_per_key"]):
                why = "this request is already queued %d times" % self.adm_key[params]
            elif host and self.adm_host.get(host, 0) >= int(self.cfg["max_queue_per_host"]):
                why = "%d requests from this host already queued" % self.adm_host[host]
            if why:
                self.counters["shed"] += 1
                backlog = self.adm_total
            else:
                self.adm_total += 1
                self.counters["admitted"] += 1
                self.counters["max_admitted"] = max(self.counters["max_admitted"], self.adm_total)
                if params:
                    self.adm_key[params] = self.adm_key.get(params, 0) + 1
                if host:
                    self.adm_host[host] = self.adm_host.get(host, 0) + 1
        if why:
            self._record(key, "shed", prio, kind=kind)
            raise GateFull(why, float(self.cfg["retry_after_s"]) * (1 + backlog))
        try:
            yield
        finally:
            with self.cv:
                self.adm_total -= 1
                for d, k in ((self.adm_key, params), (self.adm_host, host)):
                    if k:
                        d[k] -= 1
                        if not d[k]:
                            del d[k]

    def status(self) -> Dict[str, Any]:
        with self.cv:
            waiting = {}
            for x in self.heap:
                waiting[NAMES[x.prio]] = waiting.get(NAMES[x.prio], 0) + 1
            return {"dir": self.dir, "max_inflight": self.n, "running_here": self.running, "waiting_here": waiting,
                    "admitted_here": self.adm_total,
                    "tickets": len([n for n in os.listdir(self.tdir) if n.endswith(".t")]), **self.counters}


# ---------------------------------------------------------------------------------- process gate
_GATE: Optional[Gate] = None
_GLOCK = threading.Lock()


def configure(schema_cfg: Optional[Dict[str, Any]] = None, recorder=None) -> Gate:
    """(Re)build this process's gate from a config's `gate` section; recorder: a banlist.BanStore."""
    global _GATE
    with _GLOCK:
        _GATE = Gate((schema_cfg or {}).get("gate"), recorder)
        return _GATE


def get() -> Gate:
    global _GATE
    if _GATE is None:
        with _GLOCK:
            if _GATE is None:
                rec = None
                try:
                    import banlist
                    rec = banlist.store(None)
                except Exception:  # noqa: BLE001
                    rec = None
                _GATE = Gate(None, rec)
    return _GATE


def slot(**kw):
    return get().slot(**kw)


def admit(**kw):
    return get().admit(**kw)


# ---------------------------------------------------------------------------------- urlopen
def _path(url: str) -> str:
    return urllib.parse.urlsplit(url).path.rstrip("/")


def is_inference(req, data=None) -> bool:
    if isinstance(req, urllib.request.Request):
        method, url = req.get_method(), req.full_url
    else:
        method, url = ("POST" if data is not None else "GET"), str(req)
    return method == "POST" and _path(url).endswith(ROUTES)


class _Read:
    """A response read to the end inside the slot; behaves like what urlopen returns."""

    def __init__(self, resp):
        self.status = getattr(resp, "status", None) or getattr(resp, "code", None) or (
            resp.getcode() if hasattr(resp, "getcode") else 200)
        self.reason = getattr(resp, "reason", "")
        self.headers = getattr(resp, "headers", None) or {}
        self.url = resp.geturl() if hasattr(resp, "geturl") else getattr(resp, "url", None)
        self._b = io.BytesIO(resp.read())

    def read(self, n=-1):
        return self._b.read(n)

    def readline(self, *a):
        return self._b.readline(*a)

    def __iter__(self):
        return iter(self._b)

    def getcode(self):
        return self.status

    def geturl(self):
        return self.url

    def info(self):
        return self.headers

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def urlopen(req, data=None, timeout=None, **kw):
    """urllib.request.urlopen, through the gate when it is an inference POST."""
    args = {"data": data} if data is not None else {}
    if timeout is not None:
        args["timeout"] = timeout
    args.update(kw)
    if not is_inference(req, data):
        return urllib.request.urlopen(req, **args)
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    with slot(kind=_path(url)):
        with urllib.request.urlopen(req, **args) as resp:
            return _Read(resp)
