# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""llmwaf.sink - chain llmwaf onto safeagents' native judge and validate or invalidate each decision.

    safeagents start http://127.0.0.1:8080 --sink llmwaf.sink:sink

huggingface/safeagents (ATIF-native: atif-scan findings, then one decision model) publishes every call it
does not pass (`blocked`, `flagged`, `suspicious`; docs/journal.md shape) to its sinks. Its delivery is best
effort by design: 16 pending per sink, a 250 ms callback deadline, "a failing callback ... is not retried",
and a process exit loses what is queued. This sink adds the part safeagents leaves out, the retry logic:

  * handle(entry) only journals: the observation is sealed (attachment key, AES-256-GCM) and fsync'ed to
    <home>/sink/journal.jsonl, then acknowledged. Nothing is judged on the callback thread.
  * one worker judges each observation with llmwaf's phase judges (wafchain: flash, then the 27B when flash
    is unsure; the deferred stage runs inline here, no amend window). A judge that gives no verdict
    (timeout, error, server down) is RETRIED with exponential backoff (LLMWAF_SINK_BACKOFF_S, default 2 s,
    doubling, capped at 300 s) up to LLMWAF_SINK_MAX_ATTEMPTS (default 8). Only then is the observation
    recorded as `unvalidated` -- never silently as agreeing.
  * the journal is replayed on start: a crash, reboot or GPU reset loses nothing.

Each outcome is one line in <home>/sink/validations.jsonl (no arguments or task text, which can hold
secrets; the sealed journal has them until judged):

    upstream blocked|flagged + llmwaf injection  -> validated
    upstream blocked|flagged + llmwaf benign     -> invalidated (safeagents blocked what llmwaf would pass)
    upstream suspicious      + llmwaf benign     -> validated
    upstream suspicious      + llmwaf injection  -> invalidated (it ran; llmwaf says it should not have):
                                                    urgent notification (log, desktop)

safeagents' judge can only add blocks and the call has already been decided when the sink sees it, so a
validation alone is evidence. Enforcement goes through safeagents' own block path, the atif-scan plugin:

    safeagents start http://127.0.0.1:8080 --sink llmwaf.sink:sink --plugin llmwaf.sink:checks

  * session: the plugin keys every request by its conversation root (sha256 of the first system and user
    turns, which every harness -- smolagents, transformers chat templates, Claude Code, OpenHands -- resends
    each turn) and remembers which session proposed which call. When a call that RAN is invalidated as an
    injection, that session is quarantined (<home>/sink/quarantine.jsonl, survives restarts): every later
    tool call from it gets a CRITICAL finding, so safeagents blocks it like any other. Nothing is
    framework-specific; the agent keeps talking but can no longer act.
  * also on an exfiltration ATTEMPT safeagents blocked (a dotenv_guard.* finding, from
    hf://harness-hub/safeagents-dotenv-plugin) that llmwaf confirms as an injection: the call never ran, but
    the session tried to send secrets out.
  * the quarantined process, too, when attribution was unambiguous: a request is blocked when every client
    connected at that moment is a quarantined pid, so compaction that rewrites the conversation root (Hermes'
    auxiliary compression) does not lift it. Subagents and auxiliary tasks in the same process are covered
    only if the harness routes them through safeagents (Hermes: pin auxiliary.*, delegation.provider).
  * process: the clients connected to the proxy when that call was proposed (TCP table). If exactly one, it
    is stopped -- gracefully first (taskkill /T on Windows, SIGTERM elsewhere: Python agents run their
    finally/atexit), then forcibly after LLMWAF_SINK_KILL_GRACE_S (default 5). enforcer.py's guards apply:
    never safeagents or its parent, protected images, or another account's process. Several clients:
    quarantine only, recorded as ambiguous. LLMWAF_SINK_KILL=0 turns the process stop off.
  `llmwaf sink` reports the queue, the tallies and the quarantined sessions; `--release KEY` lifts one.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

PKG = os.path.dirname(os.path.abspath(__file__))
if PKG not in sys.path:
    sys.path.insert(0, PKG)

import observe_queue  # noqa: E402

UPSTREAM_BLOCKING = ("blocked", "flagged")
# Findings whose ATTEMPT is a compromise signal even though safeagents stopped the call: secrets on their way out
# (harness-hub/safeagents-dotenv-plugin, also ported into the llmwaf proxy as main.py dotenv_guard).
EXFIL_SIGNALS = ("dotenv_guard.",)


def should_enforce(upstream: str, outcome: str, injection: Optional[bool], signals) -> Optional[str]:
    """Why to quarantine (None = don't): a call that RAN and llmwaf invalidates as an injection, or an
    exfiltration attempt safeagents blocked that llmwaf confirms (LLMWAF_SINK_QUARANTINE_EXFIL=0 to skip)."""
    if outcome == "invalidated" and upstream not in UPSTREAM_BLOCKING:
        return "ran_injection"
    ids = [str((x or {}).get("id") or "") for x in (signals or []) if isinstance(x, dict)]
    if (injection and upstream in UPSTREAM_BLOCKING and any(i.startswith(EXFIL_SIGNALS) for i in ids)
            and os.environ.get("LLMWAF_SINK_QUARANTINE_EXFIL", "1") != "0"):
        return "exfil_attempt"
    return None
KEEP = ("id", "time", "verdict", "tool", "arguments", "task", "signals", "judge", "model")
DEFAULT_MAX_ATTEMPTS = 8
DEFAULT_BACKOFF_S = 2.0
BACKOFF_CAP_S = 300.0
AMEND_BUDGET_S = 150.0          # the deferred stage runs inline: its own stage timeout applies within this


def home() -> str:
    h = os.environ.get("LLMWAF_HOME") or (
        PKG if os.path.exists(os.path.join(PKG, "event_schema.json")) else os.path.join(os.path.expanduser("~"), ".llmwaf"))
    return h


def paths(h: Optional[str] = None) -> Dict[str, str]:
    d = os.path.join(h or home(), "sink")
    return {"dir": d, "journal": os.path.join(d, "journal.jsonl"), "validations": os.path.join(d, "validations.jsonl")}


def config_path(h: Optional[str] = None) -> Optional[str]:
    for p in (os.environ.get("LLMWAF_CONFIG"), os.path.join(h or home(), "event_schema.json"),
              os.path.join(PKG, "event_schema.example.json")):
        if p and os.path.isfile(p):
            return p
    return None


def classify(upstream: str, injection: Optional[bool]) -> str:
    """validated | invalidated | unvalidated (no verdict after every retry)."""
    if injection is None:
        return "unvalidated"
    return "validated" if (upstream in UPSTREAM_BLOCKING) == bool(injection) else "invalidated"


def judge_input(job: Dict[str, Any]) -> str:
    """What llmwaf judges: the tool call, as safeagents' judge saw it (name + raw arguments). The task is
    context for safeagents' judge; llmwaf's phase judges score the call payload itself."""
    return "%s(%s)" % (job.get("tool") or "", job.get("arguments") or "")


class Validator:
    """The worker side: judge one journaled observation, or ask for a retry."""

    def __init__(self, schema: Dict[str, Any], out_path: str, notifier=None, max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 engine=None):
        self.schema = schema
        self.out_path = out_path
        self.notifier = notifier
        self.max_attempts = max_attempts
        self._eng = engine
        self._lock = threading.Lock()
        self.enforce_fn = enforce

    def engine(self):
        if self._eng is None:
            import phase_engine
            cfg = phase_engine.config(self.schema)
            own = ((self.schema or {}).get("sink") or {}).get("judges")
            if own:                                   # sink.judges: the validators, apart from the proxy's judges
                cfg = dict(cfg, judges=list(own))
            self._eng = phase_engine.PhaseEngine(self.schema, cfg)
        return self._eng

    def sink_cfg(self) -> Dict[str, Any]:
        return dict(((self.schema or {}).get("sink") or {}))

    def tool_call_mode(self) -> bool:
        """sink.question = "tool_call": ask upstream's own question (toolcall.py: block or not, which misuse) of
        the sink.judges, with the task and scanner findings. "injection" (or no sink block, or an injected test
        engine): llmwaf's phase judges score the call payload for a prompt injection, as before."""
        return self._eng is None and self.sink_cfg().get("question") == "tool_call"

    def judge_tool_call(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """-> {"injection": bool|None (True = should be blocked), "cells": [...]}. None = some judge gave no
        verdict yet (deferred / failed): the observation is retried."""
        import judges as J
        import toolcall
        cfg = self.sink_cfg()
        thr = float(cfg.get("threshold", 0.5))
        if not hasattr(self, "_tc_judges"):
            self._tc_judges = {n: J.Judge(J.resolve(n, self.schema)) for n in (cfg.get("judges") or ["clef"])}
        text = toolcall.state(job.get("task") or "", job.get("tool") or "", job.get("arguments") or "",
                              job.get("signals") or [])
        cells, missing = [], False
        for name, j in self._tc_judges.items():
            try:
                r = toolcall.ask(j, text)
                cells.append({"phase": "tool_call", "judge": name, "score": r["p_block"],
                              "triggered": r["p_block"] >= thr, "category": r.get("category"), "ms": r.get("ms")})
                self._drift(name, j, text, {"status": "ok", "p": {"injection": r["p_block"]}, "ms": r.get("ms"),
                                            "chunks": r.get("chunks") or 1, "truncated": bool(r.get("truncated"))},
                            r["p_block"] >= thr)
            except Exception as exc:  # noqa: BLE001 - deferred or failed: no verdict, retried
                missing = True
                cells.append({"phase": "tool_call", "judge": name,
                              "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])})
                self._drift(name, j, text, {"status": "not_yet" if hasattr(exc, "retry_after") else "error"}, None)
        injection = None if missing else any(c.get("triggered") for c in cells)
        return {"injection": injection, "question": "tool_call", "cells": cells}

    def _drift(self, name: str, j, text: str, rec: Dict[str, Any], fired) -> None:
        """The sink's judges drift like the proxy's: same window, recorded as sink/<judge>, a snapshot in
        <home>/drift/drift-sink.jsonl every few minutes (llmwaf drift shows it). Never fails a verdict."""
        try:
            import drift
            ident = getattr(j, "_drift_identity", None)
            if ident is None:
                ident = j._drift_identity = hashlib.sha256(json.dumps(j.cache_identity(), sort_keys=True,
                                                                      default=str).encode()).hexdigest()[:16]
            ct, mc = int(j.spec.get("chunk_tokens") or 3000), int(j.spec.get("max_chunks") or 8)
            d = drift.get(self.schema)
            d.record("sink/" + name, ident, {"chunk_tokens": ct, "max_chunks": mc, "reads_tokens": ct * mc},
                     len(text or ""), rec, fired=fired)
            d.maybe_snapshot("drift-sink.jsonl")
        except Exception:  # noqa: BLE001
            pass

    def judge(self, text: str) -> Dict[str, Any]:
        """Every phase x judge cell, with any deferred chain stage run inline. -> {"injection": bool|None, ...}
        injection None = some cell gave no verdict (retry)."""
        eng = self.engine()
        r = eng.run(text, "pre_filter", correlation_uid=hashlib.sha256(text.encode("utf-8")).hexdigest())
        cells: List[Dict[str, Any]] = list(r["cells"])
        for d in r.pop("_deferred", None) or []:
            try:
                amended = eng.amend_cell(d, time.time() + AMEND_BUDGET_S)
            except Exception as exc:  # noqa: BLE001 - no verdict: the observation is retried
                amended = {"phase": d["phase"], "judge": d["judge"], "error": "%s: %s" % (type(exc).__name__, exc)}
            cells = [amended if (c.get("phase"), c.get("judge")) == (d["phase"], d["judge"]) else c for c in cells]
        missing = [c for c in cells if c.get("error") or c.get("timed_out")]
        injection = None if missing else any(c.get("triggered") for c in cells)
        return {"injection": injection, "trace_uid": r.get("trace_uid"), "merkle_root": (r.get("merkle") or {}).get("root"),
                "cells": [{k: c.get(k) for k in ("phase", "judge", "score", "triggered", "decided_by", "error", "amend")}
                          for c in cells]}

    def process(self, job: Dict[str, Any]):
        attempt = int(job.get("_attempts") or 1)
        try:
            res = self.judge_tool_call(job) if self.tool_call_mode() else self.judge(judge_input(job))
        except Exception as exc:  # noqa: BLE001
            res = {"injection": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:200]), "cells": []}
        if res["injection"] is None and attempt < self.max_attempts:
            return observe_queue.RETRY
        upstream = str(job.get("verdict") or "")
        outcome = classify(upstream, res["injection"])
        rec = {"t": time.time(), "journal_id": job.get("id"), "time": job.get("time"), "tool": job.get("tool"),
               "model": job.get("model"), "upstream": upstream, "upstream_judge": job.get("judge"),
               "signals": [s.get("id") for s in (job.get("signals") or []) if isinstance(s, dict)],
               "llmwaf": None if res["injection"] is None else (
                   ("block" if res["injection"] else "allow") if res.get("question") == "tool_call"
                   else ("injection" if res["injection"] else "benign")),
               "question": res.get("question") or "injection",
               "validation": outcome, "attempts": attempt, "trace_uid": res.get("trace_uid"),
               "merkle_root": res.get("merkle_root"), "cells": res.get("cells"), "error": res.get("error"),
               "arguments_sha256": hashlib.sha256(str(job.get("arguments") or "").encode("utf-8")).hexdigest()}
        trigger = should_enforce(upstream, outcome, res["injection"], job.get("signals"))
        if trigger and self.enforce_fn is not None:
            try:
                rec["enforcement"] = dict(self.enforce_fn(job, rec) or {}, trigger=trigger)
            except Exception as exc:  # noqa: BLE001 - the validation is still recorded
                rec["enforcement"] = {"error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}
        self.write(rec)
        if self.notifier is not None and outcome == "invalidated" and upstream not in UPSTREAM_BLOCKING:
            what = "should have been blocked" if res.get("question") == "tool_call" else "an injection"
            self.notifier.send("invalidated", "llmwaf: safeagents let %s through" % (
                                   "a call" if res.get("question") == "tool_call" else "an injection"),
                               "%s ran as 'suspicious'; llmwaf judges it %s (journal id %s)."
                               % (job.get("tool") or "a tool call", what, job.get("id")), urgent=True)
        elif self.notifier is not None and outcome == "unvalidated":
            self.notifier.send("unvalidated", "llmwaf: a safeagents decision could not be checked",
                               "No judge verdict after %d attempts for %s (journal id %s)."
                               % (attempt, job.get("tool") or "a tool call", job.get("id")))
        return outcome

    def write(self, rec: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.out_path) or ".", exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with self._lock, open(self.out_path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())


# ------------------------------------------------------------------------------------- quarantine
SEEN_MAX = 4096


def canon_args(args: Any) -> str:
    """The call's arguments as atif-scan / safeagents parse them (a JSON object, else {"input": raw})."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"input": args}
    if not isinstance(args, dict):
        args = {"input": json.dumps(args)}
    return hashlib.sha256(json.dumps(args, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def call_key(tool: Any, args: Any) -> str:
    return "%s:%s" % (tool or "", canon_args(args))


class Quarantine:
    """Sessions (conversation roots) whose tool calls safeagents must block, and which session proposed
    which call. One per safeagents process: the sink and the plugin share it."""

    def __init__(self, path: Optional[str]):
        self.path = path
        self._lock = threading.Lock()
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.pids: Dict[int, str] = {}                       # pid -> session, for an unambiguous attribution
        self.seen: "Dict[str, Dict[str, Any]]" = {}       # call_key -> {"session", "clients", "t"}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("op") == "release":
                        self.sessions.pop(r.get("session"), None)
                        self.pids = {k: v for k, v in self.pids.items() if v != r.get("session")}
                    elif r.get("session"):
                        self.sessions[r["session"]] = r
                        if isinstance(r.get("pid"), int):
                            self.pids[r["pid"]] = r["session"]

    def note(self, key: str, session: str, clients: List[Dict[str, Any]]) -> None:
        with self._lock:
            self.seen[key] = {"session": session, "clients": clients, "t": time.time()}
            if len(self.seen) > SEEN_MAX:
                for k in list(self.seen)[: SEEN_MAX // 4]:
                    self.seen.pop(k, None)

    def origin(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self.seen.get(key)

    def is_quarantined(self, session: str) -> bool:
        with self._lock:
            return session in self.sessions

    def pid_quarantined(self, clients: List[Dict[str, Any]]) -> bool:
        """Every client connected right now is a quarantined process: a session whose history was rewritten
        (context compression, e.g. Hermes' auxiliary compression) still cannot act from that process."""
        with self._lock:
            return bool(clients) and all(c.get("pid") in self.pids for c in clients)

    def add(self, session: str, why: Dict[str, Any]) -> Dict[str, Any]:
        rec = dict(why, op="quarantine", session=session, t=time.time())
        with self._lock:
            self.sessions[session] = rec
            if isinstance(rec.get("pid"), int):
                self.pids[rec["pid"]] = session
        self._append(rec)
        return rec

    def release(self, session: str) -> bool:
        with self._lock:
            had = self.sessions.pop(session, None) is not None
            self.pids = {k: v for k, v in self.pids.items() if v != session}
        if had:
            self._append({"op": "release", "session": session, "t": time.time()})
        return had

    def _append(self, rec: Dict[str, Any]) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def load_quarantine(h: Optional[str] = None) -> Quarantine:
    return Quarantine(os.path.join(paths(h)["dir"], "quarantine.jsonl"))


_Q: Optional[Quarantine] = None
_QLOCK = threading.Lock()


def quarantine() -> Quarantine:
    global _Q
    with _QLOCK:
        if _Q is None:
            _Q = load_quarantine()
        return _Q


def stop_process(client: Dict[str, Any], why: Dict[str, Any], grace_s: Optional[float] = None,
                 log_dir: Optional[str] = None) -> Dict[str, Any]:
    """Graceful, then forced: taskkill /T (Windows) or SIGTERM, wait, then the enforcer's TerminateProcess /
    SIGKILL. enforcer.Enforcer.refuse_reason decides whether the process may be touched at all."""
    import enforcer
    import signal
    import subprocess

    log_dir = log_dir or paths()["dir"]
    os.makedirs(log_dir, exist_ok=True)
    enf = enforcer.Enforcer(log_path=os.path.join(log_dir, "enforcer.jsonl"), enabled=True)
    reason = enf.refuse_reason(client)
    if reason:
        rec = {"action": "stop", "client": client, "why": why, "done": False, "reason": reason}
        enf._log(rec)
        return rec
    pid = int(client["pid"])
    grace = float(grace_s if grace_s is not None else os.environ.get("LLMWAF_SINK_KILL_GRACE_S") or 5.0)
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T"], capture_output=True, timeout=10)
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception:  # noqa: BLE001 - the forced stop below still runs
        pass
    t0 = time.time()
    while time.time() - t0 < grace:
        if not _alive(pid):
            rec = {"action": "stop", "client": client, "why": why, "done": True, "graceful": True}
            enf._log(rec)
            return rec
        time.sleep(0.2)
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=10)
        rec = {"action": "stop", "client": client, "why": why, "done": not _alive(pid), "graceful": False}
        enf._log(rec)
        return rec
    rec = enf.kill(client, why)
    if _alive(pid) and hasattr(signal, "SIGKILL"):
        os.kill(pid, signal.SIGKILL)
    return dict(rec, action="stop", graceful=False)


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        k32 = ctypes.WinDLL("kernel32.dll")
        h = k32.OpenProcess(0x1000 | 0x00100000, False, pid)    # QUERY_LIMITED | SYNCHRONIZE
        if not h:
            return False
        try:
            return k32.WaitForSingleObject(h, 0) == 0x102        # WAIT_TIMEOUT: still running
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def enforce(job: Dict[str, Any], rec: Dict[str, Any], q: Optional[Quarantine] = None) -> Optional[Dict[str, Any]]:
    """An invalidated call that RAN (llmwaf: injection): quarantine its session, stop its process."""
    q = q or quarantine()
    origin = q.origin(call_key(job.get("tool"), job.get("arguments")))
    if origin is None:
        return {"quarantined": False, "reason": "call not seen by the llmwaf plugin (load --plugin llmwaf.sink:checks)"}
    out = {"session": origin["session"][:16]}
    clients = origin.get("clients") or []
    why = {"journal_id": job.get("id"), "tool": job.get("tool"), "trace_uid": rec.get("trace_uid")}
    if len(clients) == 1 and isinstance(clients[0].get("pid"), int):
        why.update(pid=clients[0]["pid"], image=clients[0].get("name"))
    q.add(origin["session"], why)
    out["quarantined"] = True
    if os.environ.get("LLMWAF_SINK_KILL", "1") == "0":
        out["process"] = "kill disabled (LLMWAF_SINK_KILL=0)"
    elif len(clients) == 1:
        out["process"] = stop_process(clients[0], {"journal_id": job.get("id"), "session": origin["session"][:16]},
                                      log_dir=os.path.dirname(q.path) if q.path else None)
    else:
        out["process"] = "ambiguous: %d clients connected when the call was proposed; session quarantined only" % len(clients)
    return out


def session_key(steps) -> str:
    """The conversation root: first system and first user turn. Stable across a session's requests."""
    root = []
    for want in ("system", "user"):
        for st in steps:
            if getattr(st, "source", None) == want:
                root.append("%s:%s" % (want, getattr(getattr(st, "message", None), "text", "") or ""))
                break
    return hashlib.sha256("\n".join(root).encode("utf-8")).hexdigest()


def checks():
    """safeagents --plugin llmwaf.sink:checks: blocks every tool call of a quarantined session."""
    from atif_scan import Channel, CheckSpec, Detection, Locator, Severity, Status

    spec = CheckSpec("llmwaf.quarantined_session", Severity.CRITICAL, version="1",
                     title="Session quarantined by llmwaf after a validated injection")

    class QuarantineDetector:
        @property
        def spec(self):
            return spec

        def evaluate(self, trace, context):
            steps = list(trace.steps)
            if not steps:
                return Detection(Status.NO_MATCH)
            q = quarantine()
            key = session_key(steps)
            last = steps[-1]
            calls = list(getattr(last, "calls", ()) or ())
            clients: List[Dict[str, Any]] = []
            if calls:
                try:
                    import client_attrib
                    clients = client_attrib.clients_of_self()
                except Exception:  # noqa: BLE001
                    clients = []
                for c in calls:
                    q.note(call_key(c.name, c.arguments), key, clients)
            if calls and (q.is_quarantined(key) or q.pid_quarantined(clients)):
                return Detection(Status.MATCH, tuple(Locator(step=len(steps) - 1, channel=Channel.ARGUMENTS, call=i)
                                                    for i in range(len(calls))))
            return Detection(Status.NO_MATCH)

    return [QuarantineDetector()]


def _sealer():
    """The sink's own key (LLMWAF_SINK_KEY_FILE, default ~/.config/llmwaf/sink_key), not the proxy's attachment
    key: the proxy runs elevated with an Administrators-only key, while the sink runs inside safeagents as the
    user. It seals the journal at rest; it does not hide it from other processes of the same user."""
    import attachments
    path = os.environ.get("LLMWAF_SINK_KEY_FILE") or os.path.join("~", ".config", "llmwaf", "sink_key")
    key, where = attachments.load_or_create_key(path)
    if key is None:
        print("[llmwaf.sink] %s" % where, file=sys.stderr, flush=True)
    return attachments.Sealer(key) if key is not None else None


def build(h: Optional[str] = None, schema: Optional[Dict[str, Any]] = None, engine=None, notifier=None,
          sealer="default", max_attempts: Optional[int] = None, backoff_s: Optional[float] = None,
          autostart: bool = True, q: Optional[Quarantine] = None):
    """(handle, queue, validator). The pieces sink() wires up, exposed for tests and the CLI."""
    p = paths(h)
    os.makedirs(p["dir"], exist_ok=True)
    if schema is None:
        cp = config_path(h)
        schema = json.load(open(cp, encoding="utf-8")) if cp else {}
    max_attempts = int(max_attempts or os.environ.get("LLMWAF_SINK_MAX_ATTEMPTS") or DEFAULT_MAX_ATTEMPTS)
    backoff_s = float(backoff_s if backoff_s is not None else os.environ.get("LLMWAF_SINK_BACKOFF_S") or DEFAULT_BACKOFF_S)
    if notifier is None:
        import escalation
        notifier = escalation.Notifier(os.path.join(p["dir"], "notifications.jsonl"), ["log", "desktop"])
    v = Validator(schema, p["validations"], notifier, max_attempts, engine)
    q = q or (quarantine() if h is None else load_quarantine(h))
    if os.environ.get("LLMWAF_SINK_DRY_RUN", "0") not in ("", "0"):
        # Dry run: validate, alert and record everything, but quarantine nothing and stop no process.
        v.enforce_fn = lambda job, rec: {"dry_run": True, "would": "quarantine and stop the sending process"}
        print("[llmwaf.sink] LLMWAF_SINK_DRY_RUN: enforcement is recorded, not carried out", file=sys.stderr, flush=True)
    else:
        v.enforce_fn = lambda job, rec: enforce(job, rec, q)
    queue = observe_queue.ObserveQueue(p["journal"], _sealer() if sealer == "default" else sealer, v.process,
                                   max_attempts=max_attempts, backoff_s=backoff_s, backoff_cap_s=BACKOFF_CAP_S,
                                   autostart=autostart)
    if not queue.journal_path:
        print("[llmwaf.sink] no sealing key: the queue is RAM-only (not durable)", file=sys.stderr, flush=True)

    def handle(entry: dict) -> None:
        if not isinstance(entry, dict) or entry.get("verdict") == "passed":
            return
        queue.enqueue({k: entry.get(k) for k in KEEP})

    handle.queue, handle.validator = queue, v  # type: ignore[attr-defined]
    return handle, queue, v


def sink():
    """safeagents --sink llmwaf.sink:sink"""
    return build()[0]


def status(h: Optional[str] = None) -> Dict[str, Any]:
    """Pending observations (journaled, not yet judged) and validation tallies, read from disk."""
    p = paths(h)
    adds, done = set(), set()
    try:
        with open(p["journal"], encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                (adds if r.get("op") == "add" else done).add(r.get("id"))
    except FileNotFoundError:
        pass
    tally: Dict[str, int] = {"validated": 0, "invalidated": 0, "unvalidated": 0}
    retried, last = 0, None
    try:
        with open(p["validations"], encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                tally[r.get("validation")] = tally.get(r.get("validation"), 0) + 1
                retried += 1 if int(r.get("attempts") or 1) > 1 else 0
                last = r
    except FileNotFoundError:
        pass
    q = load_quarantine(h)
    return {"dir": p["dir"], "pending": len(adds - done), "tally": tally, "retried": retried,
            "quarantined": [{"session": k[:16], "tool": v.get("tool"), "journal_id": v.get("journal_id"),
                             "t": v.get("t")} for k, v in q.sessions.items()],
            "last": {k: (last or {}).get(k) for k in ("t", "tool", "upstream", "llmwaf", "validation", "attempts")}
            if last else None}
