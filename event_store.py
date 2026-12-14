# SPDX-License-Identifier: Apache-2.0
"""event_store.py - RATS-style per-event record store for the safeagents proxy.

Why this exists
---------------
Agentic clients retry, fork, and fan out. A synchronous "judge everything inline" proxy makes them
time out; a purely fire-and-forget proxy loses the verdict. This module gives the proxy a durable,
in-process memory of every event so it can answer the three questions that matter on resubmission:

  1. Have I seen these exact bytes?            (content_hash_pre -> event)
  2. Is that event still being decided?        ("processing" -> 202 + Retry-After)
  3. Was it decided, and how?                  (ready -> forward inline, or drop/ban)

Each event carries its own UUID (the RATS-style per-event identifier a verifier cites), the content
digests that bind it to exact bytes, the disposition, and the judge evidence that produced it.

Storage
-------
zvec (Apache-2.0, in-process, WAL-backed) is used when importable: durable writes, scalar filters,
and near-duplicate search over embeddings so a reworded injection resembles a prior one. The core
path NEVER requires it -- an exact-hash index plus a JSONL append log works standalone, and the
absence of zvec/embeddings is reported as a degraded flag rather than crashing the proxy. A filter
that dies on ImportError protects nothing.

Nothing here blocks the request path: inserts and embedding calls are performed by callers on
worker threads; lookups are in-memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

STATE_PROCESSING = "processing"
STATE_READY = "ready"

# Dispositions that make a content hash bannable (resubmission is dropped, not re-decided).
DEFAULT_BAN_ON = ("block",)


def _now() -> float:
    return time.time()


class EventStore:
    """Exact-hash event index with optional zvec durability and near-duplicate search."""

    def __init__(self, path: str, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        self.path = os.path.expanduser(path)
        self.window_s = float(cfg.get("window_s", 300))
        self.max_inflight = int(cfg.get("max_inflight", 64))
        self.ban_on = tuple(cfg.get("ban_on") or DEFAULT_BAN_ON)
        # Operator-pinned digests: banned by policy, with NO model verdict involved. `ban_on` keys off
        # the judge's disposition, which is stochastic -- identical injection bytes were decided `block`
        # one run and `flag` the next, so a known-bad payload could be forwarded inline on a re-run.
        # A pinned digest removes the model from that decision entirely: deterministic and RATS-anchored.
        self.pinned_bans = {str(h).strip().lower() for h in (cfg.get("ban_hashes") or [])
                            if str(h).strip()}
        self.dedupe = bool(cfg.get("similarity_dedupe", False))
        self.embed_model = cfg.get("embed_model")
        # Must match the embedding model's output width; nomic-embed-text-v1.5 is 768.
        self.embed_dim = int(cfg.get("embed_dim", 768))

        self._lock = threading.Lock()
        self._events: Dict[str, Dict[str, Any]] = {}   # content_hash -> event record
        self._banned: Dict[str, Dict[str, Any]] = {}   # content_hash -> ban receipt
        self.log_path = os.path.join(self.path, "events.jsonl")
        self.degraded: List[str] = []                  # human-readable capability losses
        self.counters = {"inserts": 0, "hits": 0, "processing": 0, "bans": 0,
                         "near_matches": 0, "zvec_errors": 0,
                         # Verdict primacy accounting (see complete()): async nullifies, inline defers.
                         "nullifications": 0, "verdict_conflicts": 0, "unbans": 0,
                         "operator_actions": 0}

        os.makedirs(self.path, exist_ok=True)
        self._load_existing()
        self.coll = self._open_zvec()

    # ---------------------------------------------------------------- persistence
    def _load_existing(self) -> None:
        """Rehydrate the exact-hash index from the append log (last write wins)."""
        if not os.path.exists(self.log_path):
            return
        try:
            with open(self.log_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:  # noqa: BLE001 - a torn tail line is not fatal
                        continue
                    h = rec.get("content_hash_pre")
                    if not h:
                        continue
                    self._events[h] = rec
                    if rec.get("state") == STATE_READY and rec.get("disposition") in self.ban_on:
                        self._banned[h] = rec
        except OSError as exc:  # noqa: BLE001
            self.degraded.append("event log unreadable: %s" % exc)

    def _open_zvec(self):
        """Best-effort zvec collection. Returns None and records the loss when unavailable."""
        try:
            import zvec  # type: ignore
        except Exception as exc:  # noqa: BLE001
            self.degraded.append("zvec unavailable (%s): durability + near-duplicate search off" % type(exc).__name__)
            return None
        coll_path = os.path.join(self.path, "zvec")
        try:
            # Reopening must use zvec.open(); create_and_open on an existing dir raises. Getting this
            # wrong silently loses the vectors on every proxy restart (observed: bans survived via the
            # JSONL log, near-duplicate search did not).
            if os.path.isdir(coll_path):
                try:
                    return zvec.open(path=coll_path)
                except Exception as exc:  # noqa: BLE001 - fall through and report, never crash
                    self.degraded.append("zvec reopen failed (%s): rebuilding" % type(exc).__name__)
            # Verified against zvec 0.8.1: DataType has DOUBLE (not FLOAT64) and FieldSchema takes
            # index_param=..., not indexed=True. Exact-hash lookups are served from the in-memory
            # index, so scalar fields stay unindexed -- they ride along for inspection/export.
            schema = zvec.CollectionSchema(
                name="safeagents_events",
                fields=[
                    zvec.FieldSchema("content_hash", zvec.DataType.STRING),
                    zvec.FieldSchema("event_uuid", zvec.DataType.STRING),
                    zvec.FieldSchema("disposition", zvec.DataType.STRING),
                    zvec.FieldSchema("profile", zvec.DataType.STRING),
                    zvec.FieldSchema("ts", zvec.DataType.DOUBLE),
                ],
                vectors=zvec.VectorSchema("embedding", zvec.DataType.VECTOR_FP32, self.embed_dim),
            )
            coll = zvec.create_and_open(path=coll_path, schema=schema)
            return coll
        except Exception as exc:  # noqa: BLE001 - schema drift on an existing dir must not kill the proxy
            self.degraded.append("zvec collection unavailable (%s): scalar index only" % type(exc).__name__)
            return None

    # ------------------------------------------------------------------ lifecycle
    def lookup(self, content_hash: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ev = self._events.get(content_hash)
            if ev:
                self.counters["hits"] += 1
            return ev

    def is_banned(self, content_hash: str) -> Optional[Dict[str, Any]]:
        """Exact-hash ban check. Pinned digests win: they need no prior event and no model verdict."""
        h = (content_hash or "").strip().lower()
        if h in self.pinned_bans:
            return {"event_uuid": None, "disposition": "block", "ban_source": "pinned_hash",
                    "content_hash_pre": content_hash}
        with self._lock:
            return self._banned.get(content_hash)

    def begin(self, content_hash: str, profile: Optional[str], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Register a new event in the processing state and return its record (with its UUID)."""
        rec = {
            "event_uuid": str(uuid.uuid4()),          # RATS-style per-event identifier
            "content_hash_pre": content_hash,
            "profile": profile,
            "state": STATE_PROCESSING,
            "disposition": None,
            "ts": _now(),
            "updated": _now(),
        }
        if extra:
            rec.update(extra)
        with self._lock:
            inflight = sum(1 for r in self._events.values() if r.get("state") == STATE_PROCESSING)
            if inflight >= self.max_inflight:
                # Backpressure is a fact to report, not a silent drop.
                rec["overloaded"] = True
            self._events[content_hash] = rec
            self.counters["inserts"] += 1
            if rec.get("state") == STATE_PROCESSING:
                self.counters["processing"] += 1
        self._append(rec)
        return rec

    def complete(self, content_hash: str, disposition: str, evidence: Optional[Dict[str, Any]] = None,
                 embedding: Optional[List[float]] = None, *,
                 authoritative: bool = False) -> Optional[Dict[str, Any]]:
        """Move an event to the ready state; ban it if its disposition is bannable.

        Verdict primacy: the async deep inspection is AUTHORITATIVE. When it lands on bytes that already
        carry a disposition, the prior verdict is nullified -- the original threshold plus the subsequent
        attestation is itself a change of state, so it gets its own appended record (tombstone semantics:
        nothing is rewritten in place; the log shows both verdicts and why the second won).

        A non-authoritative (inline) verdict cannot overwrite an async one: it is recorded as a conflict.
        Two paths judging identical bytes with different stage sets was the open coherence question; this
        resolves it by declaring which verdict governs, rather than pretending the paths agree.
        """
        src = (evidence or {}).get("source") or ("async" if authoritative else "inline")
        with self._lock:
            rec = self._events.get(content_hash)
            if not rec:
                return None
            prior = rec.get("disposition")
            prior_src = rec.get("verdict_source")

            until = rec.get("amend_until")
            if until is not None and _now() > float(until) and src != "operator":
                # Sealed (chain.py: answer early, amend later): after the amend window only an operator
                # changes these bytes' verdict; a later judge verdict is recorded as dissent, never applied.
                rec["sealed"] = True
                if src == "chain-amend":
                    # A deferred stage that answered after the window: the event stays sealed, and says where
                    # it would have converged (escalation still acts on it: main.py _chain_amend_async).
                    rec["late_verdict"] = {"disposition": disposition, "at": _now(),
                                           "stage": (evidence or {}).get("stage") or "deferred"}
                if prior != disposition:
                    self.counters["verdict_conflicts"] += 1
                    rec.setdefault("conflicting_verdicts", []).append(
                        {"disposition": disposition, "source": src, "ts": _now(),
                         "reason": "amend window closed at %.3f; event sealed" % float(until)})
                    self._append(rec)
                return rec

            if prior_src == "operator" and src != "operator":
                # An operator's review is final for these exact bytes: later judge verdicts (inline or
                # async) are recorded as dissent, never applied. Only another operator action changes it.
                if prior != disposition:
                    self.counters["verdict_conflicts"] += 1
                    rec.setdefault("conflicting_verdicts", []).append(
                        {"disposition": disposition, "source": src, "ts": _now(),
                         "reason": "operator verdict holds primacy; judge verdict recorded, not applied"})
                    self._append(rec)
                return rec
            if prior is not None and prior != disposition:
                if prior_src in ("async", "chain-amend") and not authoritative:
                    # Async holds primacy: record the dissent, change nothing.
                    self.counters["verdict_conflicts"] += 1
                    rec.setdefault("conflicting_verdicts", []).append(
                        {"disposition": disposition, "source": src, "ts": _now(),
                         "reason": "async verdict holds primacy; inline verdict recorded, not applied"})
                    self._append(rec)
                    return rec
                # Authoritative transition: nullify the prior verdict and move the ban with the new one.
                self.counters["nullifications"] += 1
                rec["prior_disposition"] = prior
                rec["prior_verdict_source"] = prior_src
                rec["nullified_at"] = _now()
                if prior in self.ban_on and content_hash in self._banned:
                    del self._banned[content_hash]
                    self.counters["unbans"] += 1

            rec["state"] = STATE_READY
            rec["held"] = False
            rec["disposition"] = disposition
            rec["verdict_source"] = src
            rec["authoritative"] = bool(authoritative)
            rec["updated"] = _now()
            if evidence:
                # Enrich, don't replace: a later verdict (async judge, operator) keeps the inline context
                # (posture, WAF, attachments) that only the request path could see. Every prior state is
                # still in the append log for the audit trail.
                rec["evidence"] = dict(rec.get("evidence") or {}, **evidence)
            if disposition in self.ban_on and content_hash not in self._banned:
                self._banned[content_hash] = rec
                self.counters["bans"] += 1
        self._append(rec)
        if embedding is not None:
            self._zvec_insert(rec, embedding)
        return rec

    # ------------------------------------------------------------------ amend window (chain.py deferred stages)
    def open_amend(self, content_hash: str, window_s: float, pending: Optional[Dict[str, Any]] = None
                   ) -> Optional[Dict[str, Any]]:
        """A chain answered early and a deferred stage is still running: its verdict may nullify or update
        this event until now + window_s (amend()), then the event is sealed. Idempotent: a window is never
        extended once open."""
        with self._lock:
            rec = self._events.get(content_hash)
            if not rec:
                return None
            if rec.get("amend_until") is None:
                rec["amend_until"] = _now() + float(window_s)
                rec["amend_pending"] = pending or True
                self.counters["amend_windows"] = self.counters.get("amend_windows", 0) + 1
        self._append(rec)
        return rec

    def hold(self, content_hash: str, pending: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Lockdown: a chain escalated these bytes, so they are NOT forwarded until its deferred stage decides.
        The event goes (back) to processing with held=True: a retry gets 202 + Retry-After (main._queue_gate)
        until amend() decides it. A previous window (an 'unscanned' retry) is closed so the new scan gets its own."""
        with self._lock:
            rec = self._events.get(content_hash)
            if not rec:
                return None
            rec["state"] = STATE_PROCESSING
            rec["held"] = True
            rec["held_at"] = _now()
            rec["disposition"] = None
            rec["amend_until"] = None
            rec["amend_pending"] = pending or True
            rec["updated"] = _now()
            self.counters["holds"] = self.counters.get("holds", 0) + 1
        self._append(rec)
        return rec

    def amend(self, content_hash: str, disposition: str, evidence: Optional[Dict[str, Any]] = None
              ) -> Optional[Dict[str, Any]]:
        """The deferred stage's verdict, inside the window: authoritative (nullifies and moves the ban like any
        authoritative verdict). After the window complete() records it as dissent and changes nothing."""
        ev = dict(evidence or {}, source="chain-amend")
        rec = self.complete(content_hash, disposition, ev, authoritative=True)
        if rec is not None:
            with self._lock:
                applied = rec.get("verdict_source") == "chain-amend" and rec.get("disposition") == disposition
                rec["amend_pending"] = False
                key = "amends_applied" if applied else "amends_refused"
                self.counters[key] = self.counters.get(key, 0) + 1
        return rec

    def mark_unvalidated(self, content_hash: str, attempts: int, cells: Optional[list] = None
                         ) -> Optional[Dict[str, Any]]:
        """The deferred stage gave no verdict after every retry: the early verdict stands, marked unvalidated
        (never silently treated as confirmed)."""
        with self._lock:
            rec = self._events.get(content_hash)
            if not rec:
                return None
            rec["validation"] = {"state": "unvalidated", "attempts": int(attempts), "at": _now(),
                                 "cells": cells or []}
            rec["amend_pending"] = False
            self.counters["amends_unvalidated"] = self.counters.get("amends_unvalidated", 0) + 1
        self._append(rec)
        return rec

    def seal(self, content_hash: str) -> Optional[Dict[str, Any]]:
        """Record that the window closed (the refusal itself is enforced by complete() whenever it is due)."""
        with self._lock:
            rec = self._events.get(content_hash)
            if not rec or rec.get("amend_until") is None or rec.get("sealed"):
                return rec
            if _now() < float(rec["amend_until"]):
                return rec
            rec["sealed"] = True
            rec["sealed_at"] = _now()
            rec["amend_pending"] = False
        self._append(rec)
        return rec

    # ------------------------------------------------------------------ operator review
    OPERATOR_ACTIONS = ("allow", "block")

    def operator_action(self, content_hash: str, action: str, note: str = "",
                        actor: str = "operator") -> Optional[Dict[str, Any]]:
        """Operator verdict on exact bytes: 'allow' (unban / allowlist) or 'block' (confirm ban).

        Appended like every other transition (tombstone semantics: the log keeps the judge's verdict,
        the operator's, and why the second won), and it holds primacy over any later judge verdict
        for the same hash -- see complete(). Returns the updated record, or None for an unknown hash.
        """
        if action not in self.OPERATOR_ACTIONS:
            raise ValueError("action must be one of %s" % (self.OPERATOR_ACTIONS,))
        with self._lock:
            known = content_hash in self._events
        if not known:
            return None
        rec = self.complete(content_hash, action, {
            "source": "operator", "actor": actor, "note": (note or "")[:500],
        }, authoritative=True)
        with self._lock:
            self.counters["operator_actions"] += 1
            if action == "allow" and content_hash in self._banned:
                del self._banned[content_hash]
                self.counters["unbans"] += 1
        return rec

    def list_events(self, view: str = "recent", limit: int = 200, query: str = "") -> List[Dict[str, Any]]:
        """Records for review, newest first. view: bans | flags | attachments | conflicts | operator | recent.
        attachments = events whose URIs/attachments were flagged or blocked (in observe these stay 'allow')."""
        q = (query or "").strip().lower()
        with self._lock:
            rows = list(self._events.values())
            banned = set(self._banned)
        out = []
        for r in rows:
            h = r.get("content_hash_pre") or ""
            if view == "bans" and h not in banned:
                continue
            if view == "flags" and r.get("disposition") != "flag":
                continue
            if view == "conflicts" and not r.get("conflicting_verdicts"):
                continue
            if view == "operator" and r.get("verdict_source") != "operator":
                continue
            if view == "attachments" and ((r.get("evidence") or {}).get("attachments") or {}).get("decision",
                                                                                              "allow") == "allow":
                continue
            if q and q not in h and q not in (r.get("event_uuid") or "") and q not in (r.get("profile") or ""):
                continue
            row = dict(r)
            row["banned"] = h in banned or h in self.pinned_bans
            out.append(row)
        out.sort(key=lambda x: float(x.get("updated") or x.get("ts") or 0), reverse=True)
        return out[:max(1, int(limit))]

    def history(self, content_hash: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Every appended record for one hash, oldest first (the audit trail behind a disposition)."""
        out = []
        try:
            with open(self.log_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if content_hash not in line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:  # noqa: BLE001
                        continue
                    if rec.get("content_hash_pre") == content_hash:
                        out.append(rec)
        except OSError:
            pass
        return out[-limit:]

    # Excerpts: the store keys on digests, but a reviewer has to SEE what was banned. Only non-allow
    # verdicts get one, capped, and content that tripped the secret guard is withheld, not stored.
    EXCERPT_CHARS = 8000

    def _excerpt_path(self, content_hash: str) -> str:
        safe = "".join(c for c in content_hash if c in "0123456789abcdef")[:64]
        return os.path.join(self.path, "excerpts", safe + ".txt")

    def save_excerpt(self, content_hash: str, text: str) -> None:
        try:
            path = self._excerpt_path(content_hash)
            if os.path.exists(path):
                return
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write((text or "")[:self.EXCERPT_CHARS])
        except OSError as exc:  # noqa: BLE001 - review convenience, never fatal
            self.degraded.append("excerpt write failed: %s" % exc)

    def read_excerpt(self, content_hash: str) -> Optional[str]:
        try:
            with open(self._excerpt_path(content_hash), "r", encoding="utf-8") as fh:
                return fh.read()
        except OSError:
            return None

    def prune(self) -> int:
        """Drop processing records older than window_s. Returns how many were expired."""
        cutoff = _now() - self.window_s
        with self._lock:
            stale = [h for h, r in self._events.items()
                     if r.get("state") == STATE_PROCESSING and float(r.get("updated", 0)) < cutoff]
            for h in stale:
                self._events[h]["state"] = "expired"
                self._append(self._events[h])
        return len(stale)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            states: Dict[str, int] = {}
            for r in self._events.values():
                states[r.get("state") or "?"] = states.get(r.get("state") or "?", 0) + 1
            return {
                "path": self.path,
                "events": len(self._events),
                "states": states,
                "banned_hashes": len(self._banned),
                "pinned_bans": len(self.pinned_bans),
                "zvec": bool(self.coll),
                "degraded": list(self.degraded),
                "counters": dict(self.counters),
            }

    # ------------------------------------------------------------------ internals
    def _append(self, rec: Dict[str, Any]) -> None:
        try:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
        except OSError as exc:  # noqa: BLE001 - durability loss is reported, never fatal
            self.degraded.append("event log write failed: %s" % exc)

    def _zvec_insert(self, rec: Dict[str, Any], embedding: List[float]) -> None:
        if not self.coll:
            return
        try:
            import zvec  # type: ignore
            self.coll.insert([zvec.Doc(
                id=rec["event_uuid"],
                vectors={"embedding": [float(x) for x in embedding[:self.embed_dim]]},
                fields={
                    "content_hash": rec.get("content_hash_pre") or "",
                    "event_uuid": rec["event_uuid"],
                    "disposition": rec.get("disposition") or "",
                    "profile": rec.get("profile") or "",
                    "ts": float(rec.get("ts") or 0),
                },
            )])
        except Exception as exc:  # noqa: BLE001
            self.counters["zvec_errors"] += 1
            self.degraded.append("zvec insert failed: %s" % type(exc).__name__)

    def near_matches(self, embedding: List[float], topk: int = 5) -> List[Dict[str, Any]]:
        """Advisory near-duplicate search. Never authoritative: a ban needs an exact hash."""
        if not self.coll:
            return []
        try:
            import zvec  # type: ignore
            res = self.coll.query(
                zvec.Query(field_name="embedding", vector=[float(x) for x in embedding[:self.embed_dim]]),
                topk=topk)
            rows = []
            # zvec returns Doc objects; callers (health, events, tests) want plain JSON-safe dicts.
            for r in res or []:
                rid = getattr(r, "id", None)
                if rid is None and isinstance(r, dict):
                    rid = r.get("id")
                rows.append({"id": rid,
                             "score": getattr(r, "score", None) if not isinstance(r, dict) else r.get("score"),
                             "fields": (getattr(r, "fields", None) or {}) if not isinstance(r, dict) else (r.get("fields") or {})})
            self.counters["near_matches"] += len(rows)
            return rows
        except Exception as exc:  # noqa: BLE001
            self.counters["zvec_errors"] += 1
            return []


def content_digest(text: str) -> str:
    """SHA-256 of the exact bytes seen, matching main.py's hashing convention."""
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
