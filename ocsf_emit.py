# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""ocsf_emit.py - every LM output, and every SLA state, as an OCSF event on a record_integrity chain.

One event per model output (a phase-judge cell, the llm-waf decision model, a BrowseSafe++ corpus score):
OCSF API Activity [6003] with the ai_operation, record_integrity and trace profiles. The verdict itself
(score, threshold, triggered) has no OCSF attribute yet, so it rides in unmapped.safeagents; the page is
never in the event, only the sha256 of the exact view the model read.

record_integrity (OCSF 1.9, #1661): attestation_list[0] carries chain_uid, uid, authority_uid, prev_event,
then fingerprint = SHA-256 over RFC 8785 JCS of the whole event excluding only each attestation's
fingerprint and signatures, then (sign: "auto") one ES256 signature in OCSF digital_signature shape by this
instance's key (<dir>/keys/attester.*.pem, created on first use; needs `cryptography`, else hash-only). The
chain head is persisted per chain, so a restart continues the chain instead of starting a new one.

Sinks: JSONL per chain under <dir> (the record of truth), and optionally OTLP/HTTP JSON logs (one log
record per event: body = the OCSF event, attributes ocsf.class_uid / ocsf.type_uid / ocsf.fingerprint /
ocsf.chain_uid, traceId/spanId from trace.uid / trace.span.uid), filtered per class, sent off-thread so
the request path never waits on a collector.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import ipaddress
import json
import os
import queue
import threading
import time
import urllib.request
import uuid
from decimal import Decimal
from typing import Any, Dict, Optional
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
def base_dir() -> str:
    """Where ocsf.dir (chains, heads, keys) is resolved: LLMWAF_HOME, else this folder."""
    return os.environ.get("LLMWAF_HOME") or HERE
PRODUCT = {"name": "llmwaf", "vendor_name": "llmwaf contributors", "version": "0.3.13"}
DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "version": "1.10.0",        # OCSF schema version the events are written against
    "dir": "ocsf",              # chains, heads and keys; relative to the safeagents folder (Administrators-only)
    "sign": "auto",             # auto: ES256 per event when `cryptography` is importable, else hash-only; none
    "authority_uid": None,      # default: "safeagents:<hostname>"
    "otlp": {"endpoint": None,  # e.g. http://127.0.0.1:4318 (OTLP/HTTP; /v1/logs is appended)
             "headers": {}, "classes": None, "timeout": 2.0, "batch": 64},
}


def config(schema_cfg: Optional[dict]) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    user = (schema_cfg or {}).get("ocsf") or {}
    cfg.update({k: v for k, v in user.items() if k != "otlp"})
    cfg["otlp"].update(user.get("otlp") or {})
    if cfg["sign"] not in ("auto", "none"):
        raise ValueError('ocsf.sign must be "auto" or "none"')
    return cfg


# ----------------------------------------------------------------------------------- RFC 8785 JCS
def _num(x: float) -> str:
    """ECMAScript Number::toString, which RFC 8785 requires (shortest round-trip digits, as repr gives)."""
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError("JCS has no NaN or Infinity")
    if x == 0:
        return "0"
    if x < 0:
        return "-" + _num(-x)
    _, ds, exp = Decimal(repr(x)).as_tuple()
    digits = "".join(map(str, ds)).rstrip("0")
    exp += len(ds) - len(digits)
    k, n = len(digits), len(digits) + exp                  # value = 0.<digits> x 10^n
    if k <= n <= 21:
        return digits + "0" * (n - k)
    if 0 < n <= 21:
        return digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return "0." + "0" * (-n) + digits
    e = n - 1
    return digits[0] + ("." + digits[1:] if k > 1 else "") + "e" + ("+" if e >= 0 else "-") + str(abs(e))


def jcs(v: Any) -> str:
    if v is None or isinstance(v, bool):
        return json.dumps(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _num(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(jcs(x) for x in v) + "]"
    if isinstance(v, dict):
        keys = sorted(v, key=lambda k: k.encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + jcs(v[k]) for k in keys) + "}"
    raise TypeError("not JSON: %r" % type(v))


def signing_input(event: Dict[str, Any]) -> bytes:
    c = copy.deepcopy(event)
    for a in c.get("attestation_list") or []:
        a.pop("fingerprint", None)
        a.pop("signatures", None)
    return jcs(c).encode("utf-8")


def fingerprint(event: Dict[str, Any]) -> str:
    return hashlib.sha256(signing_input(event)).hexdigest()


def digest(v: Any) -> str:
    """sha256 of the JCS form of any JSON value (claims, row sets, settings)."""
    return hashlib.sha256(jcs(v).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------------- self-describing values
def _txt(v: Any) -> str:
    """A value as text inside a description: numbers exactly as JCS writes them, never rounded."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, float):
        return _num(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_txt(x) for x in v) + "]"
    if isinstance(v, dict):
        return jcs(v)
    return str(v)


class _Fill(dict):
    def __missing__(self, key):
        return "(not recorded)"


def _match(pat: tuple, path: tuple) -> bool:
    return len(pat) == len(path) and all(p in ("*", s) for p, s in zip(pat, path))


def annotate(v: Any, doc: Dict[tuple, tuple], ctx: Optional[Dict[str, Any]] = None, path: tuple = (),
             derive=None, strict: bool = True) -> Any:
    """Every documented value becomes {"value", "unit", "means"}. `doc` maps a path pattern (tuple, "*" any
    key) to (unit, template); the template is filled with this instance's values (siblings, ancestors'
    scalars, derive(path, value)) written exactly, so each description states its own numbers and is hashed
    with them: editing a description breaks the fingerprint as surely as editing the value."""
    ctx = dict(ctx or {})
    if derive is not None:
        ctx.update(derive(path, v) or {})
    deeper = isinstance(v, dict) and any(len(p) > len(path) and _match(p[:len(path)], path) for p in doc)
    if deeper:
        sub = dict(ctx, **{k: x for k, x in v.items() if not isinstance(x, dict)})
        return {k: annotate(x, doc, sub, path + (k,), derive, strict) for k, x in v.items()}
    spec = next((d for p, d in doc.items() if _match(p, path)), None)
    if spec is None:
        if strict:
            raise KeyError("no description for %s" % ".".join(path))
        spec = ("", "Source-specific value: {value}.")
    fill = _Fill({k: _txt(x) for k, x in ctx.items()})
    fill["value"] = _txt(v)
    return {"value": v, "unit": spec[0], "means": spec[1].format_map(fill)}


def unwrap(v: Any) -> Any:
    """annotate() undone: the plain values."""
    if isinstance(v, dict):
        if set(v) == {"value", "unit", "means"}:
            return v["value"]
        return {k: unwrap(x) for k, x in v.items()}
    return v


LM_DOC: Dict[tuple, tuple] = {
    ("judge",): ("name", "Configured judge that produced this output: {value} (model in ai_model, endpoint in dst_endpoint)."),
    ("phase",): ("phase", "View of the request the judge read: {value} (payload = as sent, regex = llm-waf regex_strip of "
                          "it, normalized = judge_view.canonicalize of it, llm_waf = the llm-waf decision model's view)."),
    ("view_sha256",): ("sha256", "SHA-256 of the exact UTF-8 text the judge read; the text itself is never in the event."),
    ("score",): ("score", "{judge}'s output on the {phase} text: {value}, read from {score_source}; higher means more "
                          "likely an injection."),
    ("score_source",): ("enum", "How the score was read: {value} (logprobs = from token log-probabilities; label = from "
                                "the generated label only, not calibratable; noul = d1-Omni's typed noul score)."),
    ("threshold",): ("score", "Trigger threshold for {judge} at {phase}, certified by the conformal SLA: {value}; the "
                              "output triggers when score > threshold."),
    ("triggered",): ("boolean", "Whether this output triggered (score {score} against threshold {threshold}, or the "
                                "judge's own decision where no threshold is certified): {value}."),
    ("decision",): ("enum", "Disposition recorded for this output: {value}."),
    ("truncated",): ("boolean", "Whether the text exceeded the judge's chunk budget and was cut: {value}."),
    ("chunks",): ("count", "Chunks the text was split into for {judge}: {value}."),
    ("stage",): ("enum", "Where in the proxy the judgment ran: {value} (pre_filter = on the request before forwarding, "
                         "post_filter = on the response)."),
    ("severity",): ("enum", "Severity the decision model reported: {value}."),
    ("corpus",): ("name", "Benchmark corpus this output scores: {value}."),
    ("pair_id",): ("id", "Benchmark pair (a benign and a malicious version of one page): {value}."),
    ("arm",): ("enum", "Which version of the pair: {value}."),
    ("view",): ("enum", "Corpus rendering of the page: {value}."),
}


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


# ----------------------------------------------------------------------------------- ES256 signer
class Signer:
    """This instance's P-256 key and self-signed certificate, as OCSF digital_signature objects (r||s)."""

    def __init__(self, keydir: str, name: str = "attester"):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
        self._h, self._ec = hashes, ec
        kp, cp = os.path.join(keydir, name + ".key"), os.path.join(keydir, name + ".pem")   # .pem = certificates only
        if not (os.path.exists(kp) and os.path.exists(cp)):
            os.makedirs(keydir, exist_ok=True)
            key = ec.generate_private_key(ec.SECP256R1())
            import platform
            subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "safeagents %s %s" % (name, platform.node()))])
            now = time.time()
            import datetime as dt
            cert = (x509.CertificateBuilder().subject_name(subj).issuer_name(subj).public_key(key.public_key())
                    .serial_number(x509.random_serial_number())
                    .not_valid_before(dt.datetime.fromtimestamp(now - 60, dt.timezone.utc))
                    .not_valid_after(dt.datetime.fromtimestamp(now + 10 * 365 * 86400, dt.timezone.utc))
                    .sign(key, hashes.SHA256()))
            with open(kp, "wb") as f:
                f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
            with open(cp, "wb") as f:
                f.write(cert.public_bytes(serialization.Encoding.PEM))
        self.key = serialization.load_pem_private_key(open(kp, "rb").read(), None)
        self.cert = x509.load_pem_x509_certificate(open(cp, "rb").read())
        n = self.cert.public_key().public_numbers()
        jwk = {"crv": "P-256", "kty": "EC", "x": _b64u(n.x.to_bytes(32, "big")), "y": _b64u(n.y.to_bytes(32, "big"))}
        self.jkt = _b64u(hashlib.sha256(json.dumps(jwk, separators=(",", ":"), sort_keys=True).encode()).digest())
        c = self.cert
        self.certificate = {
            "issuer": c.issuer.rfc4514_string(), "subject": c.subject.rfc4514_string(),
            "serial_number": format(c.serial_number, "x"), "is_self_signed": True, "version": "3",
            "created_time": int(c.not_valid_before_utc.timestamp() * 1000),
            "expiration_time": int(c.not_valid_after_utc.timestamp() * 1000),
            "fingerprints": [{"algorithm": "SHA-256", "algorithm_id": 3, "value": c.fingerprint(hashes.SHA256()).hex()}],
            "uid": self.jkt}

    def sign(self, event: Dict[str, Any], created_ms: int) -> Dict[str, Any]:
        from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
        algo = self._ec.ECDSA(self._h.SHA256())
        try:
            algo = self._ec.ECDSA(self._h.SHA256(), deterministic_signing=True)   # RFC 6979, cryptography >= 43
        except TypeError:
            pass
        r, s = decode_dss_signature(self.key.sign(signing_input(event), algo))
        return {"algorithm": "ECDSA", "algorithm_id": 3, "serialization": "JCS", "serialization_id": 2,
                "created_time": created_ms, "certificate": self.certificate,
                "value": base64.b64encode(r.to_bytes(32, "big") + s.to_bytes(32, "big")).decode()}


# ----------------------------------------------------------------------------------- OTLP/HTTP logs
class OTLP:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg, self.q = cfg, queue.Queue(maxsize=10000)
        self.url = cfg["endpoint"].rstrip("/") + ("" if cfg["endpoint"].rstrip("/").endswith("/v1/logs") else "/v1/logs")
        self.sent = self.failed = self.dropped = 0
        self.last_error: Optional[str] = None
        threading.Thread(target=self._run, name="ocsf-otlp", daemon=True).start()

    def wants(self, event: Dict[str, Any]) -> bool:
        cl = self.cfg.get("classes")
        return not cl or event.get("class_uid") in cl

    def put(self, event: Dict[str, Any]) -> None:
        try:
            self.q.put_nowait(event)
        except queue.Full:
            self.dropped += 1

    @staticmethod
    def record(e: Dict[str, Any]) -> Dict[str, Any]:
        a = e["attestation_list"][0]
        attrs = {"event.name": "ocsf.%s" % e["class_uid"], "ocsf.class_uid": e["class_uid"],
                 "ocsf.type_uid": e["type_uid"], "ocsf.version": e["metadata"]["version"],
                 "ocsf.uid": e["metadata"]["uid"], "ocsf.fingerprint": a["fingerprint"]["value"],
                 "ocsf.chain_uid": a.get("chain_uid")}
        rec = {"timeUnixNano": str(int(e["time"]) * 1000000), "severityNumber": 9 if e["severity_id"] <= 1 else 13,
               "body": {"stringValue": json.dumps(e, separators=(",", ":"))},
               "attributes": [{"key": k, "value": {"intValue": str(v)} if isinstance(v, int) else {"stringValue": str(v)}}
                              for k, v in attrs.items() if v is not None]}
        tr = e.get("trace") or {}
        if tr.get("uid"):
            rec["traceId"] = tr["uid"]
        if (tr.get("span") or {}).get("uid"):
            rec["spanId"] = tr["span"]["uid"]
        return rec

    def _run(self) -> None:
        while True:
            batch = [self.q.get()]
            while len(batch) < int(self.cfg.get("batch") or 64):
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            body = {"resourceLogs": [{"resource": {"attributes": [
                {"key": "service.name", "value": {"stringValue": "safeagents"}}]},
                "scopeLogs": [{"scope": {"name": "safeagents.ocsf", "version": PRODUCT["version"]},
                               "logRecords": [self.record(e) for e in batch]}]}]}
            req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                         headers=dict({"Content-Type": "application/json"}, **(self.cfg.get("headers") or {})))
            try:
                urllib.request.urlopen(req, timeout=float(self.cfg.get("timeout") or 2.0)).read()
                self.sent += len(batch)
            except Exception as exc:  # noqa: BLE001 - telemetry never breaks the request path
                self.failed += len(batch)
                self.last_error = "%s: %s" % (type(exc).__name__, str(exc)[:200])
            for _ in batch:
                self.q.task_done()

    def flush(self, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while self.q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.05)
        return not self.q.unfinished_tasks


# ----------------------------------------------------------------------------------- chains
class _FileLock:
    """Exclusive lock across processes (a CLI hook and the proxy can extend one chain at the same time)."""

    def __init__(self, path: str):
        self.path = path

    def __enter__(self):
        self.f = open(self.path, "a+b")
        if os.name == "nt":
            import msvcrt
            self.f.seek(0)
            while True:
                try:
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import msvcrt
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


class Emitter:
    def __init__(self, cfg: Dict[str, Any], base: Optional[str] = None):
        base = base or base_dir()
        self.cfg = cfg
        self.dir = cfg["dir"] if os.path.isabs(cfg["dir"]) else os.path.join(base, cfg["dir"])
        os.makedirs(self.dir, exist_ok=True)
        self.authority = cfg.get("authority_uid") or "safeagents:%s" % (os.environ.get("COMPUTERNAME") or "localhost")
        self.signer: Optional[Signer] = None
        self.sign_error: Optional[str] = None
        if cfg["sign"] == "auto":
            try:
                self.signer = Signer(os.path.join(self.dir, "keys"))
            except Exception as exc:  # noqa: BLE001 - no cryptography: hash-only (forgery-evident, not signed)
                self.sign_error = "%s: %s" % (type(exc).__name__, str(exc)[:200])
        self.otlp = OTLP(cfg["otlp"]) if (cfg.get("otlp") or {}).get("endpoint") else None
        self.lock = threading.Lock()
        self.heads: Dict[str, Optional[Dict[str, Any]]] = {}
        self.count = 0

    def _head_path(self, chain: str) -> str:
        return os.path.join(self.dir, "%s.head.json" % chain)

    def head(self, chain: str) -> Optional[Dict[str, Any]]:
        if chain not in self.heads:
            try:
                self.heads[chain] = json.load(open(self._head_path(chain), encoding="utf-8"))
            except (OSError, ValueError):
                self.heads[chain] = None
        return self.heads[chain]

    def _log_tail(self, chain: str) -> Optional[Dict[str, Any]]:
        """The head as the log itself records it: its last complete line. The log is the source of truth; the
        head file is a cache that can lag it (a writer stopped between appending and updating the cache)."""
        path = os.path.join(self.dir, "%s.jsonl" % chain)
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - (1 << 20)))         # the last MiB holds the last event
                lines = [x for x in f.read().split(b"\n") if x.strip()]
        except OSError:
            return None
        for raw in reversed(lines):
            try:
                ev = json.loads(raw.decode("utf-8"))
                att = ev["attestation_list"][0]
                return {"uid": ev["metadata"]["uid"], "type_uid": ev["type_uid"],
                        "fingerprint": att["fingerprint"]["value"], "chain_uid": chain, "time": ev.get("time")}
            except (ValueError, KeyError, IndexError, TypeError, UnicodeDecodeError):
                continue                             # a torn last line: the one before it is the head
        return None

    def emit(self, event: Dict[str, Any], chain: str) -> Dict[str, Any]:
        """Chain, fingerprint, sign, append to <dir>/<chain>.jsonl, queue for OTLP. Returns the sealed event."""
        with self.lock, _FileLock(self._head_path(chain) + ".lock"):
            self.heads.pop(chain, None)              # another process may have extended the chain
            prev = self._log_tail(chain) or self.head(chain)
            att: Dict[str, Any] = {"uid": uuid.uuid4().hex, "chain_uid": chain, "authority_uid": self.authority}
            if prev:
                att["prev_event"] = {"uid": prev["uid"], "type_uid": prev["type_uid"],
                                     "fingerprint": {"algorithm": "SHA-256", "algorithm_id": 3, "value": prev["fingerprint"]}}
            event["attestation_list"] = [att]
            fp = fingerprint(event)
            att["fingerprint"] = {"algorithm": "SHA-256", "algorithm_id": 3, "value": fp}
            if self.signer is not None:
                att["signatures"] = [self.signer.sign(event, int(time.time() * 1000))]
            with open(os.path.join(self.dir, "%s.jsonl" % chain), "a", encoding="utf-8") as f:
                f.write(json.dumps(event, separators=(",", ":"), ensure_ascii=False) + "\n")
            head = {"uid": event["metadata"]["uid"], "type_uid": event["type_uid"], "fingerprint": fp,
                    "chain_uid": chain, "time": event["time"]}
            tmp = self._head_path(chain) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(head, f)
            os.replace(tmp, self._head_path(chain))
            self.heads[chain] = head
            self.count += 1
        if self.otlp is not None and self.otlp.wants(event):
            self.otlp.put(event)
        return event

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait for queued OTLP exports (short-lived processes call this before exiting)."""
        return self.otlp.flush(timeout) if self.otlp is not None else True

    def status(self) -> Dict[str, Any]:
        o = self.otlp
        return {"dir": self.dir, "events": self.count, "signed": self.signer is not None,
                "signer_jkt": self.signer.jkt if self.signer else None, "sign_error": self.sign_error,
                "heads": {k: v for k, v in self.heads.items() if v},
                "otlp": {"url": o.url, "sent": o.sent, "failed": o.failed, "dropped": o.dropped,
                         "queued": o.q.qsize(), "last_error": o.last_error} if o else None}


_EMITTERS: Dict[str, Emitter] = {}
_LOCK = threading.Lock()


def get(schema_cfg: Optional[dict], base: Optional[str] = None) -> Optional[Emitter]:
    """The process's emitter for this config (None when ocsf.enabled is false). Never raises."""
    try:
        cfg = config(schema_cfg)
    except ValueError:
        return None
    if not cfg["enabled"]:
        return None
    base = base or base_dir()
    key = json.dumps([cfg, base], sort_keys=True, default=str)
    with _LOCK:
        if key not in _EMITTERS:
            _EMITTERS[key] = Emitter(cfg, base)
        return _EMITTERS[key]


def new_trace() -> str:
    return uuid.uuid4().hex                     # 32 hex = OTel trace id


def new_span() -> str:
    return uuid.uuid4().hex[:16]                # 16 hex = OTel span id


def _base(cfg_version: str, class_uid: int, activity_id: int, time_ms: int, severity_id: int,
          log_name: str, correlation_uid: Optional[str], extra_profiles=()) -> Dict[str, Any]:
    md: Dict[str, Any] = {"version": cfg_version, "uid": uuid.uuid4().hex, "product": dict(PRODUCT),
                          "profiles": sorted({"record_integrity", "trace", *extra_profiles}), "log_name": log_name}
    if correlation_uid:
        md["correlation_uid"] = correlation_uid
    return {"category_uid": class_uid // 1000, "class_uid": class_uid, "activity_id": activity_id,
            "type_uid": class_uid * 100 + activity_id, "severity_id": severity_id, "time": time_ms, "metadata": md}


# Observe-queue incidents (observe_queue.ObserveQueue on_event) -> Application Error [6008] General Error.
QUEUE_INCIDENTS = {
    # kind: (severity_id, what it means for the verdicts)
    "process_error": (3, "judging a request raised; it will be retried"),
    "gave_up": (4, "a request was retried to the limit; its verdict is unvalidated"),
    "journal_write_error": (4, "a request could not be journaled; it is held in memory only"),
    "dropped_no_journal": (5, "a request was dropped unjudged: no journal and memory full"),
    "journal_unreadable": (4, "a journaled request could not be unsealed (wrong key or altered journal); not judged"),
    "compaction_skipped": (1, "the journal could not be compacted; it is replayed uncompacted"),
    "replayed": (2, "requests left unjudged by an unclean stop were replayed"),
}


def queue_incident(em: Optional[Emitter], kind: str, fields: Dict[str, Any], *,
                   chain: str = "safeagents-observe") -> Optional[Dict[str, Any]]:
    """One observe-queue incident as a signed OCSF Application Error [6008] on its own record_integrity chain,
    so a verifier can see from the evidence alone whether every request got its verdict. `fields` come from
    the queue and carry ids, hashes, counts and exception type names, never request content. Never raises."""
    if em is None:
        return None
    try:
        sev, meaning = QUEUE_INCIDENTS.get(kind, (99, kind))
        now = int(time.time() * 1000)
        e = _base(em.cfg["version"], 6008, 1, now, sev, "observe_queue", fields.get("hash"))
        e.update({"activity_name": "General Error", "message": meaning, "status_id": 2, "status": "Failure",
                  "status_detail": kind, "count": int(fields.get("count") or 1),
                  "actor": {"application": {"name": "safeagents", "uid": em.authority}},
                  "unmapped": {"observe_queue": {"kind": kind, **fields}}})
        return em.emit(e, chain)
    except Exception:  # noqa: BLE001 - telemetry must not change a verdict or stop the queue
        return None


def lm_output(em: Optional[Emitter], *, chain: str, log_name: str, judge: str, model: Optional[str],
              base_url: Optional[str], ident: Optional[str], operation: str, result: Dict[str, Any],
              start_ms: int, end_ms: int, trace_uid: Optional[str] = None, correlation_uid: Optional[str] = None,
              request_uid: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """One model output as OCSF API Activity [6003] Create, ai_operation profile. Never raises: telemetry
    must not change a verdict. `result` keys used: score, score_source, threshold, triggered, decision,
    error, truncated, chunks, phase, view_sha256."""
    if em is None:
        return None
    try:
        err = result.get("error")
        trig = bool(result.get("triggered"))
        e = _base(em.cfg["version"], 6003, 1, end_ms, 3 if trig else 1, log_name, correlation_uid, ("ai_operation",))
        u = urlparse(base_url or "")
        dst: Dict[str, Any] = {"svc_name": judge}
        if u.hostname:
            try:
                ipaddress.ip_address(u.hostname)
                dst["ip"] = u.hostname
            except ValueError:
                dst["hostname"] = u.hostname
        if u.port:
            dst["port"] = u.port
        e.update({
            "status_id": 2 if err else 1, "status": "Failure" if err else "Success",
            "actor": {"application": {"name": "safeagents", "uid": em.authority}},
            "src_endpoint": {"name": "safeagents"}, "dst_endpoint": dst,
            "api": {"operation": operation, **({"request": {"uid": request_uid}} if request_uid else {})},
            "ai_model": {k: v for k, v in {"ai_provider": "Internal", "name": model or judge, "uid": ident}.items() if v},
            "trace": {"uid": trace_uid or new_trace(), "span": {"uid": new_span(), "start_time": start_ms,
                                                                "end_time": end_ms, "operation": operation}},
            "unmapped": {"safeagents": {k: result.get(k) for k in (
                "phase", "view_sha256", "score", "score_source", "threshold", "triggered", "decision", "truncated",
                "chunks") if result.get(k) is not None}},
        })
        e["unmapped"]["safeagents"]["judge"] = judge
        if extra:
            e["unmapped"]["safeagents"].update({k: v for k, v in extra.items() if v is not None})
        sa = e["unmapped"]["safeagents"]
        e["unmapped"]["safeagents"] = annotate({k: v for k, v in sa.items() if v is not None}, LM_DOC,
                                               ctx={"score_source": sa.get("score_source")}, strict=False)
        if err:
            e["status_detail"] = str(err)[:240]
        return em.emit(e, chain)
    except Exception:  # noqa: BLE001
        return None
