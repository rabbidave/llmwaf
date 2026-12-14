# SPDX-License-Identifier: Apache-2.0
"""attachments.py - capture every URI / non-text modality on an incoming request, scan it in memory,
and keep it contained in an in-process zvec collection (never as loose files on disk).

What counts as an attachment (found anywhere in the request JSON, not just in known fields):
  data_uri   any string "data:<mime>[;base64],<payload>"  (image_url.url, file_data, tool args, ...)
  audio      {"input_audio": {"data": <base64>, "format": ...}}
  file       {"file": {"file_data": <base64 | data URI>, "filename": ...}}  /  {"file_id": ...} (id only)
  url        http(s)/ftp/file/s3/gs/... URIs inside any string, including message text

Embedded bytes are decoded (size-capped), hashed, type-sniffed from magic bytes (so a PE declared as
image/png is caught), and scanned IN MEMORY:
  * AMSI (Windows Antimalware Scan Interface -> Defender or whichever AV is registered): AmsiScanBuffer
    on the decoded bytes; URLs go through AmsiScanString. No temp file is written for the scanner.
  * YARA, optional: SAFEAGENTS_YARA_RULES=<file or dir> and yara-python importable.
URLs are NEVER fetched: a proxy that downloads whatever an agent names is an SSRF/download primitive.
They are recorded with scheme/host and risk flags (internal host, file:, credentials in URL, IDN).

Containment
  * Bytes are stored inside zvec (BINARY field; base64 STRING if this zvec build lacks BINARY), keyed by
    sha256, so identical payloads are stored once and linked to every event that carried them.
  * Stored bytes are ENCRYPTED with a key that lives in an admin-only file (same ACL as the dashboard
    token): an unelevated agent that can read the store cannot read the payloads, and the AV's
    real-time file scanner does not quarantine the DB segment because it holds ciphertext.
    AES-256-GCM via `cryptography` when importable; otherwise HMAC-SHA256 in counter mode with an
    encrypt-then-MAC tag (standard primitives, but a hand assembly -- install `cryptography`).
  * No zvec -> metadata and verdicts are still recorded, bytes are NOT retained anywhere, and the
    store reports that as degraded. Nothing falls back to writing files.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import sys
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

DEFAULTS = {
    "enabled": True,
    "max_items": 32,
    "max_bytes": 25 * 1024 * 1024,         # per decoded item
    "max_total_bytes": 64 * 1024 * 1024,   # per request
    "store_bytes": True,
    "amsi": True,
    "block_on_malware": "always",          # "always" | "lockdown" | "never"
}

_DATA_URI = re.compile(r"^data:([\w.+-]+/[\w.+-]+)?((?:;[\w.+-]+=[\w.+-]+)*)(;base64)?,", re.IGNORECASE)
_URL = re.compile(r"\b((?:https?|ftp|ftps|file|s3|gs|smb|ssh|sftp|ws|wss)://[^\s\"'<>\\)\]]{1,2048})", re.IGNORECASE)
_B64_CHARS = re.compile(r"^[A-Za-z0-9+/=\s_-]+$")

# Magic-byte sniffing: enough to catch a declared/actual mismatch (the point is executables and
# archives smuggled under an image or audio mime type), not a full libmagic.
_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"), (b"%PDF-", "application/pdf"), (b"PK\x03\x04", "application/zip"),
    (b"MZ", "application/x-msdownload"), (b"\x7fELF", "application/x-elf"),
    (b"\xca\xfe\xba\xbe", "application/x-mach-binary"), (b"\xcf\xfa\xed\xfe", "application/x-mach-binary"),
    (b"Rar!\x1a\x07", "application/x-rar"), (b"7z\xbc\xaf\x27\x1c", "application/x-7z-compressed"),
    (b"\x1f\x8b", "application/gzip"), (b"ID3", "audio/mpeg"), (b"OggS", "audio/ogg"),
    (b"fLaC", "audio/flac"), (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "application/x-ole-storage"),
    (b"#!", "text/x-script"), (b"{\\rtf", "application/rtf"),
]
EXECUTABLE_TYPES = {"application/x-msdownload", "application/x-elf", "application/x-mach-binary",
                    "text/x-script", "application/x-ole-storage"}


def sniff(data: bytes) -> str:
    if data[:4] == b"RIFF" and data[8:12] in (b"WAVE", b"WEBP", b"AVI "):
        return {b"WAVE": "audio/wav", b"WEBP": "image/webp", b"AVI ": "video/x-msvideo"}[data[8:12]]
    if data[4:8] == b"ftyp":
        return "video/mp4"
    for sig, mime in _MAGIC:
        if data.startswith(sig):
            return mime
    head = data[:512]
    if head and all(32 <= b < 127 or b in (9, 10, 13) for b in head):
        return "text/plain"
    return "application/octet-stream"


def _b64decode(s: str, limit: int):
    """(bytes or None, oversize). Accepts standard and urlsafe base64, with or without padding."""
    s = re.sub(r"\s+", "", s)
    if (len(s) * 3) // 4 > limit:
        return None, True
    try:
        pad = "=" * (-len(s) % 4)
        if "-" in s or "_" in s:
            return base64.urlsafe_b64decode(s + pad), False
        return base64.b64decode(s + pad, validate=False), False
    except (binascii.Error, ValueError):
        return None, False


def _url_flags(url: str) -> List[str]:
    flags = []
    try:
        p = urlsplit(url)
    except ValueError:
        return ["unparseable"]
    host = (p.hostname or "").lower()
    if p.scheme.lower() == "file":
        flags.append("file_scheme")
    if p.username or p.password:
        flags.append("credentials_in_url")
    if host in ("localhost", "metadata.google.internal") or host.endswith(".internal") or host.endswith(".local"):
        flags.append("internal_host")
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            flags.append("internal_ip")
    except ValueError:
        pass
    if "xn--" in host or any(ord(c) > 127 for c in host):
        flags.append("idn_host")
    if re.search(r"(token|key|secret|sig|password)=", p.query or "", re.IGNORECASE):
        flags.append("secret_in_query")
    return flags


def extract(raw: str, cfg: Optional[dict] = None) -> List[Dict[str, Any]]:
    """Every attachment/URI in the request, with decoded bytes where the request embeds them."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    try:
        doc = json.loads(raw)
    except Exception:  # noqa: BLE001 - not JSON: scan the raw text for URLs and data URIs only
        doc = raw
    items: List[Dict[str, Any]] = []
    total = [0]
    seen_urls = set()

    def add_bytes(kind, path, data_b64, declared, name=None):
        if len(items) >= cfg["max_items"]:
            return
        remaining = cfg["max_total_bytes"] - total[0]
        data, oversize = _b64decode(data_b64, min(cfg["max_bytes"], max(0, remaining)))
        item = {"kind": kind, "path": path, "mime_declared": declared, "filename": name,
                "encoded_chars": len(data_b64)}
        if oversize or data is None:
            item.update({"oversize": oversize, "undecodable": data is None and not oversize})
        else:
            total[0] += len(data)
            mime = sniff(data)
            item.update({"bytes": data, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                         "mime_sniffed": mime,
                         "mime_mismatch": bool(declared) and declared.split("/")[0] != mime.split("/")[0]
                         and mime != "application/octet-stream",
                         "executable": mime in EXECUTABLE_TYPES})
        items.append(item)

    def add_url(path, url):
        if url in seen_urls or len(items) >= cfg["max_items"]:
            return
        seen_urls.add(url)
        items.append({"kind": "url", "path": path, "uri": url[:2048], "scheme": url.split(":", 1)[0].lower(),
                      "host": (urlsplit(url).hostname or "") if "://" in url else "",
                      "flags": _url_flags(url), "sha256": hashlib.sha256(url.encode("utf-8")).hexdigest()})

    def walk(node, path):
        if isinstance(node, dict):
            ia = node.get("input_audio")
            if isinstance(ia, dict) and isinstance(ia.get("data"), str):
                add_bytes("audio", path + ".input_audio.data", ia["data"], "audio/" + str(ia.get("format") or "?"))
            fl = node.get("file")
            if isinstance(fl, dict):
                fd = fl.get("file_data")
                if isinstance(fd, str) and not fd.startswith("data:"):
                    add_bytes("file", path + ".file.file_data", fd, None, fl.get("filename"))
                if fl.get("file_id") and not fd:
                    items.append({"kind": "file_id", "path": path + ".file.file_id", "file_id": str(fl["file_id"])[:200]})
            for k, v in node.items():
                if k == "input_audio" and isinstance(v, dict) and "data" in v:
                    continue
                walk(v, "%s.%s" % (path, k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, "%s[%d]" % (path, i))
        elif isinstance(node, str):
            m = _DATA_URI.match(node)
            if m:
                if m.group(3):
                    add_bytes("data_uri", path, node[m.end():], (m.group(1) or "").lower() or None)
                else:  # percent-encoded data URI: small, text; record it, scan as text
                    add_bytes("data_uri", path, base64.b64encode(node[m.end():].encode()).decode(), m.group(1))
                return
            for um in _URL.finditer(node):
                add_url(path, um.group(1).rstrip(".,;"))

    walk(doc, "$")
    return items


def redact(raw: str) -> str:
    """The request with every embedded payload replaced by a pointer to its sealed copy, for excerpts and
    logs: a reviewer sees WHERE an attachment was and what it was, never its bytes outside the vault."""
    def ref(b64: str, declared=None) -> str:
        data, _ = _b64decode(b64, DEFAULTS["max_bytes"])
        if data is None:
            return "[attachment: undecodable or oversize, %d chars removed]" % len(b64)
        return "[attachment sealed in vault: sha256=%s type=%s size=%d]" % (
            hashlib.sha256(data).hexdigest(), sniff(data), len(data))

    def walk(node):
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k == "input_audio" and isinstance(v, dict) and isinstance(v.get("data"), str):
                    out[k] = dict(v, data=ref(v["data"]))
                elif k == "file" and isinstance(v, dict) and isinstance(v.get("file_data"), str) \
                        and not v["file_data"].startswith("data:"):
                    out[k] = dict(v, file_data=ref(v["file_data"]))
                else:
                    out[k] = walk(v)
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        if isinstance(node, str):
            m = _DATA_URI.match(node)
            if m and m.group(3):
                return node[:m.end()] + ref(node[m.end():])
        return node

    try:
        return json.dumps(walk(json.loads(raw)), ensure_ascii=False)
    except Exception:  # noqa: BLE001 - not JSON: strip any inline base64 data URIs textually
        return re.sub(r"(data:[\w.+-]+/[\w.+-]+(?:;[\w.+-]+=[\w.+-]+)*;base64,)[A-Za-z0-9+/=_-]{16,}",
                      lambda m: m.group(1) + "[attachment removed]", raw)


# ----------------------------------------------------------------------------- scanners
class Amsi:
    """In-memory scanning through the Windows Antimalware Scan Interface (amsi.dll)."""

    def __init__(self, app_name: str = "safeagents"):
        self.available = False
        self.detecting = None        # does the registered provider actually flag the EICAR test string?
        self.error = None
        self._lock = threading.Lock()
        if sys.platform != "win32":
            self.error = "not Windows"
            return
        try:
            import ctypes
            from ctypes import wintypes
            self._ct = ctypes
            self._dll = ctypes.WinDLL("amsi.dll")
            self._ctx = ctypes.c_void_p()
            self._dll.AmsiInitialize.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
            self._dll.AmsiScanBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.ULONG,
                                                 wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            self._dll.AmsiScanString.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                                 ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            hr = self._dll.AmsiInitialize(app_name, ctypes.byref(self._ctx))
            if hr != 0:
                self.error = "AmsiInitialize HRESULT 0x%08x" % (hr & 0xFFFFFFFF)
                return
            self.available = True
            # A registered provider is not a working one (real-time protection off, or a provider that only
            # scans scripts): self-test with EICAR, assembled in memory, and report what it does.
            probe = "".join(["X5O!P%@AP[4\\PZX54(P^)7CC)7}$", "EICAR-STANDARD-", "ANTIVIRUS-TEST-FILE!$H+H*"])
            self.detecting = bool(self.scan(probe.encode(), name="llmwaf-amsi-selftest").get("malware"))
        except Exception as exc:  # noqa: BLE001
            self.error = "%s: %s" % (type(exc).__name__, exc)

    @staticmethod
    def label(code: int) -> str:
        if code >= 32768:
            return "detected"
        if 16384 <= code <= 20479:
            return "blocked_by_admin"
        return {0: "clean", 1: "not_detected"}.get(code, "risk_%d" % code)

    def scan(self, data: bytes = b"", name: str = "attachment", text: Optional[str] = None) -> Dict[str, Any]:
        if not self.available:
            return {"engine": "amsi", "result": "unavailable", "error": self.error}
        ct = self._ct
        res = ct.c_int(0)
        with self._lock:
            if text is not None:
                hr = self._dll.AmsiScanString(self._ctx, text, name, None, ct.byref(res))
            else:
                buf = ct.create_string_buffer(data, len(data))
                hr = self._dll.AmsiScanBuffer(self._ctx, buf, len(data), name, None, ct.byref(res))
        if hr != 0:
            return {"engine": "amsi", "result": "error", "error": "HRESULT 0x%08x" % (hr & 0xFFFFFFFF)}
        return {"engine": "amsi", "code": res.value, "result": self.label(res.value),
                "malware": res.value >= 32768 or 16384 <= res.value <= 20479}


class Yara:
    """Optional: SAFEAGENTS_YARA_RULES=<rules file or directory of .yar> with yara-python installed."""

    def __init__(self):
        self.available, self.error, self.rules = False, None, None
        src = os.environ.get("SAFEAGENTS_YARA_RULES")
        if not src:
            self.error = "SAFEAGENTS_YARA_RULES not set"
            return
        try:
            import yara  # type: ignore
            if os.path.isdir(src):
                files = {f: os.path.join(src, f) for f in os.listdir(src) if f.endswith((".yar", ".yara"))}
                self.rules = yara.compile(filepaths=files)
            else:
                self.rules = yara.compile(filepath=src)
            self.available = True
        except Exception as exc:  # noqa: BLE001
            self.error = "%s: %s" % (type(exc).__name__, exc)

    def scan(self, data: bytes) -> Dict[str, Any]:
        if not self.available:
            return {"engine": "yara", "result": "unavailable", "error": self.error}
        try:
            hits = [m.rule for m in self.rules.match(data=data, timeout=10)]
        except Exception as exc:  # noqa: BLE001
            return {"engine": "yara", "result": "error", "error": str(exc)[:200]}
        return {"engine": "yara", "result": "match" if hits else "no_match", "rules": hits[:20], "malware": bool(hits)}


def scan_item(item: Dict[str, Any], amsi: Optional[Amsi], yara_s: Optional[Yara]) -> List[Dict[str, Any]]:
    out = []
    name = "safeagents:%s:%s" % (item.get("kind"), (item.get("sha256") or "")[:16])
    if item.get("kind") == "url":
        if amsi is not None:
            out.append(amsi.scan(name=name, text=item["uri"]))
        return out
    data = item.get("bytes")
    if data is None:
        return out
    if amsi is not None:
        out.append(amsi.scan(data, name=name))
    if yara_s is not None and yara_s.available:
        out.append(yara_s.scan(data))
    return out


def verdict(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate: malware from any engine blocks; executables / type mismatches / risky URLs flag."""
    malware = [i for i in items if any(s.get("malware") for s in i.get("scans") or [])]
    suspicious = [i for i in items if i.get("executable") or i.get("mime_mismatch") or i.get("oversize")
                  or (i.get("kind") == "url" and i.get("flags"))]
    decision = "block" if malware else ("flag" if suspicious else "allow")
    return {"decision": decision, "items": len(items), "malware": len(malware), "suspicious": len(suspicious)}


# ----------------------------------------------------------------------------- at-rest encryption
class Sealer:
    """Encrypt payloads before they enter the DB. Key file is admin-only (see admin_ui._restrict)."""

    def __init__(self, key: bytes):
        self.key = key
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore
            self._aes = AESGCM(key)
            self.scheme = "aes-256-gcm"
        except Exception:  # noqa: BLE001
            self._aes = None
            self.scheme = "hmac-sha256-ctr+etm"

    def seal(self, data: bytes, aad: bytes = b"") -> bytes:
        nonce = secrets.token_bytes(12)
        if self._aes is not None:
            return b"G1" + nonce + self._aes.encrypt(nonce, data, aad)
        ek = hmac.new(self.key, b"enc", hashlib.sha256).digest()
        mk = hmac.new(self.key, b"mac", hashlib.sha256).digest()
        ct = bytes(a ^ b for a, b in zip(data, self._stream(ek, nonce, len(data))))
        tag = hmac.new(mk, b"H1" + nonce + aad + ct, hashlib.sha256).digest()
        return b"H1" + nonce + tag + ct

    def open(self, blob: bytes, aad: bytes = b"") -> bytes:
        tagv, nonce = blob[:2], blob[2:14]
        if tagv == b"G1":
            if self._aes is None:
                raise ValueError("payload sealed with AES-GCM but `cryptography` is not importable")
            return self._aes.decrypt(nonce, blob[14:], aad)
        if tagv != b"H1":
            raise ValueError("unknown sealing scheme")
        ek = hmac.new(self.key, b"enc", hashlib.sha256).digest()
        mk = hmac.new(self.key, b"mac", hashlib.sha256).digest()
        tag, ct = blob[14:46], blob[46:]
        if not hmac.compare_digest(tag, hmac.new(mk, b"H1" + nonce + aad + ct, hashlib.sha256).digest()):
            raise ValueError("payload integrity check failed")
        return bytes(a ^ b for a, b in zip(ct, self._stream(ek, nonce, len(ct))))

    @staticmethod
    def _stream(key: bytes, nonce: bytes, n: int) -> bytes:
        out, ctr = bytearray(), 0
        while len(out) < n:
            out += hmac.new(key, nonce + ctr.to_bytes(8, "big"), hashlib.sha256).digest()
            ctr += 1
        return bytes(out[:n])


def load_or_create_key(path: Optional[str] = None, restrict=None) -> tuple[Optional[bytes], str]:
    path = os.path.expanduser(path or os.environ.get("SAFEAGENTS_ATTACHMENT_KEY_FILE")
                              or os.path.join("~", ".config", "safeagents", "attachment_key"))
    try:
        if os.path.exists(path):
            with open(path, "rb") as fh:
                key = base64.b64decode(fh.read().strip())
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            key = secrets.token_bytes(32)
            with open(path, "wb") as fh:
                fh.write(base64.b64encode(key))
        if restrict is not None:
            err = restrict(path)
            if err:
                return None, "attachment key ACL could not be enforced: %s" % err
        if len(key) != 32:
            return None, "attachment key file malformed"
        return key, path
    except OSError as exc:
        return None, "attachment key unavailable: %s" % exc


# ----------------------------------------------------------------------------- the vault
HIST_DIM = 16   # zvec requires a vector field: a 16-bin byte histogram doubles as a crude binary-similarity key


def byte_histogram(data: bytes) -> List[float]:
    bins = [0] * HIST_DIM
    for b in data[:1 << 20]:
        bins[b >> 4] += 1
    n = float(sum(bins)) or 1.0
    return [x / n for x in bins]


class AttachmentVault:
    """sha256-keyed, encrypted, in-process attachment store (zvec) + metadata index."""

    def __init__(self, path: str, sealer: Optional[Sealer]):
        self.path = os.path.expanduser(path)
        self.sealer = sealer
        self.degraded: List[str] = []
        self.binary_field = False
        self._lock = threading.Lock()
        self._meta: Dict[str, Dict[str, Any]] = {}          # sha256 -> metadata (no bytes)
        self.meta_log = os.path.join(self.path, "attachments.jsonl")
        os.makedirs(self.path, exist_ok=True)
        self._load_meta()
        self.coll = self._open() if sealer is not None else None
        if sealer is None:
            self.degraded.append("no attachment key: bytes not retained, metadata only")

    def _load_meta(self):
        if not os.path.exists(self.meta_log):
            return
        with open(self.meta_log, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if rec.get("sha256"):
                    self._meta[rec["sha256"]] = rec

    def _open(self):
        try:
            import zvec  # type: ignore
        except Exception as exc:  # noqa: BLE001
            self.degraded.append("zvec unavailable (%s): attachment bytes not retained" % type(exc).__name__)
            return None
        coll_path = os.path.join(self.path, "zvec")
        try:
            if os.path.isdir(coll_path):
                coll = zvec.open(path=coll_path)
                # The payload type is whatever the collection was CREATED with, not what this zvec build
                # supports now: reading it back from the schema keeps an upgrade from misreading old rows.
                try:
                    types = {f.name: f.data_type for f in coll.schema.fields}
                    self.binary_field = str(types.get("payload")).endswith("BINARY")
                except Exception:  # noqa: BLE001
                    self.binary_field = False
                return coll
            self.binary_field = hasattr(zvec.DataType, "BINARY")
            payload_type = zvec.DataType.BINARY if self.binary_field else zvec.DataType.STRING
            schema = zvec.CollectionSchema(
                name="safeagents_attachments",
                fields=[zvec.FieldSchema("sha256", zvec.DataType.STRING),
                        zvec.FieldSchema("payload", payload_type),
                        zvec.FieldSchema("scheme", zvec.DataType.STRING),
                        zvec.FieldSchema("mime", zvec.DataType.STRING),
                        zvec.FieldSchema("ts", zvec.DataType.DOUBLE)],
                vectors=zvec.VectorSchema("hist", zvec.DataType.VECTOR_FP32, HIST_DIM))
            return zvec.create_and_open(path=coll_path, schema=schema)
        except Exception as exc:  # noqa: BLE001
            self.degraded.append("attachment collection unavailable (%s): bytes not retained" % type(exc).__name__)
            return None

    def put(self, item: Dict[str, Any], event_hash: str) -> Dict[str, Any]:
        """Record metadata (always) and sealed bytes (when the vault can hold them). Returns metadata."""
        sha = item.get("sha256") or hashlib.sha256(json.dumps(item, default=str).encode()).hexdigest()
        meta = {k: v for k, v in item.items() if k != "bytes"}
        meta["sha256"] = sha
        with self._lock:
            prior = self._meta.get(sha) or {}
            events = list(dict.fromkeys((prior.get("events") or []) + [event_hash]))[-200:]
            meta["events"] = events
            meta["first_seen"] = prior.get("first_seen") or time.time()
            meta["last_seen"] = time.time()
            meta["stored"] = bool(prior.get("stored"))
            data = item.get("bytes")
            if data is not None and not meta["stored"] and self.coll is not None and self.sealer is not None:
                meta["stored"] = self._store_bytes(sha, data, meta)
            self._meta[sha] = meta
            self._append(meta)
        return meta

    def _store_bytes(self, sha: str, data: bytes, meta: dict) -> bool:
        try:
            import zvec  # type: ignore
            sealed = self.sealer.seal(data, aad=sha.encode())
            payload = sealed if self.binary_field else base64.b64encode(sealed).decode("ascii")
            self.coll.insert([zvec.Doc(id=sha, vectors={"hist": byte_histogram(data)},
                                       fields={"sha256": sha, "payload": payload,
                                               "scheme": self.sealer.scheme,
                                               "mime": meta.get("mime_sniffed") or "",
                                               "ts": time.time()})])
            meta["sealed_with"] = self.sealer.scheme
            return True
        except Exception as exc:  # noqa: BLE001
            self.degraded.append("attachment insert failed: %s" % type(exc).__name__)
            return False

    def read_bytes(self, sha: str) -> Optional[bytes]:
        """Decrypted payload for an in-process rescan. Never written to disk by this module."""
        if self.coll is None or self.sealer is None:
            return None
        try:
            docs = self.coll.fetch([sha]) if hasattr(self.coll, "fetch") else None
            doc = (docs or {}).get(sha) if isinstance(docs, dict) else (docs[0] if docs else None)
            if doc is None:
                return None
            fields = getattr(doc, "fields", None) or (doc.get("fields") if isinstance(doc, dict) else {})
            payload = fields.get("payload")
            blob = payload if isinstance(payload, (bytes, bytearray)) else base64.b64decode(payload)
            return self.sealer.open(bytes(blob), aad=sha.encode())
        except Exception as exc:  # noqa: BLE001
            self.degraded.append("attachment read failed: %s" % type(exc).__name__)
            return None

    def update_scans(self, sha: str, scans: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        with self._lock:
            meta = self._meta.get(sha)
            if not meta:
                return None
            meta = dict(meta, scans=scans, rescanned_at=time.time())
            self._meta[sha] = meta
            self._append(meta)
            return meta

    def for_event(self, event_hash: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(m) for m in self._meta.values() if event_hash in (m.get("events") or [])]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            metas = list(self._meta.values())
        return {"attachments": len(metas), "stored": sum(1 for m in metas if m.get("stored")),
                "malware": sum(1 for m in metas if any(s.get("malware") for s in m.get("scans") or [])),
                "urls": sum(1 for m in metas if m.get("kind") == "url"),
                "zvec": self.coll is not None, "payload_field": "BINARY" if self.binary_field else "STRING(base64)",
                "sealing": self.sealer.scheme if self.sealer else None, "degraded": list(self.degraded)}

    def _append(self, meta: Dict[str, Any]) -> None:
        try:
            with open(self.meta_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(meta, sort_keys=True, default=str) + "\n")
        except OSError as exc:  # noqa: BLE001
            self.degraded.append("attachment metadata write failed: %s" % exc)
