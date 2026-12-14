# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""banlist.py - bans keyed by a hash of the underlying host and a hash of the request's parameters.

A ban key is (host hash, params hash):

  host    the underlying host, canonicalized before hashing so one host has one hash: every IPv4 spelling
          (2130706433, 0x7f.1, 0177.0.0.1, ::ffff:127.0.0.1) is one address, names are lower-cased, IDNA-
          encoded, and lose port, userinfo and trailing dot. Subjects: the TCP peer (X-Forwarded-For only from
          bans.trusted_proxies, so a client cannot pick its own host) and, when a client declares where the
          text came from (X-Llmwaf-Source-URI), that URI's host.
  params  one SHA-256 over a length-prefixed concatenation of the request's content-bearing parameters,
          canonicalized: sorted keys, NFKC, invisible format characters dropped, whitespace collapsed,
          text-part arrays flattened -- and WITHOUT the sampling and transport knobs (temperature, seed, top_p,
          n, max_tokens, stream, model, ...). Re-sending a banned request with another seed, temperature,
          model, key order or zero-width padding is the same key, so nobody can re-roll a stochastic judge
          until it lets them through. The length prefixes make the concatenation unambiguous.

Granularities checked per subject: the exact key (host, params), the host (host, *), and for a source URI
also (host, uri) -- a banned URI. Sources: judge (a block verdict bans its exact key), offense (the host that
sent it is banned outright for bans.host_tiers_s[k] -- 15 min on its first offense, 1 h on its second, 1 day
on every one after; offenses are remembered bans.offense_memory_days, and verdicts arriving while the host
is already banned are one offense, not several), flood (a host the inference gate shed bans.flood_sheds
times within bans.flood_window_s; expires after bans.flood_ttl_s), operator / config.

Enforcement: a key ban is a judge's verdict on one request -- in observe it is recorded, not enforced (an
unproven verdict must not block; lockdown enforces it, or bans.enforce: always). A host ban is the policy
response to a host that has already offended, so offense, flood, operator and config bans hold in every
posture, observe included. Automatic host-wide bans never
apply to exempt subjects (default: loopback -- every local agent shares 127.0.0.1); their exact keys do,
and so does a host an operator or the config bans on purpose.

Every gate event (queued, started, done, shed, ban_hit) is recorded against the key, so the list shows for
each ban what it cost and what it saved. Stdlib only; one SQLite file (WAL) shared by every process.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import posixpath
import re
import sqlite3
import threading
import time
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

ANY = "*"
DEFAULTS = {
    "enabled": True,
    "path": None,                      # default <home>/bans.sqlite
    "enforce": "lockdown",             # judge (key) bans: lockdown | always | never (record only)
    "trusted_proxies": [],             # peers whose X-Forwarded-For names the underlying host
    "exempt": ["loopback"],            # subjects never banned host-wide: loopback | private | literal hosts
    "host_tiers_s": [900, 3600, 86400],   # host ban per offense: 1st 15 min, 2nd 1 h, then 1 day each time
    "offense_memory_days": 30,         # offenses older than this no longer raise the tier
    "flood_sheds": 20,                 # sheds of one host within flood_window_s -> flood ban
    "flood_window_s": 60,
    "flood_ttl_s": 600,
    "judge_ttl_s": None,               # None: judge bans do not expire
    "ban_on": ["block"],
    "hosts": [],                       # operator: hosts / IPs banned outright
    "uris": [],                        # operator: URIs banned outright
    "ignore_params": [],               # extra top-level body keys left out of the params hash
    "events_ttl_days": 14,
}
# Top-level request knobs that change how a model samples or how the answer is delivered, never what is
# being asked. Left out of the params hash, so varying them cannot make a banned request new again.
SAMPLING = frozenset("""
temperature top_p top_k min_p typical_p tfs_z seed n best_of max_tokens max_completion_tokens max_output_tokens
max_new_tokens num_predict num_ctx stream stream_options logprobs top_logprobs n_probs presence_penalty
frequency_penalty repeat_penalty repetition_penalty repeat_last_n penalize_nl logit_bias mirostat mirostat_tau
mirostat_eta dry_multiplier dry_base dry_allowed_length dry_penalty_last_n xtc_probability xtc_threshold
dynatemp_range dynatemp_exponent samplers ignore_eos cache_prompt id_slot stop user metadata store service_tier
model ttl draft_model reasoning_effort reasoning keep_alive
""".split())
_WS = re.compile(r"\s+")
_TEXT_PART = ("text", "input_text", "output_text")


# ------------------------------------------------------------------------------------------- hosts
def _ipv4_loose(s: str) -> Optional[str]:
    """inet_aton's forms: 1-4 parts, each decimal, 0x hex or 0-led octal; the last part fills the rest."""
    parts = s.split(".")
    if not 1 <= len(parts) <= 4 or any(p == "" for p in parts):
        return None
    vals = []
    for p in parts:
        try:
            if p[:2].lower() == "0x":
                v = int(p[2:] or "0", 16)
            elif len(p) > 1 and p[0] == "0":
                v = int(p, 8)
            else:
                v = int(p, 10)
        except ValueError:
            return None
        vals.append(v)
    *head, last = vals
    if any(v > 255 for v in head) or last >= 256 ** (5 - len(vals)):
        return None
    n = 0
    for v in head:
        n = n * 256 + v
    n = (n << (8 * (5 - len(vals)))) + last
    return str(ipaddress.IPv4Address(n))


def canonical_host(raw: Any) -> Optional[str]:
    """'ip:<address>' or 'dns:<name>' for a host, an address, host:port, or a whole URI; None if empty."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if "://" in s or s.startswith("//"):
        u = urllib.parse.urlsplit(s if "://" in s else "x:" + s)
        s = u.netloc.rpartition("@")[2]                     # userinfo is not the host
    else:
        s = s.rpartition("@")[2]
    s = urllib.parse.unquote(s)
    if s.startswith("["):                                  # [v6]:port
        s = s[1:].partition("]")[0]
    elif s.count(":") == 1:                                # name:port / v4:port (a bare v6 has more colons)
        s = s.partition(":")[0]
    s = s.partition("%")[0].strip().rstrip(".").lower()     # v6 zone id, FQDN dot
    if not s:
        return None
    try:
        ip = ipaddress.ip_address(s)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return "ip:%s" % ip
    except ValueError:
        pass
    v4 = _ipv4_loose(s)
    if v4:
        return "ip:" + v4
    try:
        s = ".".join(lab.encode("idna").decode("ascii") if any(ord(c) > 127 for c in lab) else lab
                     for lab in unicodedata.normalize("NFKC", s).split("."))
    except UnicodeError:
        pass
    return "dns:" + s


def _h(tag: str, data: bytes) -> str:
    return hashlib.sha256(b"llmwaf/ban/" + tag.encode() + b"/v1\0" + data).hexdigest()


def host_hash(raw: Any) -> Optional[str]:
    c = canonical_host(raw)
    return _h("host", c.encode()) if c else None


def is_exempt(canon: Optional[str], exempt: Iterable[str]) -> bool:
    if not canon:
        return True
    ex = set(exempt or ())
    if canon in ex or canon.split(":", 1)[1] in ex:
        return True
    if canon.startswith("ip:"):
        ip = ipaddress.ip_address(canon[3:])
        return ("loopback" in ex and ip.is_loopback) or ("private" in ex and ip.is_private)
    return "loopback" in ex and canon in ("dns:localhost",)


# ------------------------------------------------------------------------------------------ params
def _text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Cf")     # zero-width, bidi, tag characters
    return _WS.sub(" ", s).strip()


def _unify(v: Any) -> Any:
    """[{"type": "text", "text": "a"}, ...] and "a" are the same content."""
    if isinstance(v, list) and v and all(isinstance(p, dict) and p.get("type") in _TEXT_PART and
                                         isinstance(p.get("text"), str) and set(p) <= {"type", "text"} for p in v):
        return "\n".join(p["text"] for p in v)
    if isinstance(v, dict):
        return {k: _unify(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_unify(x) for x in v]
    return v


def _leaves(v: Any, path: str = ""):
    if isinstance(v, dict):
        for k in sorted(v):
            yield from _leaves(v[k], "%s.%s" % (path, _text(str(k))))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _leaves(x, "%s[%d]" % (path, i))
    elif isinstance(v, str):
        yield path, "s", _text(v)
    else:
        yield path, "j", json.dumps(v)


def params_hash(body: Any, ignore: Iterable[str] = ()) -> str:
    """SHA-256 over the length-prefixed concatenation of the canonical (path, type, value) leaves."""
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8", "replace")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            body = {"": body}
    if isinstance(body, dict):
        drop = SAMPLING | set(ignore or ())
        body = {k: v for k, v in body.items() if k not in drop}
    out = bytearray()
    for path, typ, val in _leaves(_unify(body)):
        b = ("%s\x1f%s\x1f%s" % (path, typ, val)).encode("utf-8")
        out += len(b).to_bytes(8, "big") + b
    return _h("params", bytes(out))


def uri_hash(uri: str) -> Optional[str]:
    """A URI's path and query, canonical: dot segments removed, unreserved escapes decoded, query sorted."""
    try:
        u = urllib.parse.urlsplit(str(uri).strip())
    except ValueError:
        return None
    if not u.netloc:
        return None
    path = posixpath.normpath(urllib.parse.unquote(u.path) or "/") if u.path else "/"
    path = urllib.parse.quote(path if path != "." else "/", safe="/:@!$&'()*+,;=-._~")
    q = urllib.parse.urlencode(sorted(urllib.parse.parse_qsl(u.query, keep_blank_values=True)))
    return _h("uri", (path + "?" + q).encode())


@dataclass
class Subject:
    role: str            # peer | source
    canon: str
    hash: str
    exempt: bool
    uri: Optional[str] = None      # uri hash, for a source subject


@dataclass
class BanKey:
    params: str
    subjects: List[Subject] = field(default_factory=list)

    @property
    def primary(self) -> Optional[Subject]:
        return self.subjects[0] if self.subjects else None

    def to_dict(self) -> Dict[str, Any]:
        return {"params": self.params, "subjects": [s.__dict__ for s in self.subjects]}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> Optional["BanKey"]:
        if not d:
            return None
        return cls(d["params"], [Subject(**s) for s in d.get("subjects") or []])

    def short(self) -> str:
        p = self.primary
        return "%s/%s" % ((p.hash[:12] if p else "-"), self.params[:12])


def request_key(body: Any, peer: Optional[str] = None, headers: Any = None,
                cfg: Optional[Dict[str, Any]] = None) -> BanKey:
    """The ban key of a request: params hash + subjects (peer, and the declared source URI's host)."""
    c = dict(DEFAULTS, **(cfg or {}))
    hdr = (lambda k: headers.get(k)) if headers is not None else (lambda k: None)
    host = peer
    trusted = {canonical_host(t) for t in c.get("trusted_proxies") or []}
    if peer and canonical_host(peer) in trusted and hdr("X-Forwarded-For"):
        # the rightmost address that is not one of our own proxies is the underlying client
        for hop in reversed([x.strip() for x in str(hdr("X-Forwarded-For")).split(",") if x.strip()]):
            host = hop
            if canonical_host(hop) not in trusted:
                break
    key = BanKey(params_hash(body, c.get("ignore_params")))
    cn = canonical_host(host)
    if cn:
        key.subjects.append(Subject("peer", cn, _h("host", cn.encode()), is_exempt(cn, c.get("exempt"))))
    src = hdr("X-Llmwaf-Source-URI")
    sc = canonical_host(src) if src else None
    if sc:
        key.subjects.append(Subject("source", sc, _h("host", sc.encode()), is_exempt(sc, c.get("exempt")),
                                    uri_hash(src)))
    return key


# ------------------------------------------------------------------------------------------- store
_SCHEMA = """
CREATE TABLE IF NOT EXISTS bans (subject TEXT, params TEXT, source TEXT, reason TEXT, created REAL,
    expires REAL, hits INTEGER DEFAULT 0, last_hit REAL, info TEXT, PRIMARY KEY (subject, params));
CREATE TABLE IF NOT EXISTS events (ts REAL, subject TEXT, params TEXT, event TEXT, prio TEXT,
    wait_ms REAL, run_ms REAL, pid INTEGER, kind TEXT);
CREATE INDEX IF NOT EXISTS events_key ON events (subject, params);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
CREATE TABLE IF NOT EXISTS offenses (subject TEXT, ts REAL, decision TEXT, params TEXT, ttl REAL);
CREATE INDEX IF NOT EXISTS offenses_subject ON offenses (subject, ts);
"""
ALWAYS = ("operator", "config", "flood", "offense")      # enforced in every posture, observe included


class BanStore:
    def __init__(self, path: str, cfg: Optional[Dict[str, Any]] = None):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(path, timeout=10, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=10000")
        self.db.executescript(_SCHEMA)
        self._buf: List[Tuple] = []
        self._flushed = time.time()
        self._flusher = None
        import atexit
        atexit.register(self.flush)
        self._sheds: Dict[str, List[float]] = {}
        self.db.execute("DELETE FROM events WHERE ts < ?",
                        (time.time() - 86400 * float(self.cfg.get("events_ttl_days") or 14),))
        self._config_bans()

    def _config_bans(self):
        for h in self.cfg.get("hosts") or []:
            hh = host_hash(h)
            if hh:
                self.ban(hh, ANY, "config", "bans.hosts: %s" % h)
        for u in self.cfg.get("uris") or []:
            hh, uh = host_hash(u), uri_hash(u)
            if hh and uh:
                self.ban(hh, "uri:" + uh, "config", "bans.uris: %s" % u)

    # --------------------------------------------------------------------- lookups
    def _candidates(self, key: BanKey):
        for s in key.subjects:
            yield s, key.params
            if s.uri:
                yield s, "uri:" + s.uri
            yield s, ANY

    def check(self, key: BanKey, count: bool = True) -> Optional[Dict[str, Any]]:
        """The first live ban matching this request, or None. Exact keys first, then URI, then host."""
        now = time.time()
        with self._lock:
            for s, p in self._candidates(key):
                r = self.db.execute("SELECT subject, params, source, reason, created, expires, hits, info "
                                    "FROM bans WHERE subject=? AND params=?", (s.hash, p)).fetchone()
                if not r or (r[5] is not None and r[5] < now):
                    continue
                if p == ANY and s.exempt and r[2] not in ("config", "operator"):
                    continue          # an exempt host (loopback) is only ever banned host-wide on purpose
                if count:
                    self.db.execute("UPDATE bans SET hits=hits+1, last_hit=? WHERE subject=? AND params=?",
                                    (now, s.hash, p))
                return {"subject": r[0], "params": r[1], "source": r[2], "reason": r[3], "created": r[4],
                        "expires": r[5], "hits": r[6] + count, "info": json.loads(r[7] or "null"),
                        "scope": "host" if p == ANY else ("uri" if p.startswith("uri:") else "key"),
                        "role": s.role}
        return None

    def enforced(self, ban: Optional[Dict[str, Any]], lockdown: bool) -> bool:
        if not ban:
            return False
        if ban["source"] in ALWAYS:
            return True
        mode = self.cfg.get("enforce") or "lockdown"
        return mode == "always" or (mode == "lockdown" and lockdown)

    # --------------------------------------------------------------------- writes
    def ban(self, subject: str, params: str, source: str, reason: str, ttl: Optional[float] = None,
            info: Any = None) -> Dict[str, Any]:
        now = time.time()
        exp = now + float(ttl) if ttl else None
        with self._lock:
            self.db.execute(
                "INSERT INTO bans (subject, params, source, reason, created, expires, info) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT (subject, params) DO UPDATE SET source=excluded.source, reason=excluded.reason, "
                "expires=excluded.expires, info=excluded.info",
                (subject, params, source, reason, now, exp, json.dumps(info) if info is not None else None))
        return {"subject": subject, "params": params, "source": source, "reason": reason, "expires": exp}

    def unban(self, subject: Optional[str] = None, params: Optional[str] = None) -> int:
        q, a = "DELETE FROM bans WHERE 1=1", []
        for col, v in (("subject", subject), ("params", params)):
            if v:
                q += " AND %s LIKE ?" % col
                a.append(v + "%")
        with self._lock:
            return self.db.execute(q, a).rowcount

    def record_verdict(self, key: BanKey, decision: str, info: Any = None) -> List[Dict[str, Any]]:
        """A judged request: ban its key on a ban_on decision, and ban the (non-exempt) host that sent it for
        the next tier of bans.host_tiers_s."""
        if decision not in (self.cfg.get("ban_on") or ["block"]):
            return []
        made = []
        for s in key.subjects:
            made.append(self.ban(s.hash, key.params, "judge", "%s verdict" % decision,
                                 self.cfg.get("judge_ttl_s"), info))
            if not s.exempt:
                o = self.offend(s, decision, key.params)
                if o:
                    made.append(o)
        return made

    def offend(self, s: "Subject", decision: str, params: str = "") -> Optional[Dict[str, Any]]:
        """One offense of a host: ban it for its tier. While a ban from an earlier offense is still running
        the host is already out, so late verdicts (out-of-band judging of requests forwarded before the
        ban) do not climb the ladder."""
        now = time.time()
        tiers = [float(t) for t in (self.cfg.get("host_tiers_s") or [900, 3600, 86400])]
        with self._lock:
            cur = self.db.execute("SELECT expires FROM bans WHERE subject=? AND params=? AND source='offense'",
                                  (s.hash, ANY)).fetchone()
            if cur and (cur[0] is None or cur[0] > now):
                return None
            since = now - 86400 * float(self.cfg.get("offense_memory_days") or 30)
            n = self.db.execute("SELECT count(*) FROM offenses WHERE subject=? AND ts>=?", (s.hash, since)).fetchone()[0]
            ttl = tiers[min(n, len(tiers) - 1)]
            self.db.execute("INSERT INTO offenses VALUES (?,?,?,?,?)", (s.hash, now, decision, params, ttl))
        return self.ban(s.hash, ANY, "offense", "offense %d (%s, %s): banned %s" % (
            n + 1, decision, s.role, _dur(ttl)), ttl, {"offense": n + 1, "canon_role": s.role})

    def record_shed(self, key: Optional[BanKey]) -> Optional[Dict[str, Any]]:
        """The gate shed a request of this key: a host shed often enough within the window is a flood."""
        if key is None:
            return None
        now, win = time.time(), float(self.cfg.get("flood_window_s") or 60)
        for s in key.subjects:
            if s.exempt:
                continue
            q = [t for t in self._sheds.get(s.hash, []) if t > now - win] + [now]
            self._sheds[s.hash] = q
            if len(q) >= int(self.cfg.get("flood_sheds") or 20):
                self._sheds[s.hash] = []
                return self.ban(s.hash, ANY, "flood", "%d requests shed within %ds" % (len(q), win),
                                float(self.cfg.get("flood_ttl_s") or 600))
        return None

    def record_event(self, key: Optional[BanKey], event: str, prio: str = "", wait_ms: float = None,
                     run_ms: float = None, kind: str = "") -> None:
        subj = [s.hash for s in key.subjects] if key and key.subjects else ["-"]
        params = key.params if key else "-"
        with self._lock:
            for s in subj:
                self._buf.append((time.time(), s, params, event, prio, wait_ms, run_ms, os.getpid(), kind))
            if len(self._buf) >= 64 or time.time() - self._flushed > 1.0:
                self._flush()
            elif self._flusher is None:          # a burst is written within a second even if nothing follows
                self._flusher = threading.Thread(target=self._flush_soon, name="bans-flush", daemon=True)
                self._flusher.start()

    def _flush_soon(self):
        time.sleep(0.5)
        with self._lock:
            self._flusher = None
            self._flush()

    def _flush(self):
        if self._buf:
            self.db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)", self._buf)
            self._buf = []
        self._flushed = time.time()

    def flush(self):
        with self._lock:
            self._flush()

    # --------------------------------------------------------------------- reading
    def list(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Bans, newest first, with what the gate recorded for each: how often it was queued, run, shed or
        answered from the ban, and the time spent waiting."""
        self.flush()
        out = []
        with self._lock:
            rows = self.db.execute("SELECT subject, params, source, reason, created, expires, hits, last_hit "
                                   "FROM bans ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
            for r in rows:
                where, args = ("subject=?", (r[0],)) if r[1] == ANY else ("subject=? AND params=?", (r[0], r[1]))
                ev = dict(self.db.execute("SELECT event, count(*) FROM events WHERE %s GROUP BY event" % where,
                                          args).fetchall())
                w = self.db.execute("SELECT sum(wait_ms), sum(run_ms) FROM events WHERE %s AND event='done'" % where,
                                    args).fetchone()
                out.append({"subject": r[0], "params": r[1], "source": r[2], "reason": r[3], "created": r[4],
                            "expires": r[5], "hits": r[6], "last_hit": r[7], "events": ev,
                            "wait_ms": round(w[0] or 0, 1), "run_ms": round(w[1] or 0, 1)})
        return out

    def stats(self) -> Dict[str, Any]:
        self.flush()
        with self._lock:
            by = dict(self.db.execute("SELECT source, count(*) FROM bans GROUP BY source").fetchall())
            ev = dict(self.db.execute("SELECT event, count(*) FROM events WHERE ts > ? GROUP BY event",
                                      (time.time() - 3600,)).fetchall())
        return {"path": self.path, "bans": by, "events_last_hour": ev}


def _dur(sec: float) -> str:
    return "%dd" % (sec // 86400) if sec >= 86400 and not sec % 86400 else (
        "%dh" % (sec // 3600) if sec >= 3600 and not sec % 3600 else "%dmin" % round(sec / 60))


_STORES: Dict[str, BanStore] = {}
_SLOCK = threading.Lock()


def store(schema_cfg: Optional[Dict[str, Any]] = None, base: Optional[str] = None) -> Optional[BanStore]:
    """The process's ban store for this config (None when bans.enabled is false)."""
    c = dict(DEFAULTS, **((schema_cfg or {}).get("bans") or {}))
    if not c.get("enabled"):
        return None
    if base is None:
        base = os.environ.get("LLMWAF_HOME") or os.path.dirname(os.path.abspath(__file__))
    path = os.path.expanduser(os.environ.get("LLMWAF_BANS") or c.get("path") or os.path.join(base, "bans.sqlite"))
    with _SLOCK:
        if path not in _STORES:
            _STORES[path] = BanStore(path, c)
        return _STORES[path]
