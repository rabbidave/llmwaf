# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""stepup.py - releasing a blocked call needs a PayPal sandbox login, bound to the evidence of that block.

  1. begin()     the operator asks to allow a blocked hash. The block is recorded as a signed OCSF Detection
                 Finding [2004] on the `safeagents-stepup` chain, and a single-use `state` is minted, bound to that
                 finding's uid and fingerprint. The browser goes to PayPal sandbox /connect (scope openid).
  2. callback()  PayPal returns `code` and `state` to the redirect URI. The code is exchanged server-side (Basic auth
                 with the sandbox app's client id and secret); the access token is hashed, then dropped. A signed
                 OCSF API Activity [6003] Update records the decision on the same chain:
                 ai_status.permission_result_id 1 Allowed (login succeeded) or 2 Denied (cancelled, failed, expired),
                 and unmapped.odis.credential_ref {issuer, jti, sha256, app_id, scope, expires_in, bound_head}.
                 Before that, PayPal's OpenID userinfo is read (with the access token the code's refresh_token
                 buys, as PayPal's Log in sequence requires). Its `sub` becomes the operator's SPIFFE ID,
                 spiffe://<trust_domain>/operator/paypal-sandbox/<sha256(sub)[:32]>, the release's actor.user, and
                 must equal PAYPAL_SANDBOX_ACCOUNT (or, with scope "openid email", the account's email must). The chain carries that ID and SHA-256 digests of sub and email, never the
                 values. MFA, if the account has it, happens on PayPal's page before the redirect.
                 Only an Allowed outcome releases the call, through the event store's operator verdict.

The token is never logged, stored or returned (ODIS CC-06): the chain holds its SHA-256 and PayPal's nonce as jti.
The bound head is a recorded commitment, not a policy input. PayPal's Log in flow has no PKCE; the state is 256 bits
of randomness, single-use and short-lived, and the code is useless without the app secret held here.
Credentials come from the environment (PAYPAL_SANDBOX_CLIENT_ID / PAYPAL_SANDBOX_SECRET by default); on Windows the
user's registered environment is read too, so a variable set after the proxy started still counts.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

import ocsf_emit

DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "provider": "paypal-sandbox",
    "authorize_url": "https://www.sandbox.paypal.com/connect",
    "token_url": "https://api-m.sandbox.paypal.com/v1/oauth2/token",
    "redirect_uri": "http://127.0.0.1:8790/oauth/paypal/callback",   # must match the app's Return URL
    "scope": "openid",                # "openid email" only if account_env holds an email (PayPal often cannot serve it)
    "userinfo_urls": [                                                # PayPal documents both; first 2xx wins
        "https://api-m.sandbox.paypal.com/v1/identity/openidconnect/userinfo?schema=openid",
        "https://api-m.sandbox.paypal.com/v1/identity/oauth2/userinfo?schema=paypalv1.1",
        "https://api-m.sandbox.paypal.com/v1/identity/oauth2/userinfo?schema=openid"],
    "client_id_env": "PAYPAL_SANDBOX_CLIENT_ID",
    "secret_env": "PAYPAL_SANDBOX_SECRET",
    "account_env": "PAYPAL_SANDBOX_ACCOUNT",  # the one account allowed to release: its SPIFFE ID (preferred) or email
    "trust_domain": "llmwaf.local",
    "ttl_s": 600,
    "timeout_s": 15,
    "chain": "safeagents-stepup",
}
CALLBACK_PATH = "/oauth/paypal/callback"


class StepUpUnavailable(Exception):
    """Step-up is required but cannot start (no credentials, no evidence chain)."""


class StepUpError(Exception):
    """A callback that cannot be honoured (unknown, reused or expired state)."""


def config(schema_cfg: Optional[dict]) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg.update(((schema_cfg or {}).get("stepup") or {}))
    return cfg


def _env(name: str) -> Optional[str]:
    v = os.environ.get(name)
    if v or os.name != "nt":
        return v or None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return str(winreg.QueryValueEx(k, name)[0]) or None
    except OSError:
        return None


def _post_form(url: str, form: Dict[str, str], basic: Tuple[str, str], timeout: float) -> Dict[str, Any]:
    auth = base64.b64encode(("%s:%s" % basic).encode("utf-8")).decode("ascii")
    req = urllib.request.Request(url, data=urllib.parse.urlencode(form).encode("ascii"), method="POST", headers={
        "Authorization": "Basic " + auth, "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _get_json(url: str, bearer: str, timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + bearer, "Accept": "application/json",
                                               "Content-Type": "application/json"})   # as PayPal's examples send it
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _clean(text: str, n: int) -> str:
    """PayPal's error text, kept short and without anything token-shaped (long unbroken runs)."""
    words = [w for w in str(text).replace("\n", " ").split() if len(w) < 20]   # prose words are short; tokens are not
    return " ".join(words)[:n]


def _why(exc: Exception) -> str:
    """A failed call as 'HTTP 401 invalid_token: <PayPal's description>': status, PayPal's error name and
    description, and the WWW-Authenticate challenge -- never the body as a whole or any credential."""
    if not isinstance(exc, urllib.error.HTTPError):
        return type(exc).__name__
    name, desc = "", ""
    try:
        body = json.loads(exc.read().decode("utf-8", "replace") or "{}")
        name = str(body.get("error") or body.get("name") or "")
        desc = str(body.get("error_description") or body.get("message") or "")
    except (ValueError, OSError, AttributeError):
        pass
    challenge = (exc.headers.get("WWW-Authenticate") if exc.headers else "") or ""
    out = "HTTP %d %s" % (exc.code, "".join(c for c in name if c.isalnum() or c in "_-.")[:40])
    if desc:
        out += ": " + _clean(desc, 120)
    if challenge:
        out += " [" + _clean(challenge, 120) + "]"
    return out.strip()


def _identity(ui: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """(sub, email) from either userinfo shape: OpenID (sub, email) or PayPal v1.1 (user_id, emails[])."""
    sub = ui.get("sub") or ui.get("user_id")
    email = ui.get("email")
    if not email:
        emails = [e for e in (ui.get("emails") or []) if isinstance(e, dict) and e.get("value")]
        email = next((e["value"] for e in emails if e.get("primary")), emails[0]["value"] if emails else None)
    return (str(sub) if sub else None), (str(email) if email else None)


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class StepUp:
    def __init__(self, schema_cfg: Optional[dict], emitter: Callable[[], Optional[ocsf_emit.Emitter]], *,
                 post: Callable[..., Dict[str, Any]] = _post_form, get: Callable[..., Dict[str, Any]] = _get_json,
                 clock: Callable[[], float] = time.time):
        self.cfg = config(schema_cfg)
        self.emitter, self.post, self.get, self.clock = emitter, post, get, clock
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled"))

    def _creds(self) -> Tuple[Optional[str], Optional[str]]:
        return _env(self.cfg["client_id_env"]), _env(self.cfg["secret_env"])

    def begin(self, rec: Dict[str, Any], note: str = "") -> Dict[str, Any]:
        """Record the block as evidence and return the PayPal URL that releases it."""
        cid, secret = self._creds()
        if not (cid and secret and _env(self.cfg["account_env"])):
            raise StepUpUnavailable("releasing a blocked call needs a PayPal sandbox login: set %s, %s and %s"
                                    % (self.cfg["client_id_env"], self.cfg["secret_env"], self.cfg["account_env"]))
        em = self.emitter()
        if em is None:
            raise StepUpUnavailable("OCSF evidence is off (ocsf.enabled): there is nothing to bind an approval to")
        h = str(rec.get("content_hash_pre") or "")
        det = em.emit(_detection(em.cfg["version"], em.authority, rec), self.cfg["chain"])
        head = {"uid": det["metadata"]["uid"], "fingerprint": det["attestation_list"][0]["fingerprint"]["value"]}
        state = secrets.token_urlsafe(32)
        now = self.clock()
        with self._lock:
            for k in [k for k, p in self._pending.items() if now - p["t"] > self.cfg["ttl_s"]]:
                del self._pending[k]
            self._pending[state] = {"hash": h, "note": (note or "")[:500], "head": head, "t": now}
        q = urllib.parse.urlencode({"flowEntry": "static", "client_id": cid, "response_type": "code",
                                    "scope": self.cfg["scope"], "redirect_uri": self.cfg["redirect_uri"], "state": state})
        return {"authorize_url": "%s?%s" % (self.cfg["authorize_url"], q), "expires_in": self.cfg["ttl_s"],
                "bound_head": head}

    def callback(self, state: str, code: Optional[str], error: Optional[str] = None) -> Dict[str, Any]:
        """Complete a step-up. Returns {hash, allowed, note, reason, event}. Raises StepUpError for a bad state."""
        with self._lock:
            p = self._pending.pop(state or "", None)
        if p is None:
            raise StepUpError("unknown or already used state")
        cref: Dict[str, Any] = {"issuer": self.cfg["provider"], "bound_head": p["head"]}
        reason = None
        if self.clock() - p["t"] > self.cfg["ttl_s"]:
            reason = "expired"
        elif error or not code:
            reason = "login not completed (%s)" % (error or "no code")[:80]
        else:
            cid, secret = self._creds()
            try:
                tok = self.post(self.cfg["token_url"], {"grant_type": "authorization_code", "code": code},
                                (cid or "", secret or ""), self.cfg["timeout_s"])
                at = tok.get("access_token")
                if not at:
                    reason = "token response had no access_token"
                else:
                    cref.update({"jti": tok.get("nonce"), "sha256": _sha256(at), "app_id": tok.get("app_id"),
                                 "scope": tok.get("scope"), "expires_in": tok.get("expires_in"),
                                 "token_fields": sorted(tok)})            # names only: what PayPal returned
                    reason = self._principal(self._identity_token(tok, (cid or "", secret or ""), cref) or at, cref)
                del tok, at
            except (urllib.error.URLError, OSError, ValueError) as exc:
                reason = "token exchange failed (%s)" % type(exc).__name__
        allowed = reason is None
        em = self.emitter()
        ev = em.emit(_decision(em.cfg["version"], em.authority, p, cref, allowed, reason), self.cfg["chain"]) if em else None
        return {"hash": p["hash"], "allowed": allowed, "note": p["note"], "reason": reason, "event": ev,
                "jti": cref.get("jti"), "spiffe_id": (cref.get("subject") or {}).get("spiffe_id")}


    def _identity_token(self, tok: Dict[str, Any], basic: Tuple[str, str], cref: Dict[str, Any]) -> Optional[str]:
        """PayPal's Log in sequence: the code's refresh_token is exchanged for the access token that reads userinfo
        (the code's own access token is refused there). Only that token's SHA-256 is kept."""
        rt = tok.get("refresh_token")
        if not rt:
            return None
        try:
            at = self.post(self.cfg["token_url"], {"grant_type": "refresh_token", "refresh_token": rt}, basic,
                           self.cfg["timeout_s"]).get("access_token")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            cref["identity_token"] = "refresh failed (%s)" % _why(exc)
            return None
        if at:
            cref["identity_token_sha256"] = _sha256(at)
        return at or None

    def _principal(self, access_token: str, cref: Dict[str, Any]) -> Optional[str]:
        """Read userinfo, bind the account to a SPIFFE ID in cref["subject"]. Returns a denial reason, or None."""
        ui, tried = None, []
        for url in self.cfg["userinfo_urls"]:
            try:
                ui = self.get(url, access_token, self.cfg["timeout_s"])
                break
            except (urllib.error.URLError, OSError, ValueError) as exc:
                u = urllib.parse.urlparse(url)
                tried.append("%s?%s: %s" % (u.path.rsplit("/", 2)[-2], u.query, _why(exc)))
        if ui is None:
            return "userinfo unavailable (%s)" % "; ".join(tried)
        sub, email = _identity(ui)
        if not sub:
            return "userinfo had no subject"
        sub_h = _sha256(sub)
        cref["subject"] = {"spiffe_id": "spiffe://%s/operator/%s/%s" % (self.cfg["trust_domain"], self.cfg["provider"],
                                                                        sub_h[:32]),
                           "sub_sha256": sub_h, "email_sha256": _sha256(email.lower()) if email else None,
                           "email_verified": ui.get("email_verified", ui.get("verified_account"))}
        want = (_env(self.cfg["account_env"]) or "").strip()
        got = cref["subject"]["spiffe_id"] if want.startswith("spiffe://") else (email or "").strip().lower()
        if not got or got != (want if want.startswith("spiffe://") else want.lower()):
            return "signed in as a different PayPal account than %s names" % self.cfg["account_env"]
        return None


def _detection(version: str, authority: str, rec: Dict[str, Any]) -> Dict[str, Any]:
    h = str(rec.get("content_hash_pre") or "")
    now = int(time.time() * 1000)
    e = ocsf_emit._base(version, 2004, 1, now, 4, "safeagents.stepup", h or None)
    e.update({
        "activity_name": "Create", "is_alert": True, "status_id": 1, "status": "New",
        "finding_info": {"uid": "safeagents-block:%s" % h, "title": "Blocked call held for operator release",
                         "types": ["Prompt injection"], "created_time": now,
                         "desc": "A call safeagents blocked; releasing it requires a PayPal sandbox login bound to "
                                 "this finding."},
        "actor": {"application": {"name": "safeagents", "uid": authority}},
        "unmapped": {"safeagents": {k: rec.get(k) for k in ("content_hash_pre", "event_uuid", "disposition",
                                                              "profile", "client", "ban_source") if rec.get(k)}},
    })
    return e


def _decision(version: str, authority: str, p: Dict[str, Any], cref: Dict[str, Any], allowed: bool,
              reason: Optional[str]) -> Dict[str, Any]:
    now = int(time.time() * 1000)
    e = ocsf_emit._base(version, 6003, 3, now, 1 if allowed else 3, "safeagents.stepup", p["hash"] or None,
                        ("ai_operation",))
    e.update({
        "activity_name": "Update", "status_id": 1 if allowed else 2, "status": "Success" if allowed else "Failure",
        **({"status_detail": reason} if reason else {}),
        "api": {"operation": "safeagents.release"},
        "actor": {"application": {"name": "safeagents", "uid": authority},
                  **({"user": {"uid": cref["subject"]["spiffe_id"], "type_id": 1, "type": "User"}}
                     if cref.get("subject") else {})},
        "src_endpoint": {"name": "safeagents"}, "dst_endpoint": {"svc_name": cref["issuer"]},
        "ai_status": {"permission_result_id": 1 if allowed else 2, "permission_result": "Allowed" if allowed else "Denied"},
        "unmapped": {"odis": {"credential_ref": cref}, "safeagents": {"content_hash_pre": p["hash"]}},
    })
    return e
