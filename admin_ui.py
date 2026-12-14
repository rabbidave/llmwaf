# SPDX-License-Identifier: Apache-2.0
"""admin_ui.py - operator review dashboard for safeagents bans/flags (loopback only, token-gated).

Separate listener from the proxy (default 127.0.0.1:8790) so agents that talk to :8787 never share a
socket with it, and every API call needs X-Safeagents-Admin-Token. The token lives in a file that, on
Windows, is ACL'd to Administrators + SYSTEM only: the proxy runs elevated, agents run as the normal
user, so an agent with a shell cannot read it and cannot unban its own traffic. If that ACL cannot be
applied the dashboard refuses to start (it says so) rather than serving unprotected unban controls.

Endpoints
  GET  /                    dashboard page (static; holds no data)
  GET  /api/stats           store stats + posture
  GET  /api/events?view=bans|flags|attachments|conflicts|operator|recent&q=&limit=
  GET  /api/event/<hash>    record + verdict history (audit trail) + stored excerpt
  POST /api/action          {"hash": ..., "action": "allow"|"block", "note": "..."}
                            allow on a blocked call answers 428 {"step_up": {"authorize_url": ...}}: the release
                            needs a PayPal sandbox login bound to the block's evidence (stepup.py)
  GET  /oauth/paypal/callback  PayPal's redirect (no admin token: the single-use state authenticates it)
  POST /api/rescan          {"sha256": ...}  re-scan a stored attachment in memory with current AV definitions
  POST /api/enforcer        {"enabled": bool}  switch process kills off/on at runtime
  GET  /api/escalation      escalation state (armed/engaged, cooldown), SLA status, recent notifications
  POST /api/escalation      {"action": "release"}  end an escalated lockdown before its cooldown
  POST /api/sla             {"action": "calibrate"}  (re)build the SLA from BrowseSafe++ in the background
                            {"action": "report"}     write sla/current_sla.md from what is scored so far (no scoring)
Attachment bytes never leave the process through this API: metadata and scan results only.
Operator verdicts hold primacy over later judge verdicts for the same bytes (event_store.complete).
"""
from __future__ import annotations

import hmac
import json
import os
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Callable, Optional
from urllib.parse import parse_qs, urlparse

DEFAULT_PORT = 8790
VAULT_GETTER: Optional[Callable] = None      # set by main.py: attachment vault (attachments.AttachmentVault)
SCANNERS_GETTER: Optional[Callable] = None   # set by main.py: (Amsi, Yara)
ENFORCER_GETTER: Optional[Callable] = None   # set by main.py: enforcer.Enforcer (process kills)
ESCALATION_GETTER: Optional[Callable] = None # set by main.py: escalation.Escalation (observe -> lockdown)
SLA_GETTER: Optional[Callable] = None        # set by main.py: sla.SLA (thresholds + calibrator)
STEPUP_GETTER: Optional[Callable] = None     # set by main.py: stepup.StepUp (PayPal sandbox login to release a block)
DEFAULT_TOKEN_FILE = os.path.join("~", ".config", "safeagents", "admin_token")


def _restrict(path: str) -> Optional[str]:
    """Make the token file readable by admins only. Returns an error string, or None on success."""
    if os.environ.get("SAFEAGENTS_INSECURE_TEST_ACL") == "1":
        # Test harness only (tests run unelevated and must read the files they create). Never set this
        # for the live proxy: it leaves the dashboard token and attachment key readable by your agents.
        print("admin_ui: WARNING SAFEAGENTS_INSECURE_TEST_ACL=1 -- secret files NOT restricted")
        return None
    if sys.platform != "win32":
        try:
            os.chmod(path, 0o600)
            return None
        except OSError as exc:
            return str(exc)
    try:
        r = subprocess.run(["icacls", path, "/inheritance:r",
                            "/grant:r", "*S-1-5-32-544:F",   # BUILTIN\\Administrators
                            "/grant:r", "*S-1-5-18:F"],      # NT AUTHORITY\\SYSTEM
                           capture_output=True, text=True, timeout=20)
        return None if r.returncode == 0 else (r.stdout + r.stderr).strip()[:300]
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def load_or_create_token(path: Optional[str] = None) -> tuple[Optional[str], str]:
    """(token, message). token is None when the file cannot be protected -> dashboard stays off."""
    path = os.path.expanduser(path or os.environ.get("SAFEAGENTS_ADMIN_TOKEN_FILE") or DEFAULT_TOKEN_FILE)
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                tok = fh.read().strip()
            if len(tok) >= 32:
                err = _restrict(path)
                return (None, "admin token ACL could not be enforced: %s" % err) if err else (tok, path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tok = secrets.token_urlsafe(32)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(tok)
        err = _restrict(path)
        if err:
            return None, "admin token ACL could not be enforced: %s" % err
        return tok, path
    except OSError as exc:
        return None, "admin token unavailable: %s" % exc


class AdminHandler(BaseHTTPRequestHandler):
    server_version = "safeagents-admin"

    def log_message(self, *args):   # stdout already carries the proxy's log; keep this quiet
        pass

    # -- guards --------------------------------------------------------------------------
    def _host_ok(self) -> bool:
        # DNS-rebinding guard: a page on another origin that resolves to 127.0.0.1 still sends its own Host.
        port = self.server.server_address[1]
        return (self.headers.get("Host") or "") in ("127.0.0.1:%d" % port, "localhost:%d" % port)

    def _authed(self) -> bool:
        got = self.headers.get("X-Safeagents-Admin-Token") or ""
        return bool(got) and hmac.compare_digest(got, self.server.admin_token)

    def _send(self, status: int, payload, ctype="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        try:
            return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return None

    def _store(self):
        return self.server.store_getter()

    # -- routes --------------------------------------------------------------------------
    def do_GET(self):
        if not self._host_ok():
            return self._send(421, {"error": "bad host"})
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if url.path == "/oauth/paypal/callback":
            return self._stepup_callback(parse_qs(url.query))
        if not self._authed():
            return self._send(401, {"error": "missing or wrong X-Safeagents-Admin-Token"})
        if url.path == "/api/escalation":
            return self._send(200, _escalation_status())
        store = self._store()
        if store is None:
            return self._send(503, {"error": "event store not enabled (queue.enabled=false?)"})
        if url.path == "/api/stats":
            vault = VAULT_GETTER() if VAULT_GETTER else None
            return self._send(200, {"store": store.stats(), "posture": self.server.posture_getter(),
                                    "attachments": vault.stats() if vault else None})
        if url.path == "/api/events":
            qs = parse_qs(url.query)
            view = (qs.get("view") or ["bans"])[0]
            rows = store.list_events(view=view, limit=int((qs.get("limit") or ["200"])[0]),
                                     query=(qs.get("q") or [""])[0])
            return self._send(200, {"view": view, "events": [_summary(r) for r in rows]})
        if url.path.startswith("/api/event/"):
            h = url.path.rsplit("/", 1)[-1].lower()
            rec = store.lookup(h)
            if not rec:
                return self._send(404, {"error": "unknown hash"})
            vault = VAULT_GETTER() if VAULT_GETTER else None
            return self._send(200, {"record": rec, "banned": bool(store.is_banned(h)),
                                    "history": store.history(h), "excerpt": store.read_excerpt(h),
                                    "attachments": vault.for_event(h) if vault else []})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._host_ok():
            return self._send(421, {"error": "bad host"})
        if not self._authed():
            return self._send(401, {"error": "missing or wrong X-Safeagents-Admin-Token"})
        route = urlparse(self.path).path
        if route == "/api/rescan":
            return self._rescan()
        if route == "/api/enforcer":
            # The operator (whoever holds the admin token, i.e. started safeagents) can switch the
            # enforcer off and on at runtime; lockdown/observe stays on F3.
            enf = ENFORCER_GETTER() if ENFORCER_GETTER else None
            if enf is None:
                return self._send(503, {"error": "enforcer not available"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            if "enabled" in body:
                enf.set_enabled(bool(body["enabled"]))
            return self._send(200, {"ok": True, "enforcer": enf.stats()})
        if route == "/api/escalation":
            esc = ESCALATION_GETTER() if ESCALATION_GETTER else None
            if esc is None:
                return self._send(503, {"error": "escalation not available"})
            body = self._json_body()
            act = body.get("action") if isinstance(body, dict) else None
            fn = {"release": esc.release}.get(act)
            if fn is None:
                return self._send(400, {"error": "action must be release"})
            return self._send(200, dict(fn(by="dashboard"), escalation=_escalation_status()))
        if route == "/api/sla":
            s = SLA_GETTER() if SLA_GETTER else None
            if s is None:
                return self._send(503, {"error": "no SLA manager (phases disabled?)"})
            body = self._json_body()
            action = body.get("action") if isinstance(body, dict) else None
            if action not in ("calibrate", "report"):
                return self._send(400, {"error": "action must be calibrate|report"})
            names = list((s.schema_cfg.get("phases") or {}).get("judges") or [])
            if action == "report":
                return self._send(200, dict(s.report(names), sla=s.status()))
            import judges as _j
            specs = {n: _j.resolve(n, s.schema_cfg) for n in names}
            return self._send(200, {"calibration": s.start_calibration(names, specs), "sla": s.status()})
        if route != "/api/action":
            return self._send(404, {"error": "not found"})
        store = self._store()
        if store is None:
            return self._send(503, {"error": "event store not enabled"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            h = str(body.get("hash") or "").lower()
            action = str(body.get("action") or "")
            su = STEPUP_GETTER() if STEPUP_GETTER else None
            held = store.lookup(h) if action == "allow" and su is not None and su.enabled else None
            if held and (held.get("disposition") == "block" or store.is_banned(h)):
                import stepup as _su
                try:
                    return self._send(428, {"error": "releasing a blocked call needs a PayPal sandbox login",
                                            "step_up": su.begin(held, str(body.get("note") or ""))})
                except _su.StepUpUnavailable as exc:
                    return self._send(503, {"error": str(exc)})
            rec = store.operator_action(h, action, note=str(body.get("note") or ""))
        except ValueError as exc:
            return self._send(400, {"error": str(exc)})
        if rec is None:
            return self._send(404, {"error": "unknown hash"})
        return self._send(200, {"ok": True, "record": _summary(rec), "banned": bool(store.is_banned(h))})


    def _stepup_callback(self, qs):
        import html as _html
        import stepup as _su
        su = STEPUP_GETTER() if STEPUP_GETTER else None
        store = self._store()
        if su is None or store is None:
            return self._send(503, b"step-up is not configured", "text/plain; charset=utf-8")
        first = lambda k: (qs.get(k) or [None])[0]  # noqa: E731
        try:
            out = su.callback(first("state") or "", first("code"), first("error"))
        except _su.StepUpError as exc:
            return self._send(400, str(exc).encode("utf-8"), "text/plain; charset=utf-8")
        if out["allowed"]:
            store.operator_action(out["hash"], "allow", actor=out.get("spiffe_id") or "operator+%s" % su.cfg["provider"],
                                  note=("step-up %s; %s" % (out.get("jti") or "-", out["note"]))[:500])
            msg = "Released: the call is allowed, bound to its detection evidence."
        else:
            msg = "Not released: %s." % out["reason"]
        page = "<!DOCTYPE html><meta charset=utf-8><title>safeagents release</title><p>%s</p><p>%s</p>" % (
            _html.escape(msg), _html.escape(out["hash"]))
        return self._send(200 if out["allowed"] else 403, page.encode("utf-8"), "text/html; charset=utf-8")

    def _rescan(self):
        vault = VAULT_GETTER() if VAULT_GETTER else None
        if vault is None or SCANNERS_GETTER is None:
            return self._send(503, {"error": "attachment vault not enabled"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self._send(400, {"error": "bad json"})
        sha = str(body.get("sha256") or "").lower()
        metas = [m for m in vault._meta.values() if m.get("sha256") == sha]
        if not metas:
            return self._send(404, {"error": "unknown attachment"})
        import attachments as _att   # local: admin_ui stays importable without it
        item = dict(metas[0])
        if item.get("kind") != "url":
            data = vault.read_bytes(sha)
            if data is None:
                return self._send(409, {"error": "bytes not retained for this attachment (see vault degraded)"})
            item["bytes"] = data
        amsi, yara_s = SCANNERS_GETTER()
        scans = _att.scan_item(item, amsi, yara_s)
        meta = vault.update_scans(sha, scans)
        return self._send(200, {"ok": True, "sha256": sha, "scans": scans,
                                "malware": any(x.get("malware") for x in scans), "meta_events": len((meta or {}).get("events") or [])})


def _summary(r: dict) -> dict:
    ev = r.get("evidence") if isinstance(r.get("evidence"), dict) else {}
    return {
        "hash": r.get("content_hash_pre"), "event_uuid": r.get("event_uuid"), "state": r.get("state"),
        "disposition": r.get("disposition"), "source": r.get("verdict_source"), "profile": r.get("profile"),
        "banned": r.get("banned"), "updated": r.get("updated") or r.get("ts"),
        "posture": ev.get("posture"), "judge": ev.get("judge") or ev.get("judge_model"),
        "pre": ev.get("pre_decision"), "post": ev.get("post_decision"), "waf": ev.get("waf_decision"),
        "degraded": ev.get("degraded") or ev.get("pre_degraded"), "note": ev.get("note"),
        "conflicts": len(r.get("conflicting_verdicts") or []),
        "client": ((ev.get("client") or {}).get("name") or "") + (
            "/%s" % (ev.get("client") or {}).get("pid") if (ev.get("client") or {}).get("pid") else ""),
    }


def _escalation_status() -> dict:
    esc = ESCALATION_GETTER() if ESCALATION_GETTER else None
    s = SLA_GETTER() if SLA_GETTER else None
    return {"escalation": esc.state() if esc else None, "sla": s.status() if s else None}


def start(port: int, store_getter: Callable, posture_getter: Callable, token: str) -> HTTPServer:
    srv = HTTPServer(("127.0.0.1", int(port)), AdminHandler)
    srv.store_getter = store_getter
    srv.posture_getter = posture_getter
    srv.admin_token = token
    threading.Thread(target=srv.serve_forever, name="safeagents-admin", daemon=True).start()
    return srv


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>safeagents review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#262b36;--fg:#e6e8ee;--dim:#8b93a7;--block:#e5484d;--flag:#f5a524;--allow:#30a46c;--acc:#6e8efb}
*{box-sizing:border-box}body{margin:0;font:13px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line)}
header h1{font-size:14px;margin:0;font-weight:600}#stats{color:var(--dim)}#posture{padding:2px 8px;border-radius:10px;font-weight:600}
.observe{background:#1d3b2a;color:#7ee2a8}.lockdown{background:#4a1d1f;color:#ff9b9e}
nav{display:flex;gap:4px;padding:8px 16px}nav button,.btn{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer}
nav button.on{border-color:var(--acc);color:#fff}input{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
main{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:12px;padding:0 16px 16px}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:5px 6px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--dim);font-weight:500}tr:hover td{background:#1c2029;cursor:pointer}tr.sel td{background:#222838}
.d-block{color:var(--block)}.d-flag{color:var(--flag)}.d-allow{color:var(--allow)}.mono{font-family:ui-monospace,Consolas,monospace}
#detail{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;min-height:200px;overflow:auto;max-height:calc(100vh - 120px)}
pre{white-space:pre-wrap;word-break:break-all;background:#0b0d11;border:1px solid var(--line);border-radius:6px;padding:8px;max-height:280px;overflow:auto}
.act{display:flex;gap:6px;margin:8px 0}.btn.allow{border-color:var(--allow)}.btn.block{border-color:var(--block)}
#auth{padding:24px 16px}.dim{color:var(--dim)}
#esc{margin:8px 16px;padding:10px 12px;border-radius:8px;border:1px solid var(--line);background:var(--panel);display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#esc.engaged{border-color:var(--block)}#esc b{font-weight:600}
</style></head><body>
<header><h1>safeagents review</h1><span id="posture"></span><span id="stats"></span></header>
<div id="auth" hidden>Paste the admin token (open via <span class="mono">open_safeagents_admin.ps1</span>):
 <input id="tok" size="50" type="password"> <button class="btn" id="tokgo">Use</button> <span id="autherr" class="d-block"></span></div>
<div id="esc" hidden></div>
<nav id="tabs"></nav>
<main><div><input id="q" placeholder="filter: hash, event uuid, profile" size="40"><table><thead><tr>
<th>updated</th><th>disposition</th><th>source</th><th>pre/post</th><th>waf</th><th>agent</th><th>profile</th><th>hash</th></tr></thead>
<tbody id="rows"></tbody></table></div><div id="detail" class="dim">Select an event.</div></main>
<script>
"use strict";
const V=["bans","flags","attachments","conflicts","operator","recent"];let view="bans",cur=null;
// Token arrives in the URL fragment (never sent to the server or logged), then moves to sessionStorage.
(function(){const m=location.hash.match(/token=([^&]+)/);if(m){sessionStorage.setItem("sa_tok",decodeURIComponent(m[1]));history.replaceState(null,"",location.pathname);}})();
const tok=()=>sessionStorage.getItem("sa_tok")||"";
async function api(path,opt){opt=opt||{};opt.headers=Object.assign({"X-Safeagents-Admin-Token":tok()},opt.headers||{});
 const r=await fetch(path,opt);if(r.status===401){document.getElementById("auth").hidden=false;if(tok())document.getElementById("autherr").textContent="That token was not accepted: run open_safeagents_admin.ps1 and paste what it copies.";throw new Error("auth");}return r.json();}
const esc=s=>String(s==null?"":s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const ts=t=>t?new Date(t*1000).toLocaleString():"";
function tabs(){const n=document.getElementById("tabs");n.innerHTML="";V.forEach(v=>{const b=document.createElement("button");b.textContent=v;if(v===view)b.className="on";b.onclick=()=>{view=v;tabs();load();};n.appendChild(b);});}
async function stats(){const s=await api("/api/stats");const p=(s.posture||{}).mode||"?";const pe=document.getElementById("posture");pe.textContent=p;pe.className=p;
 const st=s.store||{};const at=s.attachments||{};document.getElementById("stats").textContent=`${st.events||0} events · ${st.banned_hashes||0} banned · ${st.pinned_bans||0} pinned · zvec ${st.zvec?"on":"off"}`+((st.degraded||[]).length?" · degraded":"")+(s.attachments?` · ${at.attachments||0} attachments (${at.stored||0} sealed, ${at.malware||0} malware)`:"");}
async function load(){const q=encodeURIComponent(document.getElementById("q").value||"");const d=await api(`/api/events?view=${view}&q=${q}`);const tb=document.getElementById("rows");tb.innerHTML="";
 d.events.forEach(e=>{const tr=document.createElement("tr");if(cur===e.hash)tr.className="sel";
  tr.innerHTML=`<td>${esc(ts(e.updated))}</td><td class="d-${esc(e.disposition)}">${esc(e.disposition||e.state)}${e.banned?" ⛔":""}</td><td>${esc(e.source)}</td><td>${esc(e.pre)}/${esc(e.post)}${e.degraded?" (degraded)":""}</td><td>${esc(e.waf)}</td><td>${esc(e.client)}</td><td>${esc(e.profile)}</td><td class="mono">${esc((e.hash||"").slice(0,12))}</td>`;
  tr.onclick=()=>show(e.hash);tb.appendChild(tr);});
 if(!d.events.length)tb.innerHTML=`<tr><td colspan="8" class="dim">nothing in “${esc(view)}”</td></tr>`;}
async function show(h){cur=h;const d=await api(`/api/event/${h}`);const r=d.record||{};const el=document.getElementById("detail");el.className="";
 el.innerHTML=`<div class="mono">${esc(h)}</div><div>event ${esc(r.event_uuid)} · <b class="d-${esc(r.disposition)}">${esc(r.disposition)}</b> (${esc(r.verdict_source)})${d.banned?" · <b class=d-block>BANNED</b>":""}</div>
 <div class="act"><input id="note" placeholder="note (why)" size="30"><button class="btn allow" id="a">Allow / unban</button><button class="btn block" id="b">Confirm block</button></div>
 ${attTable(d.attachments||[])}
 <h4>Excerpt</h4><pre>${esc(d.excerpt||"(no excerpt stored: allow verdicts and secret-guard hits are not kept)")}</pre>
 <h4>Evidence</h4><pre>${esc(JSON.stringify(r.evidence||{},null,1))}</pre>
 <h4>History (${(d.history||[]).length})</h4><pre>${esc((d.history||[]).map(x=>`${ts(x.updated||x.ts)}  ${x.state}  ${x.disposition||""}  ${x.verdict_source||""}${x.prior_disposition?"  (was "+x.prior_disposition+")":""}`).join("\n"))}</pre>
 ${(r.conflicting_verdicts||[]).length?`<h4>Dissenting verdicts</h4><pre>${esc(JSON.stringify(r.conflicting_verdicts,null,1))}</pre>`:""}`;
 document.getElementById("a").onclick=()=>act(h,"allow");document.getElementById("b").onclick=()=>act(h,"block");}
function attTable(list){if(!list.length)return "";
 return `<h4>Attachments &amp; URIs (${list.length})</h4><table><thead><tr><th>kind</th><th>type</th><th>size</th><th>scans</th><th>sha256 / uri</th><th></th></tr></thead><tbody>`+
 list.map(a=>{const sc=(a.scans||[]).map(s=>`${s.engine}:${s.result}${(s.rules||[]).length?"("+s.rules.join(",")+")":""}`).join(" ");
  const bad=(a.scans||[]).some(s=>s.malware);const sus=a.executable||a.mime_mismatch||(a.flags||[]).length;
  const typ=a.kind==="url"?(a.flags||[]).join(","):`${a.mime_declared||"?"} → ${a.mime_sniffed||"?"}`;
  return `<tr><td>${esc(a.kind)}</td><td class="${bad?"d-block":sus?"d-flag":""}">${esc(typ)}</td><td>${esc(a.size||"")}</td><td class="${bad?"d-block":""}">${esc(sc||"-")}${a.stored?" 🔒":""}</td><td class="mono">${esc(a.kind==="url"?a.uri:(a.sha256||"").slice(0,16))}</td><td><button class="btn" data-rescan="${esc(a.sha256)}">rescan</button></td></tr>`;}).join("")+`</tbody></table>`;}
document.addEventListener("click",async ev=>{const sha=ev.target&&ev.target.getAttribute&&ev.target.getAttribute("data-rescan");if(!sha)return;
 ev.target.textContent="…";const r=await api("/api/rescan",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sha256:sha})});
 ev.target.textContent=r.malware?"MALWARE":(r.error?"n/a":"clean");if(cur)show(cur);});
async function act(h,a){const note=document.getElementById("note").value;if(a==="allow"&&!confirm("Allow these exact bytes?\n\nFuture identical requests skip the judge in lockdown."))return;
 const d=await api("/api/action",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({hash:h,action:a,note:note})});
 if(d.step_up){window.open(d.step_up.authorize_url,"_blank","noopener");alert("Releasing a blocked call needs a PayPal sandbox login. Finish it in the new tab, then refresh.");return;}
 if(d.error){alert(d.error);return;}await stats();await load();await show(h);}
document.getElementById("tokgo").onclick=()=>{sessionStorage.setItem("sa_tok",document.getElementById("tok").value.trim());document.getElementById("auth").hidden=true;boot();};
document.getElementById("q").oninput=()=>load();
async function escal(){const d=await api("/api/escalation");const e=d.escalation||{},s=d.sla||{},el=document.getElementById("esc");
 const cal=(s.calibration||{}),cur=s.current;let sl="";
 if(cur)sl=`SLA: ${(cur.cells||"?")} cells @ alpha ${esc(cur.alpha)}, delta ${esc(cur.delta)} (${esc(cur.pairs)} pairs)`;
 else if(cal.state&&cal.state!=="idle")sl=`SLA: ${esc(cal.state)}${cal.stage?" "+esc(cal.stage):""}${cal.scored_rows!=null?" · "+cal.scored_rows+" scored":""}${cal.install?" · install "+esc(cal.install):""}`;
 else sl="SLA: none";
 let msg="",btn="";const st=e.state||"off";
 if(st==="engaged"){msg=`<b>Escalated lockdown</b> (${esc(e.engaged_by)}) · back to observe in ${Math.ceil((e.remaining_s||0)/60)} min unless another injection`;
  btn=`<button class="btn" data-esc="release">Release now</button>`;}
 else msg=`escalation: <b>${esc(st)}</b> · cooldown ${Math.round((e.cooldown_s||0)/60)} min`;
 el.className=st;el.hidden=false;el.innerHTML=`${msg} ${btn} <span class="dim">${sl}</span>`;}
document.addEventListener("click",async ev=>{const a=ev.target&&ev.target.getAttribute&&ev.target.getAttribute("data-esc");if(!a)return;
 await api("/api/escalation",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action:a})});await escal();await stats();});
async function boot(){tabs();try{await stats();await escal();await load();}catch(e){}}
boot();setInterval(()=>{if(tok()){stats().catch(()=>{});escal().catch(()=>{});}},5000);
</script></body></html>
"""
