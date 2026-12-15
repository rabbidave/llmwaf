# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 llmwaf contributors
"""runtimes.py - `llmwaf start`: find every model runtime on this machine, inventory it, bind it to the proxy.

  1. install   ai-bom (Trusera, CycloneDX) as a uv tool when it is missing
  2. discover  every candidate endpoint (endpoints.candidates(): LLMWAF_ENDPOINTS, OPENAI/ANTHROPIC/GEMINI base
               URLs, localize.json "endpoints") that answers, as endpoints.detect() sees it: server family
               (llama.cpp, lmstudio, ollama, openai-compatible), API dialects, model ids. llmwaf proxies are
               skipped: they front runtimes, they are not one.
  3. scan      `ai-bom scan <dir> -f cyclonedx` over what each runtime serves (a llama.cpp model's folder; the
               runtime's executable folder when the OS reports it). The CycloneDX file is stored by its own
               SHA-256 under <home>/bom/, so the event names the exact inventory without carrying it.
  4. bind      one signed OCSF Software Inventory Info [5020] per runtime on the llmwaf-runtimes chain: the
               runtime, its dialects and models, the BOM digest, and the head of upstream safeagents' journal
               (~/.safeagents/calls.jsonl) when it is hash-chained, so the two chains point at each other.
  5. route     <home>/runtimes.json maps each model id to the runtime serving it; the proxy forwards a request
               for that model there (anything else goes to its default upstream).

Stdlib only. A runtime that cannot be scanned is still bound, and its event says why (bom.status).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from typing import Any, Dict, List, Optional

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import endpoints  # noqa: E402
import ocsf_emit  # noqa: E402

CHAIN = "llmwaf-runtimes"
SCAN_TIMEOUT_S = 180
UPSTREAM_JOURNAL = os.path.join(os.path.expanduser("~"), ".safeagents", "calls.jsonl")


def home() -> str:
    return ocsf_emit.base_dir()


def routes_path() -> str:
    return os.environ.get("LLMWAF_RUNTIMES") or os.path.join(home(), "runtimes.json")


# ---- 1. install --------------------------------------------------------------------------------------------
def ai_bom(install: bool = True) -> Optional[str]:
    """The ai-bom executable, installed with `uv tool install ai-bom` when missing and `install` is set."""
    exe = shutil.which("ai-bom")
    if exe or not install or not shutil.which("uv"):
        return exe
    subprocess.run(["uv", "tool", "install", "ai-bom"], capture_output=True, text=True, timeout=600)
    return shutil.which("ai-bom")


# ---- 2. discover -------------------------------------------------------------------------------------------
def _is_llmwaf(base: str) -> bool:
    try:
        st, body = endpoints._req("GET", base + "/health", None)
        return st == 200 and isinstance(body, dict) and "posture" in body
    except Exception:  # noqa: BLE001
        return False


def discover(extra: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    out = []
    for base in endpoints.candidates(extra):
        info = endpoints.detect(base, fresh=True)
        if info.get("up") and not _is_llmwaf(base):
            out.append(info)
    return out


def _listener_exe(base: str) -> Optional[str]:
    """The executable listening on this loopback port, when the OS will say (platform layer)."""
    port = urllib.parse.urlsplit(base).port
    if not port:
        return None
    try:
        if os.name == "nt":
            ps = ("$c = Get-NetTCPConnection -State Listen -LocalPort %d -ErrorAction SilentlyContinue | "
                  "Select-Object -First 1; if ($c) { (Get-Process -Id $c.OwningProcess).Path }" % port)
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20)
        else:
            r = subprocess.run(["lsof", "-nP", "-iTCP:%d" % port, "-sTCP:LISTEN", "-Fn", "-Fp"],
                               capture_output=True, text=True, timeout=20)
            pid = next((ln[1:] for ln in r.stdout.splitlines() if ln.startswith("p")), None)
            return os.path.realpath("/proc/%s/exe" % pid) if pid and os.path.exists("/proc/%s/exe" % pid) else None
        p = r.stdout.strip()
        return p if p and os.path.isfile(p) else None
    except (OSError, subprocess.SubprocessError):
        return None


def scan_targets(info: Dict[str, Any]) -> List[str]:
    """What to inventory for a runtime: the served model's folder, and the runtime executable's folder."""
    t = []
    mp = info.get("model_path")
    if mp and os.path.exists(mp):
        t.append(os.path.dirname(mp))
    exe = _listener_exe(info["base_url"])
    if exe:
        t.append(os.path.dirname(exe))
    return list(dict.fromkeys(t))


# ---- 3. scan -----------------------------------------------------------------------------------------------
def scan(exe: Optional[str], targets: List[str], bom_dir: str, timeout: float = SCAN_TIMEOUT_S) -> Dict[str, Any]:
    """CycloneDX for each target, merged, stored as <bom_dir>/<sha256>.cdx.json. Never raises."""
    if not exe:
        return {"status": "ai-bom not installed"}
    if not targets:
        return {"status": "nothing to scan (no local model path or executable reported)"}
    comps, errors = [], []
    with tempfile.TemporaryDirectory() as td:
        for i, tgt in enumerate(targets):
            out = os.path.join(td, "%d.json" % i)
            try:
                r = subprocess.run([exe, "scan", tgt, "-f", "cyclonedx", "-o", out, "-q", "--no-color"],
                                   capture_output=True, text=True, timeout=timeout)
                if r.returncode != 0 or not os.path.exists(out):
                    errors.append("exit %d" % r.returncode)
                    continue
                comps += json.load(open(out, encoding="utf-8")).get("components") or []
            except subprocess.TimeoutExpired:
                errors.append("timeout after %ds" % timeout)
            except (OSError, ValueError) as exc:
                errors.append(type(exc).__name__)
    if errors and not comps:
        return {"status": "scan failed: " + "; ".join(errors)}
    comps = canonical(comps)
    doc = {"bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1, "components": comps,
           "metadata": {"tools": [{"name": "ai-bom"}], "properties": [{"name": "llmwaf:targets",
                                                                     "value": json.dumps(targets)}]}}
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    os.makedirs(bom_dir, exist_ok=True)
    path = os.path.join(bom_dir, sha + ".cdx.json")
    if not os.path.exists(path):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, path)
    return {"status": "ok" if not errors else "partial: " + "; ".join(errors), "sha256": sha,
            "components": len(comps), "path": path}


def canonical(comps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """ai-bom gives each component a random bom-ref and no fixed order. The same inventory must have the same
    digest, so a bom-ref becomes the SHA-256 of the component without it, and components are sorted."""
    out = []
    for c in comps:
        c = {k: v for k, v in c.items() if k != "bom-ref"}
        key = json.dumps(c, sort_keys=True, separators=(",", ":"))
        out.append((key, dict(c, **{"bom-ref": "sha256:" + hashlib.sha256(key.encode("utf-8")).hexdigest()})))
    return [c for _k, c in sorted(out, key=lambda kc: kc[0])]


# ---- 4. bind -----------------------------------------------------------------------------------------------
def upstream_head(path: str = UPSTREAM_JOURNAL) -> Optional[Dict[str, Any]]:
    """The last entry's attestation in upstream safeagents' journal, when it is hash-chained."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            last = [ln for ln in f.read().splitlines() if ln.strip()][-1]
        att = json.loads(last).get("attestation") or {}
        fp = (att.get("fingerprint") or {}).get("value")
        return {"journal": path, "uid": att.get("uid"), "fingerprint": fp} if fp else None
    except (OSError, ValueError, IndexError):
        return None


def bind_event(em: ocsf_emit.Emitter, info: Dict[str, Any], bom: Dict[str, Any],
               anchor: Optional[Dict[str, Any]], change: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    now = int(time.time() * 1000)
    e = ocsf_emit._base(em.cfg["version"], 5020, 1, now, 1, "runtimes", bom.get("sha256"))
    sbom: Dict[str, Any] = {"type_id": 99, "type": "CycloneDX AI-BOM (ai-bom)", "created_time": now,
                            "product": {"name": info.get("server") or "unknown", "version": str(info.get("build") or "")}}
    if bom.get("sha256"):
        sbom["uid"] = "sha256:" + bom["sha256"]
    e.update({"activity_name": "Collect", "status_id": 1 if bom.get("status") == "ok" else 99,
              "status": "Success" if bom.get("status") == "ok" else "Other", "status_detail": bom.get("status"),
              "sbom": sbom,
              "actor": {"application": {"name": "llmwaf", "uid": em.authority}},
              "unmapped": {"llmwaf": {"runtime": {"base_url": info["base_url"], "server": info.get("server"),
                                                  "dialects": info.get("dialects") or [],
                                                  "models": info.get("models") or [],
                                                  "loaded": info.get("loaded") or []},
                                      "bom": {k: bom[k] for k in ("sha256", "components") if k in bom},
                                      "upstream_head": anchor}}})
    if change:                                   # a re-validation found drift: what it was bound as before
        e["unmapped"]["llmwaf"]["change"] = change
        e["severity_id"] = 3 if change.get("kind") == "gone" else 2
    return em.emit(e, CHAIN)


def _names(m: str) -> List[str]:
    """The ids a llama.cpp model goes by: its GGUF path, file name, llmwaf id (stem@quant), and LM Studio's key
    (the folder name without -GGUF), so a request in any of those spellings reaches the copy already loaded."""
    if not os.path.isabs(m):
        return [m]
    import localize
    out = [m, os.path.basename(m), localize.model_id(m)]
    folder = os.path.basename(os.path.dirname(m))
    if folder.lower().endswith("-gguf"):
        out.append(folder[:-5].lower())
    return out


def write_routes(bound: List[Dict[str, Any]], path: Optional[str] = None) -> Dict[str, str]:
    """model id -> base_url. A runtime that has the model loaded wins over one that only lists it (LM Studio
    lists everything on disk and would JIT-load a second copy); within each, candidates keep their order."""
    routes: Dict[str, str] = {}
    for loaded_pass in (True, False):
        for b in bound:
            lms = b.get("lmstudio") or {}
            for m in b["models"]:
                loaded = (lms.get(m) or {}).get("loaded", False) if b.get("server") == "lmstudio" else True
                if loaded == loaded_pass:
                    for n in _names(m):
                        routes.setdefault(n, b["base_url"])
    path = path or routes_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"written": int(time.time()), "routes": routes,
                   "runtimes": [{k: b.get(k) for k in ("base_url", "server", "dialects", "models", "loaded", "bom_sha256", "event")}
                                for b in bound]}, f, indent=1)
    os.replace(tmp, path)
    return routes


def _previous(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    try:
        return {r["base_url"]: r for r in json.load(open(path or routes_path(), encoding="utf-8")).get("runtimes") or []}
    except (OSError, ValueError):
        return {}


def bind_all(schema_cfg: Optional[dict], extra: Optional[List[str]] = None, install: bool = True,
             bom: bool = True, journal: str = UPSTREAM_JOURNAL, only_changes: bool = False) -> Dict[str, Any]:
    em = ocsf_emit.get(dict(schema_cfg or {}, ocsf=dict((schema_cfg or {}).get("ocsf") or {}, enabled=True)))
    exe = ai_bom(install) if bom else None
    anchor = upstream_head(journal)
    prev = _previous() if only_changes else {}
    bound, events = [], 0
    for info in discover(extra):
        inv = scan(exe, scan_targets(info), os.path.join(home(), "bom")) if bom else {"status": "skipped (--no-bom)"}
        entry = {"base_url": info["base_url"], "server": info.get("server"), "dialects": info.get("dialects"),
                 "models": info.get("models") or [], "lmstudio": info.get("lmstudio") or {},
                 "loaded": info.get("loaded") or [],
                 "bom_sha256": inv.get("sha256"), "bom": inv, "event": None}
        before = prev.pop(info["base_url"], None)
        change = None
        if only_changes and before:
            if (before.get("bom_sha256") == entry["bom_sha256"] and sorted(before.get("models") or []) == sorted(entry["models"])
                    and (before.get("loaded") or []) == entry["loaded"]):
                entry["event"] = before.get("event")             # re-validated: same inventory, no new event
                bound.append(entry)
                continue
            change = {"kind": "changed", "bom_sha256_was": before.get("bom_sha256"),
                      "models_added": sorted(set(entry["models"]) - set(before.get("models") or []))[:50],
                      "models_removed": sorted(set(before.get("models") or []) - set(entry["models"]))[:50]}
            if (before.get("loaded") or []) != entry["loaded"]:
                change["loaded_was"] = before.get("loaded") or []
        elif only_changes:
            change = {"kind": "new"}
        entry["event"] = bind_event(em, info, inv, anchor, change)["metadata"]["uid"]
        events += 1
        bound.append(entry)
    for gone in prev.values():                                     # bound before, not answering now
        bind_event(em, {"base_url": gone["base_url"], "server": gone.get("server"), "models": []},
                   {"status": "unreachable"}, anchor, {"kind": "gone", "bom_sha256_was": gone.get("bom_sha256")})
        events += 1
    routes = write_routes(bound)
    return {"ai_bom": exe, "upstream_head": anchor, "runtimes": bound, "routes": len(routes),
            "routes_path": routes_path(), "chain": CHAIN, "events": events}


class Poller:
    """In the proxy: every `runtimes.poll_s` seconds, re-validate every bound runtime against its BOM digest and
    model list. Only drift (changed, new, gone) is evidence; an unchanged runtime keeps its event. 0 = off."""

    def __init__(self, schema_cfg: Optional[dict]):
        rc = (schema_cfg or {}).get("runtimes") or {}
        self.cfg, self.every = schema_cfg, float(rc.get("poll_s") or 0)
        self.bom = bool(rc.get("bom", True))
        self.last: Dict[str, Any] = {}

    def run_once(self) -> Dict[str, Any]:
        try:
            r = bind_all(self.cfg, install=False, bom=self.bom, only_changes=True)
            self.last = {"at": int(time.time()), "runtimes": len(r["runtimes"]), "events": r["events"]}
        except Exception as exc:  # noqa: BLE001 - a failed poll is retried next period, never stops the proxy
            self.last = {"at": int(time.time()), "error": type(exc).__name__}
        try:                                                       # the judges' drift, on the same clock
            import drift
            drift.get(self.cfg).append_snapshot()
        except Exception:  # noqa: BLE001
            pass
        return self.last

    def start(self) -> bool:
        if self.every <= 0:
            return False
        import threading

        def loop():
            while True:
                time.sleep(self.every)
                self.run_once()
        threading.Thread(target=loop, name="runtimes-poll", daemon=True).start()
        return True


# ---- the proxy side -------------------------------------------------------------------------------------------
_ROUTES: Dict[str, Any] = {"mtime": None, "routes": {}}



def route_for(model: Optional[str], path: Optional[str] = None) -> Optional[str]:
    """The runtime bound to this model id, re-read when runtimes.json changes. None: use the default upstream."""
    if not model:
        return None
    path = path or routes_path()
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    if mt != _ROUTES["mtime"]:
        try:
            _ROUTES["routes"] = json.load(open(path, encoding="utf-8")).get("routes") or {}
            _ROUTES["mtime"] = mt
        except (OSError, ValueError):
            return None
    return _ROUTES["routes"].get(model)
