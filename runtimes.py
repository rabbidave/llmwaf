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
    candidates: Dict[str, List[str]] = {}
    for loaded_pass in (True, False):
        for b in bound:
            lms = b.get("lmstudio") or {}
            for m in b["models"]:
                loaded = (lms.get(m) or {}).get("loaded", False) if b.get("server") == "lmstudio" else True
                if loaded == loaded_pass:
                    for n in _names(m):
                        routes.setdefault(n, b["base_url"])
                        if b["base_url"] not in candidates.setdefault(n, []):
                            candidates[n].append(b["base_url"])
    path = path or routes_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"written": int(time.time()), "routes": routes, "candidates": candidates,
                   "dialect_probes": sorted(set(endpoints.DIALECT_ROUTES) | {"gemini"}),
                   "runtimes": [{k: b.get(k) for k in ("base_url", "server", "dialects", "models", "loaded", "lmstudio",
                                                       "bom_sha256", "event", "ephemeral") if b.get(k) is not None}
                                for b in bound]}, f, indent=1)
    os.replace(tmp, path)
    return routes


def note(base_url: str, model: str, loaded: bool, server: Optional[str] = None,
         dialects: Optional[List[str]] = None) -> bool:
    """A JIT load or unload seen between polls (jit.py, serve.py): update runtimes.json's routes now, so a
    request goes to the copy that is loaded instead of making LM Studio load a second one. A runtime serve.py
    launched is added as ephemeral (polls keep it; serve.py removes it when it stops). Returns whether
    anything changed. The binding evidence (events, `loaded` settings) is left to the poll."""
    import jit
    path = routes_path()
    lock = jit._FileLock(path + ".lock")
    if not lock.acquire(10.0):
        return False
    try:
        try:
            doc = json.load(open(path, encoding="utf-8"))
        except (OSError, ValueError):
            doc = {"runtimes": []}
        bound = doc.get("runtimes") or []
        base_url = base_url.rstrip("/")
        hit = next((r for r in bound if (r.get("base_url") or "").rstrip("/") == base_url), None)
        if hit is None:
            if not loaded:
                return False
            bound.append({"base_url": base_url, "server": server or "llama.cpp", "dialects": list(dialects or []),
                          "models": [model], "loaded": [], "lmstudio": {}, "bom_sha256": None, "event": None,
                          "ephemeral": True})
        elif hit.get("ephemeral") and not loaded:
            bound.remove(hit)
        elif hit.get("server") == "lmstudio":
            lms = hit.setdefault("lmstudio", {})
            if (lms.get(model) or {}).get("loaded", False) == loaded:
                return False
            lms[model] = dict(lms.get(model) or {}, loaded=loaded)
        else:
            return False
        write_routes(bound, path)
        return True
    finally:
        lock.release()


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
    ephemeral = [r for r in _previous().values() if r.get("ephemeral")]   # serve.py's launches: it removes them
    for r in ephemeral:
        prev.pop(r["base_url"], None)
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
    bound += [r for r in ephemeral if r["base_url"] not in {b["base_url"] for b in bound}]
    for gone in prev.values():                                     # bound before, not answering now
        bind_event(em, {"base_url": gone["base_url"], "server": gone.get("server"), "models": []},
                   {"status": "unreachable"}, anchor, {"kind": "gone", "bom_sha256_was": gone.get("bom_sha256")})
        events += 1
    routes = write_routes(bound)
    return {"ai_bom": exe, "upstream_head": anchor, "runtimes": bound, "routes": len(routes),
            "routes_path": routes_path(), "chain": CHAIN, "events": events}


# ---- 5. do the judges fit what their runtimes loaded? ---------------------------------------------------------
LM_PROMPT_TOKENS = 400            # an LM judge's instructions and options around the chunk (prompt / letters)


def _live_judges(schema_cfg: Optional[dict]) -> List[str]:
    import judges as J
    names: List[str] = []
    for n in list(((schema_cfg or {}).get("phases") or {}).get("judges") or []) + \
            list(((schema_cfg or {}).get("sink") or {}).get("judges") or []):
        try:
            spec = J.resolve(n, schema_cfg)
        except Exception:  # noqa: BLE001
            continue
        for s in (spec.get("stages") or []) if spec.get("kind") == "chain" else [{"judge": n}]:
            if s["judge"] not in names:
                names.append(s["judge"])
    return names


def _loaded_entry(doc: Dict[str, Any], base: str, model: str) -> Optional[Dict[str, Any]]:
    stem = lambda x: os.path.basename(str(x or "")).lower().split("@")[0].replace(".gguf", "")
    for r in doc.get("runtimes") or []:
        if (r.get("base_url") or "").rstrip("/") != base.rstrip("/"):
            continue
        for ld in r.get("loaded") or []:
            if ld.get("id") == model or stem(ld.get("id")) == stem(model) or stem(model) in stem(ld.get("id")):
                return dict(ld, server=r.get("server"))
    return None


def fit_report(schema_cfg: Optional[dict], doc: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """For each live judge stage: does one chunk fit what its runtime loaded?
    Decision models read a chunk in one batch: batch >= chunk + question fits; a smaller batch still works
    (chunks are cut to it, more calls, same coverage) but is reported; below question + 256 it cannot work.
    LM judges (prompt, letters) need context per slot >= chunk + prompt + max_tokens; their chunks are not cut.
    fits None: not loaded now, endpoint resolved per call, or the runtime does not report the number."""
    import judges as J
    import chain as C
    import systemone_client as sc
    doc = doc if doc is not None else (_routes_doc() or {})
    q_tokens = -(-len(json.dumps(C.QUESTION)) // 4)
    out = []
    for name in _live_judges(schema_cfg):
        spec = J.resolve(name, schema_cfg)
        ct, mc = int(spec.get("chunk_tokens") or 3000), int(spec.get("max_chunks") or sc.MAX_CHUNKS)
        r: Dict[str, Any] = {"judge": name, "kind": spec.get("kind"), "chunk_tokens": ct, "max_chunks": mc,
                             "reads_tokens": ct * mc, "fits": None}
        base, model = spec.get("base_url"), spec.get("model")
        ld = _loaded_entry(doc, base, model) if base and base != "auto" and model else None
        if not base or base == "auto":
            r["why"] = "endpoint resolved per call (%s)" % (spec.get("source") or "auto")
        elif ld is None:
            r["why"] = "not loaded now; checked when it is"
        elif spec.get("kind") == "systemone":
            batch = sc.reported_batch(base, model) if ld.get("server") == "lmstudio" else None
            r.update(limit="batch", limit_tokens=batch, need_tokens=ct + q_tokens)
            if batch is None:
                r["why"] = "the runtime does not report its batch; chunks are cut when it names it in an error"
            elif batch >= ct + q_tokens:
                r.update(fits=True)
            elif batch >= q_tokens + 256:
                r.update(fits=True, why="batch %d < chunk + question: chunks cut to the batch, %d calls per %d "
                                        "tokens instead of 1" % (batch, -(-(ct + q_tokens) // batch), ct))
            else:
                r.update(fits=False, why="batch %d cannot hold the question (%d tokens) and any chunk" % (batch, q_tokens))
        else:
            ctx, par = ld.get("context_length"), max(1, int(ld.get("parallel") or 1))
            slot = (ctx // par if ld.get("server") == "lmstudio" else ctx) if ctx else None   # llama.cpp: per slot
            need = ct + LM_PROMPT_TOKENS + int(spec.get("max_tokens") or 4)
            r.update(limit="context per slot", limit_tokens=slot, need_tokens=need)
            if slot is None:
                r["why"] = "the runtime does not report its context"
            else:
                r["fits"] = slot >= need
                if not r["fits"]:
                    r["why"] = "context %d per slot < chunk + prompt + max_tokens (%d)" % (slot, need)
        out.append(r)
    return out


class Poller:
    """In the proxy: every `runtimes.poll_s` seconds, re-validate every bound runtime against its BOM digest and
    model list. Only drift (changed, new, gone) is evidence; an unchanged runtime keeps its event. 0 = off."""

    def __init__(self, schema_cfg: Optional[dict]):
        rc = (schema_cfg or {}).get("runtimes") or {}
        self.cfg, self.every = schema_cfg, float(rc.get("poll_s") or 0)
        self.bom = bool(rc.get("bom", True))
        self.last: Dict[str, Any] = {}
        self.fit: List[Dict[str, Any]] = []

    def run_once(self) -> Dict[str, Any]:
        try:
            r = bind_all(self.cfg, install=False, bom=self.bom, only_changes=True)
            self.last = {"at": int(time.time()), "runtimes": len(r["runtimes"]), "events": r["events"]}
        except Exception as exc:  # noqa: BLE001 - a failed poll is retried next period, never stops the proxy
            self.last = {"at": int(time.time()), "error": type(exc).__name__}
        try:
            self.fit = fit_report(self.cfg)
        except Exception as exc:  # noqa: BLE001
            self.fit = [{"error": type(exc).__name__}]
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
            try:
                self.fit = fit_report(self.cfg)                    # at start too, not only after the first period
            except Exception:  # noqa: BLE001
                pass
            while True:
                time.sleep(self.every)
                self.run_once()
        threading.Thread(target=loop, name="runtimes-poll", daemon=True).start()
        return True


# ---- the proxy side -------------------------------------------------------------------------------------------
_ROUTES: Dict[str, Any] = {"mtime": None, "doc": None, "path": None}



# The API a request path speaks, as binding names it (endpoints.DIALECT_ROUTES).
API_DIALECT = {"/v1/chat/completions": "chat", "/v1/completions": "completions", "/v1/messages": "messages",
               "/v1/responses": "responses", "/v1/embeddings": "embeddings", "/api/v1/chat": "lmstudio_chat"}


class NoRuntime(LookupError):
    """The model is bound, but no runtime serving it answers this API."""


def _routes_doc(routes_file: Optional[str] = None) -> Optional[Dict[str, Any]]:
    path = routes_file or routes_path()
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    if mt != _ROUTES["mtime"] or _ROUTES.get("path") != path:
        try:
            _ROUTES["doc"] = json.load(open(path, encoding="utf-8"))
            _ROUTES["mtime"], _ROUTES["path"] = mt, path
        except (OSError, ValueError):
            return None
    return _ROUTES.get("doc")


def route_for(model: Optional[str], api_path: Optional[str] = None, routes_file: Optional[str] = None) -> Optional[str]:
    """The runtime bound to this model id that serves api_path (a proxied request path), re-read when
    runtimes.json changes. Loaded copies come first. None: the model is not bound; use the default upstream.
    Raises NoRuntime when the model is bound but none of its runtimes answers that API."""
    doc = _routes_doc(routes_file) if model else None
    if not doc:
        return None
    cands = (doc.get("candidates") or {}).get(model)
    if cands is None:                                              # written before candidates existed
        one = (doc.get("routes") or {}).get(model)
        cands = [one] if one else []
    if not cands:
        return None
    want = API_DIALECT.get(api_path or "")
    if want is None or want not in (doc.get("dialect_probes") or []):
        return cands[0]                                            # an API binding never probed: trust the model
    served = {r.get("base_url"): set(r.get("dialects") or []) for r in doc.get("runtimes") or []}
    for b in cands:
        if want in served.get(b, set()):
            return b
    raise NoRuntime("model %s is bound to %s, and none of them answers %s" % (model, ", ".join(cands), api_path))
