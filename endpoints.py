# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""endpoints.py - which running server speaks which API, and which of them already serves a given model binary.

detect(base) probes without running inference (GETs, and POSTs of an empty JSON body that a server rejects before
it would touch a model -- outside gate.py, which only gates real inference):
  chat          POST /v1/chat/completions       OpenAI chat (llama.cpp, LM Studio, vLLM, Ollama, ...)
  completions   POST /v1/completions            OpenAI completions
  messages      POST /v1/messages               Anthropic messages
  gemini        GET  /v1beta/models             Gemini generateContent (models/<id>:generateContent)
  systemone     POST /v1/systemone              decision models (LM Studio decision type, Clef-2 head server)
  embedding     POST /embedding                 llama.cpp per-token hidden states (a backbone, not a judge)
and the server family: llama.cpp (/props), lmstudio (/api/v1/models), ollama (/api/tags), or openai-compatible.
A route counts as present when the server answers it with anything but 404/405/501 (400, 401, 422, 500 all mean
"I have this route, your request was bad"; llama.cpp answers 501 for /v1/systemone on a model that is not a
decision model, and for /embedding without --embeddings).

serving(info, entry) -> the id this server uses for the catalogued binary, or None. llama.cpp: /props model_path
ends in the GGUF's file name. LM Studio: a model key equal to the binary's id, and of type "decision" when the
dialect needed is systemone (LM Studio lists a GGUF it cannot run as a decision model as a plain "llm").
Everything else: an id in /v1/models (or Gemini's models/<id>) equal to the binary's id, case and @/- folded.

resolve(entry, dialect) -> {base_url, model, dialect, server} from the first candidate that serves it, else None
(serve.py then launches the model's runtime). Candidates: the judge's own base_url, LLMWAF_ENDPOINTS (comma list),
OPENAI_BASE_URL, ANTHROPIC_BASE_URL, GOOGLE_GEMINI_BASE_URL, then localize.json "endpoints".
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:   # siblings, also under python -I
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DIALECT_ROUTES = {"chat": ("POST", "/v1/chat/completions"), "completions": ("POST", "/v1/completions"),
                  "messages": ("POST", "/v1/messages"), "systemone": ("POST", "/v1/systemone"),
                  "embedding": ("POST", "/embedding"), "embeddings": ("POST", "/v1/embeddings"),
                  "responses": ("POST", "/v1/responses"), "lmstudio_chat": ("POST", "/api/v1/chat")}
TEXT_DIALECTS = ("chat", "completions", "messages", "gemini")
# The load settings bound with a runtime: changing any of them is drift, like a changed file.
LOAD_KEYS = ("context_length", "parallel", "flash_attention", "offload_kv_cache_to_gpu", "eval_batch_size")
_CACHE: Dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()
CACHE_S = 30.0


def _req(method: str, url: str, key: Optional[str], body: Optional[bytes] = None, timeout: float = 3.0):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
        h["x-api-key"] = key
    r = urllib.request.Request(url, data=body, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read()
            try:
                return resp.status, json.loads(raw.decode("utf-8", "replace") or "{}")
            except ValueError:
                return resp.status, {}
    except urllib.error.HTTPError as e:
        return e.code, {}
    except Exception:  # noqa: BLE001 - refused, timeout: not there
        return 0, {}


def loopback(base: str) -> bool:
    """Local keys (LM Studio's) are only ever sent to this machine's own servers."""
    import urllib.parse
    return (urllib.parse.urlsplit(base).hostname or "") in ("127.0.0.1", "localhost", "::1")


def _key_for(base: str) -> Optional[str]:
    if not loopback(base):
        return None
    try:
        import systemone_client as sc
        return sc.resolve_api_key(None)
    except Exception:  # noqa: BLE001
        return None


def detect(base: str, key: Optional[str] = None, fresh: bool = False) -> Dict[str, Any]:
    base = base.rstrip("/")
    with _CACHE_LOCK:
        hit = _CACHE.get(base)
        if hit and not fresh and time.time() - hit["at"] < CACHE_S:
            return hit
    key = key if key is not None else _key_for(base)
    info: Dict[str, Any] = {"base_url": base, "up": False, "server": None, "dialects": [], "models": [],
                            "model_path": None, "lmstudio": {}, "at": time.time()}
    st_m, models = _req("GET", base + "/v1/models", key)
    st_p, props = _req("GET", base + "/props", key)
    st_l, lms = _req("GET", base + "/api/v1/models", key)
    st_o, tags = _req("GET", base + "/api/tags", key)
    st_g, gem = _req("GET", base + "/v1beta/models", key)
    info["up"] = any(s not in (0,) for s in (st_m, st_p, st_l, st_o, st_g))
    if not info["up"]:
        with _CACHE_LOCK:
            _CACHE[base] = info
        return info
    if st_p == 200 and ("default_generation_settings" in props or "build_info" in props or "model_path" in props):
        info["server"] = "llama.cpp"
        info["model_path"] = props.get("model_path")
        info["build"] = props.get("build_info")
        gen = props.get("default_generation_settings") or {}
        info["loaded"] = [{"id": os.path.basename(props.get("model_path") or "") or None, "engine": "llama.cpp",
                           "context_length": gen.get("n_ctx"), "parallel": props.get("total_slots")}]
    elif st_l == 200 and isinstance(lms.get("models"), list):
        info["server"] = "lmstudio"
        info["lmstudio"] = {m.get("key"): {"type": m.get("type"),
                                           "loaded": bool(m.get("loaded_instances"))}
                            for m in lms["models"] if isinstance(m, dict) and m.get("key")}
        info["loaded"] = sorted(({"id": inst.get("id"), "engine": inst.get("engine"),
                                  "quant": (m.get("quantization") or {}).get("name"),
                                  **{k: (inst.get("config") or {}).get(k) for k in LOAD_KEYS}}
                                 for m in lms["models"] if isinstance(m, dict)
                                 for inst in (m.get("loaded_instances") or []) if isinstance(inst, dict)),
                                key=lambda x: str(x.get("id")))
    elif st_o == 200 and isinstance(tags.get("models"), list):
        info["server"] = "ollama"
    else:
        info["server"] = "openai-compatible"
    if st_m == 200:
        info["models"] += [m.get("id") for m in (models.get("data") or []) if isinstance(m, dict) and m.get("id")]
    if st_g == 200 and isinstance(gem.get("models"), list):
        info["dialects"].append("gemini")
        info["models"] += [str(m.get("name", "")).split("/", 1)[-1] for m in gem["models"] if isinstance(m, dict)]
    for d, (method, path) in DIALECT_ROUTES.items():
        st, _ = _req(method, base + path, key, body=b"{}")
        if st not in (0, 404, 405, 501):     # 501: the route exists, but not for this model / these flags
            info["dialects"].append(d)
    with _CACHE_LOCK:
        _CACHE[base] = info
    return info


def _fold(s: str) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def serving(info: Dict[str, Any], entry: Dict[str, Any], dialect: str) -> Optional[str]:
    """The id this server serves the catalogued binary under, if it serves it in this dialect; else None."""
    if not info.get("up") or dialect not in info.get("dialects", []):
        return None
    import localize
    want = localize.model_id(entry["gguf"])
    if info["server"] == "llama.cpp":
        mp = os.path.basename(str(info.get("model_path") or "").replace("\\", "/")).lower()
        if mp and mp == os.path.basename(entry["gguf"]).lower():
            return (info.get("models") or [want])[0]
        return None
    if info["server"] == "lmstudio":
        for k, m in (info.get("lmstudio") or {}).items():
            if _fold(k) == _fold(want) or (_fold(k) == _fold(want.split("@")[0]) and "@" not in k):
                if dialect == "systemone" and m.get("type") != "decision":
                    return None                          # LM Studio cannot run it as a decision model
                return k
        return None
    for mid in info.get("models") or []:
        if _fold(mid) == _fold(want):
            return mid
    return None


def candidates(extra: Optional[List[str]] = None) -> List[str]:
    out: List[str] = []
    for c in (extra or []) + (os.environ.get("LLMWAF_ENDPOINTS") or "").split(","):
        if c and c != "auto":
            out.append(c.strip())
    for env in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL"):
        v = os.environ.get(env)
        if v:
            out.append(v.rstrip("/").removesuffix("/v1").removesuffix("/v1beta"))
    try:
        import localize
        out += localize.catalog().get("endpoints") or []
    except Exception:  # noqa: BLE001
        pass
    seen, uniq = set(), []
    for c in out:
        c = c.rstrip("/")
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def resolve(entry: Dict[str, Any], dialect: str, extra: Optional[List[str]] = None,
            fresh: bool = False) -> Optional[Dict[str, Any]]:
    """The first running server that serves this binary in this dialect (text dialects: any of them)."""
    want = TEXT_DIALECTS if dialect == "text" else (dialect,)
    for base in candidates(extra):
        info = detect(base, fresh=fresh)
        for d in want:
            mid = serving(info, entry, d)
            if mid:
                return {"base_url": base, "model": mid, "dialect": d, "server": info["server"]}
    return None


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="probe endpoints: dialects, server family, models")
    ap.add_argument("bases", nargs="*")
    a = ap.parse_args(argv)
    for b in a.bases or candidates():
        i = detect(b, fresh=True)
        print("%-28s %-18s up=%s dialects=%s models=%d%s" % (
            b, i["server"], i["up"], ",".join(i["dialects"]) or "-", len(i["models"]),
            (" model_path=" + os.path.basename(str(i["model_path"]))) if i.get("model_path") else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
