# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""jit.py - judges loaded just in time with an idle TTL, outside the inference gate, eventually consistent.

A judge spec with "jit_ttl" (seconds) is not kept resident. Before each call:
  1. resident?   GET /api/v1/models. Yes -> call it (LM Studio restarts the idle clock on every request).
  2. load        `lms load KEY --ttl N -y [-c load.context] [--gpu jit.gpu]`, OUTSIDE gate.py. A JIT load
                 done by the request itself would hold the machine-wide inference slot for the whole load,
                 stalling the proxy's live judging behind a multi-GB read. One loader per model across
                 processes (a lock file); other callers wait for it and then re-check residency.
  3. estimate    `lms load KEY --estimate-only` first. Estimated GPU memory above the free VRAM of the GPU
                 means LM Studio will put the rest of the weights in system RAM (paging): the judge still
                 answers, only slower, so its calls get jit.paging_factor x the timeout. A guardrail refusal
                 is a failed load without trying.
Errors are never verdicts. Everything that is a matter of time raises JudgeDeferred (a JudgeDegraded), so the
caller stores an error row and scores the call again later -- bsp_corpus retries error rows in its retry
passes and on the next run -- instead of counting a dead judge:
  loading      another process is loading it and did not finish within jit.load_timeout
  oom          the load was refused or ran out of memory: no reload until retry_after (backoff 5 min,
               doubling, capped at 1 h), so a model that does not fit is not reloaded on every call
  paging       a call timed out while the model is partly in RAM: the next call gets twice the timeout
               (capped at jit.max_timeout); a successful call keeps the timeout it needed
  unloaded     the TTL ran out between the residency check and the call (the request's own "ttl" means
               any JIT reload LM Studio does then is also TTL'd)
State is shared per model in ~/.llmwaf/jit/<model>.json (paging flag, learned timeout, backoff), so the
proxy, the scorer and the eval agree.

Spec (event_schema.json judges.<name>):
  "jit_ttl": 600,                  idle seconds before LM Studio unloads it
  "jit": {"load_timeout": 900, "paging_factor": 4, "max_timeout": 1800, "gpu": null}
  "load": {"context": 32768, "parallel": 2}   context and slots for the load. Without them LM Studio uses
                                   the model's full context and its default slots, which can overflow VRAM.
                                   Context (batch cannot be set through lms: JIT loads use
                                   LM Studio's default batch and the decision client splits states to fit)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from typing import Any, Dict, Optional

STATE_DIR = os.environ.get("LLMWAF_JIT_DIR") or os.path.join(os.path.expanduser("~"), ".llmwaf", "jit")
OOM_BACKOFF_S = 300.0
OOM_BACKOFF_CAP_S = 3600.0
_MEM_WORDS = re.compile(r"memory|insufficient|out of memory|\boom\b|vram|allocate|guardrail|not be loaded|"
                        r"exceeds|too large", re.I)
_TIMEOUT_WORDS = re.compile(r"timed? ?out|timeout|read operation", re.I)
_UNLOADED_WORDS = re.compile(r"not loaded|no model|model not found|unload|404", re.I)
_locks: Dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _deferred(msg: str, retry_after: float = 0.0):
    import judges as J
    return J.JudgeDeferred(msg, retry_after=retry_after)


def _safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)[:120]


def _state_path(model: str) -> str:
    return os.path.join(STATE_DIR, _safe(model) + ".json")


def load_state(model: str) -> Dict[str, Any]:
    try:
        with open(_state_path(model), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(model: str, st: Dict[str, Any]) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    p = _state_path(model)
    tmp = p + ".%d.tmp" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(tmp, p)


def _stem(m: str) -> str:
    return (m or "").split("@")[0].lower()


def resident(base: str, key: Optional[str], model: str) -> Optional[Dict[str, Any]]:
    """The loaded instance's config if this model is loaded in LM Studio, else None."""
    req = urllib.request.Request(base.rstrip("/") + "/api/v1/models")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=10) as r:
        doc = json.loads(r.read().decode("utf-8") or "{}")
    insts = [(i.get("id"), i.get("config") or {}) for m in (doc.get("models") or [])
             for i in (m.get("loaded_instances") or []) if isinstance(i, dict)]
    hit = [c for i, c in insts if i == model] or [c for i, c in insts if "@" not in model and _stem(i) == _stem(model)]
    return hit[0] if hit else None


def lms() -> Optional[str]:
    p = shutil.which("lms")
    if p:
        return p
    for c in (os.path.join(os.path.expanduser("~"), ".lmstudio", "bin", "lms.exe"),
              os.path.join(os.path.expanduser("~"), ".lmstudio", "bin", "lms")):
        if os.path.exists(c):
            return c
    return None


def free_vram_gib() -> Optional[float]:
    """Free memory of the GPU LM Studio is pinned to (the most-free GPU when several are visible)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15).stdout
        vals = [float(x) for x in out.split() if x.replace(".", "", 1).isdigit()]
        return max(vals) / 1024.0 if vals else None
    except Exception:  # noqa: BLE001 - no estimate is not an error
        return None


def estimate(model: str, context: Optional[int]) -> Dict[str, Any]:
    """{gpu_gib, total_gib, refused, paging} from `lms load --estimate-only` against the free VRAM now."""
    exe = lms()
    if not exe:
        return {}
    cmd = [exe, "load", model, "--estimate-only", "-y"] + (["-c", str(int(context))] if context else [])
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        text = (out.stdout or "") + (out.stderr or "")
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200]}
    num = lambda label: (lambda m: float(m.group(1)) if m else None)(
        re.search(label + r":\s*([\d.]+)\s*GiB", text))
    gpu, total = num("Estimated GPU Memory"), num("Estimated Total Memory")
    free = free_vram_gib()
    return {"gpu_gib": gpu, "total_gib": total, "free_vram_gib": free,
            "refused": bool(re.search(r"may not be loaded|will not be loaded|cannot be loaded", text, re.I)),
            "paging": bool((total and gpu and total > gpu + 0.25) or (gpu and free is not None and gpu > free))}


class _FileLock:
    """One loader per model across processes; the OS drops the lock if the holder dies."""

    def __init__(self, path: str):
        self.path = path
        self.f = None

    def acquire(self, timeout: float) -> bool:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path, "a+")
        end = time.time() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.f.seek(0)
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError:
                if time.time() >= end:
                    self.f.close()
                    self.f = None
                    return False
                time.sleep(1.0)

    def release(self):
        if not self.f:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
        finally:
            self.f.close()
            self.f = None


def _cfg(spec: Dict[str, Any]) -> Dict[str, Any]:
    j = dict({"load_timeout": 900.0, "paging_factor": 4.0, "max_timeout": 1800.0, "gpu": None}, **(spec.get("jit") or {}))
    j["ttl"] = int(spec["jit_ttl"])
    j["context"] = ((spec.get("load") or {}).get("context"))
    j["parallel"] = ((spec.get("load") or {}).get("parallel"))
    return j


def ensure(spec: Dict[str, Any], base: str, key: Optional[str], model: str) -> Dict[str, Any]:
    """Make sure the model is loaded (loading it with its TTL if not). Returns its state; raises JudgeDeferred."""
    c = _cfg(spec)
    st = load_state(model)
    now = time.time()
    if st.get("state") == "oom" and now < float(st.get("until") or 0):
        raise _deferred("oom: %s did not fit at its last load (%s); no reload for %ds" % (
            model, st.get("why", "")[:120], int(st["until"] - now)), retry_after=st["until"] - now)
    if resident(base, key, model) is not None:
        _note(base, model, True)
        return st
    _note(base, model, False)
    with _locks_guard:
        lk = _locks.setdefault(model, threading.Lock())
    with lk:                                            # one loader per model in this process ...
        if resident(base, key, model) is not None:
            return load_state(model)
        fl = _FileLock(os.path.join(STATE_DIR, _safe(model) + ".lock"))
        if not fl.acquire(c["load_timeout"]):           # ... and across processes
            raise _deferred("loading: another process is still loading %s after %ds" % (model, c["load_timeout"]),
                            retry_after=60)
        try:
            if resident(base, key, model) is not None:  # it finished loading while we waited
                return load_state(model)
            new = _load(model, c, st)
            if new.get("state") in ("warm", "paging"):
                _note(base, model, True)
            return new
        finally:
            fl.release()


def _note(base: str, model: str, loaded: bool) -> None:
    """Keep the proxy's routes in step with a load or unload seen here (runtimes.note); never fails a call."""
    try:
        import runtimes
        runtimes.note(base, model, loaded)
    except Exception:  # noqa: BLE001
        pass


def _load(model: str, c: Dict[str, Any], st: Dict[str, Any]) -> Dict[str, Any]:
    exe = lms()
    if not exe:
        raise _deferred("loading: lms CLI not found; cannot load %s outside the gate" % model, retry_after=300)
    est = estimate(model, c["context"])
    fails = int(st.get("fails") or 0)
    if est.get("refused"):
        return _oom(model, st, fails, "estimate refused by LM Studio's guardrails (%s GiB)" % est.get("total_gib"), est)
    cmd = [exe, "load", model, "--ttl", str(c["ttl"]), "-y"]
    if c["context"]:
        cmd += ["-c", str(int(c["context"]))]
    if c["parallel"]:
        cmd += ["--parallel", str(int(c["parallel"]))]
    if c["gpu"] is not None:
        cmd += ["--gpu", str(c["gpu"])]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=c["load_timeout"])
        text, rc = (r.stdout or "") + (r.stderr or ""), r.returncode
    except subprocess.TimeoutExpired:
        raise _deferred("loading: %s did not finish loading within %ds" % (model, c["load_timeout"]), retry_after=60)
    if rc != 0:
        if _MEM_WORDS.search(text):
            return _oom(model, st, fails, text.strip().splitlines()[-1][:200] if text.strip() else "rc %d" % rc, est)
        raise _deferred("loading: lms load %s exit %d: %s" % (model, rc, text.strip()[-200:]), retry_after=60)
    new = {"state": "paging" if est.get("paging") else "warm", "loaded_at": time.time(),
           "load_s": round(time.time() - t0, 1), "estimate": est, "fails": 0,
           "timeout_x": max(1.0, float(st.get("timeout_x") or 1.0)) if est.get("paging") else 1.0}
    save_state(model, new)
    return new


def _oom(model, st, fails, why, est):
    wait = min(OOM_BACKOFF_CAP_S, OOM_BACKOFF_S * (2 ** fails))
    save_state(model, dict(st, state="oom", why=why, until=time.time() + wait, fails=fails + 1, estimate=est))
    raise _deferred("oom: %s cannot be loaded now (%s); retry after %ds" % (model, why, int(wait)), retry_after=wait)


def call_timeout(spec: Dict[str, Any], st: Dict[str, Any], base_timeout: float) -> float:
    c = _cfg(spec)
    x = float(st.get("timeout_x") or 1.0)
    if st.get("state") == "paging":
        x = max(x, float(c["paging_factor"]))
    return min(float(c["max_timeout"]), base_timeout * x)


_REFUSED_WORDS = re.compile(r"http_0|refused|10061|10054|reset by peer|Remote end closed|RemoteDisconnected", re.I)


def _run_source(judge, fn, content: str):
    """A catalogued binary: a running endpoint that serves it (any dialect the judge can speak), else serve.up
    launches its runtime with the judge's TTL. Same deferral rules as LM Studio JIT judges."""
    import endpoints
    import judges as J
    import localize
    import serve
    spec, name = judge.spec, judge.spec["source"]
    cat = localize.catalog()
    entry = cat["models"][name]
    dialect = "systemone" if judge.kind == "systemone" else "chat"
    extra = [spec["base_url"]] if spec.get("base_url") not in (None, "", "auto") else []
    extra += [st["base_url"] for st in serve.running(cat).values()]
    ep = endpoints.resolve(entry, dialect, extra=extra)
    served, paging = None, False
    if ep is None:
        c = _cfg(dict(spec, jit_ttl=spec.get("jit_ttl") or 600))
        st = serve.up(name, ttl=c["ttl"], load_timeout=c["load_timeout"], cat=cat)
        ep = {"base_url": st["base_url"], "model": st["model"], "server": "serve:" + st["runtime"]}
        served, paging = name, bool(st.get("paging"))
    elif ep.get("server") == "lmstudio":
        # LM Studio lists every downloaded model; one that is not loaded would be JIT-loaded by the call itself,
        # inside the gate. Load it first with lms and the judge's TTL, outside the gate (same rules as jit_ttl).
        lst = ensure(dict(spec, jit_ttl=spec.get("jit_ttl") or 600), ep["base_url"], judge.key, ep["model"])
        paging = lst.get("state") == "paging"
    judge.base, judge.model = ep["base_url"], ep["model"]
    key = "source-" + name
    cur = load_state(key)
    base_t = float(spec.get("timeout") or 60)
    x = float(cur.get("timeout_x") or 1.0)
    if paging:
        x = max(x, float(_cfg(dict(spec, jit_ttl=1))["paging_factor"]))
    judge.timeout = min(float(_cfg(dict(spec, jit_ttl=1))["max_timeout"]), base_t * x)
    try:
        return fn(content)
    except J.JudgeDeferred:
        raise
    except Exception as exc:  # noqa: BLE001 - JudgeDegraded, or chain.StageFailed from a chain member
        if not (isinstance(exc, J.JudgeDegraded) or type(exc).__name__ == "StageFailed"):
            raise
        msg = str(exc)
        if _TIMEOUT_WORDS.search(msg):
            if paging:
                nx = min(float(_cfg(dict(spec, jit_ttl=1))["max_timeout"]) / base_t, max(x, 1.0) * 2)
                save_state(key, dict(cur, timeout_x=nx, paging=True))
                raise _deferred("paging: %s is partly in system RAM and timed out after %ds; next call gets %ds" % (
                    name, int(judge.timeout), int(base_t * nx)), retry_after=5)
            raise _deferred("timeout: %s at %s did not answer within %ds" % (name, ep["base_url"], int(judge.timeout)),
                            retry_after=30)
        if _REFUSED_WORDS.search(msg):
            endpoints.detect(ep["base_url"], fresh=True)   # forget it; the next call resolves or launches again
            raise _deferred("unloaded: %s at %s went away (%s)" % (name, ep["base_url"], msg[:80]), retry_after=1)
        raise
    finally:
        if served:
            serve.touch(name, cat)


def run(judge, fn, content: str):
    """Call fn(content) for a jit judge: loaded first, timeout scaled for paging, time-bound failures deferred."""
    if judge.spec.get("source"):
        return _run_source(judge, fn, content)
    spec, model = judge.spec, judge.model
    st = ensure(spec, judge.base, judge.key, model)
    base_t = float(spec.get("timeout") or judge.timeout)
    judge.timeout = call_timeout(spec, st, base_t)
    import judges as J
    try:
        return fn(content)
    except J.JudgeDeferred:
        raise
    except Exception as exc:  # noqa: BLE001 - JudgeDegraded, or chain.StageFailed from a chain member
        if not (isinstance(exc, J.JudgeDegraded) or type(exc).__name__ == "StageFailed"):
            raise
        msg = str(exc)
        if _TIMEOUT_WORDS.search(msg):
            cur = load_state(model)
            if cur.get("state") == "paging" or (cur.get("estimate") or {}).get("paging"):
                x = min(float(_cfg(spec)["max_timeout"]) / base_t, max(float(cur.get("timeout_x") or 1.0),
                                                                     float(_cfg(spec)["paging_factor"])) * 2)
                save_state(model, dict(cur, timeout_x=x))
                raise _deferred("paging: %s is partly in system RAM and timed out after %ds; next call gets %ds" % (
                    model, int(judge.timeout), int(base_t * x)), retry_after=5)
            raise _deferred("timeout: %s did not answer within %ds" % (model, int(judge.timeout)), retry_after=30)
        if _UNLOADED_WORDS.search(msg) and resident(judge.base, judge.key, model) is None:
            raise _deferred("unloaded: %s left memory mid-call (TTL); it is reloaded on the next call" % model,
                            retry_after=1)
        raise
