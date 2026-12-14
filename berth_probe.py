# SPDX-License-Identifier: Apache-2.0
"""berth_probe.py - GPU state from berthd, attached to each safeagents event.

WHY THIS IS A SNAPSHOT AND NOT A LEASE (checked against berth v0.3.4 source, 2026-12-01):
  * berth leases are engine-lifetime (`berth run` holds the card until the engine exits). LM Studio
    is started outside berth, so a lease taken per request would only wait on / drain the card --
    it would not attribute the request to anything.
  * berth's per-request table (harbor.db `requests`) is filled only from llama-swap's activity
    log, keyed by the ENGINE's own id. For an `lmstudio` engine berth reads /api/v0/models and
    nothing per-request, and no berth interface accepts a caller-supplied id. So berth cannot
    hold our event_uuid; safeagents has to record berth's state against the UUID instead.

What this records per event: berthd's own view of the card at forward time (leases by state,
waiting queue, squatters and their bytes, driver-measured memory, engine up/down, refused
counter). Joinable to harbor.db / berthd.log by timestamp.

POLICY: stdlib only; never raises; never blocks the request path for more than the timeout;
unavailable berth is reported as {"available": false, "error": ...}, never silently omitted.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.request

DEFAULT_URL = "http://127.0.0.1:9797/metrics"   # berth.toml [metrics] listen
DEFAULT_TIMEOUT_S = 0.25
DEFAULT_TTL_S = 2.0                               # berthd polls the card every 2 s

_GAUGES = (
    "berth_leases",
    "berth_waiting",
    "berth_squatters",
    "berth_squatter_bytes",
    "berth_gpu_memory_used_bytes",
    "berth_gpu_memory_free_bytes",
    "berth_gpu_memory_total_bytes",
    "berth_engine_up",
    "berth_probe_up",
    "berth_refused_total",
    "berth_drains_total",
    "berth_contested_grants_total",
)

_lock = threading.Lock()
_cache: dict = {"at": 0.0, "snap": None}


def _env(name, default):
    v = os.environ.get(name)
    return default if v in (None, "") else v


def enabled() -> bool:
    return _env("SAFEAGENTS_BERTH", "1") != "0"


def _parse_labels(raw: str) -> dict:
    out = {}
    for part in raw.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip().strip('"')
    return out


def parse_metrics(text: str) -> dict:
    """Prometheus text -> {metric: value} or {metric: {label_value: value}} for the gauges we keep."""
    snap: dict = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            head, value = line.rsplit(" ", 1)
            num = float(value)
        except ValueError:
            continue
        if "{" in head:
            name, rest = head.split("{", 1)
            labels = _parse_labels(rest.rstrip("}"))
        else:
            name, labels = head, {}
        if name not in _GAUGES:
            continue
        num = int(num) if num.is_integer() else num
        if not labels:
            snap[name] = num
            continue
        key = ",".join("%s=%s" % (k, labels[k]) for k in sorted(labels))
        snap.setdefault(name, {})
        if isinstance(snap[name], dict):
            snap[name][key] = num
    return snap


def _fetch(url: str, timeout: float) -> dict:
    # berth refuses a non-loopback Host on /metrics; urllib sends the URL's host, which is loopback.
    req = urllib.request.Request(url, headers={"Accept": "text/plain"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(512 * 1024).decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        return {"available": False, "error": "%s: %s" % (type(exc).__name__, str(exc)[:160])}
    snap = parse_metrics(body)
    if not snap:
        return {"available": False, "error": "no berth_* gauges in /metrics"}
    snap["available"] = True
    return snap


def snapshot(url=None, timeout=None, ttl=None, now=None) -> dict:
    """berthd's view of the card, cached for `ttl` seconds. Always returns a dict; adds `ts`."""
    if not enabled():
        return {"available": False, "error": "disabled (SAFEAGENTS_BERTH=0)"}
    url = url or _env("SAFEAGENTS_BERTH_METRICS_URL", DEFAULT_URL)
    timeout = float(timeout if timeout is not None else _env("SAFEAGENTS_BERTH_TIMEOUT_S", DEFAULT_TIMEOUT_S))
    ttl = float(ttl if ttl is not None else _env("SAFEAGENTS_BERTH_TTL_S", DEFAULT_TTL_S))
    t = time.time() if now is None else now
    with _lock:
        cached = _cache["snap"]
        if cached is not None and cached.get("url") == url and (t - _cache["at"]) < ttl:
            return dict(cached, cached=True)
    snap = _fetch(url, timeout)
    snap["ts"] = round(t, 3)
    snap["url"] = url
    with _lock:
        _cache["at"], _cache["snap"] = t, snap
    return dict(snap, cached=False)


def reset_cache() -> None:
    with _lock:
        _cache["at"], _cache["snap"] = 0.0, None
