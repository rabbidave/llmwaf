# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 llmwaf contributors
"""Judge drift: what each judge stage saw and answered over the last `drift.window` calls, compared with a baseline.

Every stage call the inline chain makes is recorded: payload size, chunks, whether the payload was longer than the
judge reads (truncated), latency, status, P(injection), and whether the stage fired or was unsure. The proxy reports
the window in /health ("drift") and appends a snapshot to <llmwaf home>/drift/drift.jsonl each runtime poll.

The baseline is the first full window after <home>/drift/baseline.json is absent (`llmwaf drift --reset-baseline`
removes it). Drift against it is the population stability index (PSI) of P(injection) and payload size, plus the
change in fire, unsure, truncated and error rates. PSI under 0.1 is usually read as stable, 0.1 to 0.25 as a shift
worth a look, over 0.25 as a different population. A judge whose identity changed gets a new baseline, not a PSI.
"""
from __future__ import annotations

import collections
import json
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional

P_BINS = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0000001]
SIZE_BINS = [0, 1000, 4000, 12000, 24000, 48000, 96000, 192000, float("inf")]      # payload chars
EPS = 1e-4


def home() -> str:
    return os.path.join(os.environ.get("LLMWAF_HOME") or os.path.join(os.path.expanduser("~"), ".llmwaf"), "drift")


def _hist(values: List[float], bins: List[float]) -> List[float]:
    counts = [0] * (len(bins) - 1)
    for v in values:
        for i in range(len(counts)):
            if bins[i] <= v < bins[i + 1]:
                counts[i] += 1
                break
    n = float(sum(counts)) or 1.0
    return [c / n for c in counts]


def psi(base: List[float], now: List[float]) -> float:
    """Population stability index of two histograms over the same bins."""
    return round(sum((max(n, EPS) - max(b, EPS)) * math.log(max(n, EPS) / max(b, EPS)) for b, n in zip(base, now)), 4)


def _pct(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


class Drift:
    def __init__(self, schema_cfg: Optional[dict] = None):
        cfg = (schema_cfg or {}).get("drift") or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.size = int(cfg.get("window") or 1000)
        self.lock = threading.Lock()
        self.calls: Dict[str, collections.deque] = {}
        self.identity: Dict[str, str] = {}
        self.limits: Dict[str, Dict[str, Any]] = {}
        self._mtime = None
        self.baseline = self._load()

    # ---- recording -------------------------------------------------------------------------------------
    def record(self, judge: str, identity: str, limits: Dict[str, Any], chars: int, rec: Dict[str, Any],
               fired: Optional[bool] = None) -> None:
        if not self.enabled:
            return
        p = (rec.get("p") or {}).get("injection")
        row = {"t": time.time(), "chars": int(chars), "status": rec.get("status"), "ms": rec.get("ms"),
               "chunks": rec.get("chunks"), "truncated": bool(rec.get("truncated")), "p": p,
               "unsure": bool(rec.get("unsure")), "fired": bool(fired) if fired is not None else (p is not None and p > 0.5)}
        with self.lock:
            if self.identity.get(judge) not in (None, identity):     # a different model or settings: start over
                self.calls.pop(judge, None)
            self.identity[judge], self.limits[judge] = identity, dict(limits)
            self.calls.setdefault(judge, collections.deque(maxlen=self.size)).append(row)
            full = len(self.calls[judge]) >= self.size
        if full:
            self._sync()
            if (self.baseline.get(judge) or {}).get("identity") != identity:
                self._capture(judge)

    # ---- summaries -------------------------------------------------------------------------------------
    @staticmethod
    def _summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        ok = [r for r in rows if r["status"] == "ok"]
        ps = [r["p"] for r in ok if isinstance(r["p"], (int, float))]
        ms = [r["ms"] for r in rows if isinstance(r["ms"], (int, float))]
        chars = [r["chars"] for r in rows]
        rate = lambda k, among: round(sum(1 for r in among if r[k]) / len(among), 4) if among else None
        return {"calls": n, "ok": len(ok),
                "errors": sum(1 for r in rows if r["status"] == "error"),
                "timeouts": sum(1 for r in rows if r["status"] == "timeout"),
                "fire_rate": rate("fired", ok), "unsure_rate": rate("unsure", ok),
                "truncated_rate": rate("truncated", rows),
                "ms_p50": _pct(ms, 0.5), "ms_p95": _pct(ms, 0.95),
                "chars_p50": _pct(chars, 0.5), "chars_p95": _pct(chars, 0.95), "chars_max": max(chars) if chars else None,
                "chunks_max": max((r["chunks"] or 0 for r in rows), default=None),
                "p_hist": _hist(ps, P_BINS), "size_hist": _hist(chars, SIZE_BINS)}

    def snapshot(self) -> Dict[str, Any]:
        self._sync()
        with self.lock:
            rows = {j: list(d) for j, d in self.calls.items()}
            ident, limits = dict(self.identity), dict(self.limits)
        out: Dict[str, Any] = {"window": self.size, "judges": {}}
        for j, rs in rows.items():
            s = self._summary(rs)
            b = self.baseline.get(j) or {}
            same = b.get("identity") == ident.get(j)
            entry = {"limits": limits.get(j), "identity": ident.get(j), **{k: v for k, v in s.items() if not k.endswith("_hist")}}
            if same and rs:
                bs = b["summary"]
                entry["vs_baseline"] = {
                    "captured": b.get("captured"),
                    "psi_p_injection": psi(bs["p_hist"], s["p_hist"]),
                    "psi_payload_size": psi(bs["size_hist"], s["size_hist"]),
                    **{"d_" + k: (round(s[k] - bs[k], 4) if s[k] is not None and bs.get(k) is not None else None)
                       for k in ("fire_rate", "unsure_rate", "truncated_rate")},
                    "ms_p95_ratio": (round(s["ms_p95"] / bs["ms_p95"], 2) if s["ms_p95"] and bs.get("ms_p95") else None)}
            else:
                entry["vs_baseline"] = None if not b else {"stale": "judge identity changed; a new baseline is captured"}
            out["judges"][j] = entry
        return out

    # ---- baseline --------------------------------------------------------------------------------------
    def _path(self) -> str:
        return os.path.join(home(), "baseline.json")

    def _load(self) -> Dict[str, Any]:
        try:
            self._mtime = os.path.getmtime(self._path())
            return json.load(open(self._path(), encoding="utf-8")).get("judges") or {}
        except (OSError, ValueError):
            self._mtime = None
            return {}

    def _sync(self) -> None:
        """The baseline file is the truth: removed (llmwaf drift --reset-baseline) or replaced, re-read it."""
        try:
            mt = os.path.getmtime(self._path())
        except OSError:
            mt = None
        if mt != self._mtime:
            self.baseline = self._load()

    def _capture(self, judge: str) -> None:
        """Write this judge's baseline into the shared file. The proxy and the sink (another process) both
        write it, so the file is re-read and merged under a lock: neither drops the other's judges."""
        import jit
        with self.lock:
            entry = {"identity": self.identity.get(judge), "captured": int(time.time()),
                     "summary": self._summary(list(self.calls.get(judge) or []))}
        os.makedirs(home(), exist_ok=True)
        lock = jit._FileLock(self._path() + ".lock")
        if not lock.acquire(10.0):
            return
        try:
            try:
                data = json.load(open(self._path(), encoding="utf-8"))
            except (OSError, ValueError):
                data = {"judges": {}}
            data.setdefault("judges", {})[judge] = entry
            tmp = self._path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, self._path())
            self.baseline = data["judges"]
            self._mtime = os.path.getmtime(self._path())
        finally:
            lock.release()

    def maybe_snapshot(self, filename: str, every_s: float = 300.0) -> Optional[str]:
        """For a process without the proxy's poll (the sink): a snapshot at most every every_s seconds."""
        now = time.time()
        if now - getattr(self, "_last_snap", 0.0) < every_s:
            return None
        self._last_snap = now
        return self.append_snapshot(filename)

    def append_snapshot(self, filename: str = "drift.jsonl") -> Optional[str]:
        if not self.enabled or not self.calls:
            return None
        os.makedirs(home(), exist_ok=True)
        path = os.path.join(home(), filename)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(self.snapshot(), at=int(time.time())), separators=(",", ":")) + "\n")
        return path


_DRIFT: Optional[Drift] = None


def get(schema_cfg: Optional[dict] = None) -> Drift:
    global _DRIFT
    if _DRIFT is None:
        _DRIFT = Drift(schema_cfg)
    return _DRIFT


def last_snapshot(filename: str = "drift-sink.jsonl") -> Optional[Dict[str, Any]]:
    """The newest snapshot another process wrote (the sink's), for llmwaf drift."""
    try:
        with open(os.path.join(home(), filename), "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - (1 << 20)))
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None


def reset_baseline() -> bool:
    p = os.path.join(home(), "baseline.json")
    try:
        os.remove(p)
        return True
    except FileNotFoundError:
        return False
