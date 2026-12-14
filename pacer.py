# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""pacer.py - batch model calls yield the GPU to people and to live traffic (asymmetric, adaptive, async).

Corpus scoring and challenges share the GPU with the desktop and with the proxy judging live agent
requests. Every batch call goes through a per-judge Pacer:

  foreground   someone used the keyboard or mouse within `idle_s` (Windows GetLastInputInfo), or the
               proxy / `llmwaf judge` judged a live request within `idle_s` (a heartbeat file):
               at most `active` calls in flight per judge and `gap_s` between call starts, so the
               compositor and live requests get the GPU between batch calls
  background   additive increase, multiplicative decrease (as TCP does): one more call in flight per
               `limit` clean completions, up to the judge's configured concurrency; halved by any error
               or timeout, or by a call slower than `slow` x the recent median (seconds per 1,000 chars),
               so a saturating GPU backs off within one call and recovers slowly

The scorer process itself also runs at a lower OS priority (`nice`: normal | below_normal | idle |
background; see lower_priority). That covers its own CPU and disk work only: the GPU work happens inside
the model server, which also serves live traffic, so the request-level pacing above is what protects it.

Calls held back wait in this process: the work stays queued and in flight here, not on the GPU. The
state (limit, in flight, waiting, queued, mode, why) goes to `status_path` (sla/pacer.json) at most every
second, and each mode change is printed, so a dashboard or a tail shows the queue as it moves.
"""
from __future__ import annotations

import json
import os
import statistics
import threading
import time
from collections import deque
from typing import Any, Dict, Optional

DEFAULTS: Dict[str, Any] = {"enabled": True, "active": 1, "gap_s": 0.25, "idle_s": 30.0, "slow": 2.5,
                            "user_input": True, "nice": "background"}


def config(schema_cfg: Optional[dict]) -> Dict[str, Any]:
    c = dict(DEFAULTS)
    c.update(((schema_cfg or {}).get("sla") or {}).get("pacer") or {})
    return c


def _home() -> str:
    return os.environ.get("LLMWAF_HOME") or os.path.dirname(os.path.abspath(__file__))


def beat_path() -> str:
    return os.path.join(_home(), "interactive.beat")


def beat() -> None:
    """Live traffic was judged just now (phase_engine.run calls this). Never raises."""
    try:
        p = beat_path()
        try:
            os.utime(p, None)
        except FileNotFoundError:
            open(p, "a").close()
    except OSError:
        pass


def lower_priority(level: Optional[str] = "background") -> str:
    """A nice for this process where the OS has a portable one. POSIX: os.nice(19) for background and idle,
    os.nice(5) for below_normal (CPU only; disk priority is not changed). Windows: left at its default
    priority on purpose; the pacer's gaps and idle detection still apply. Never raises."""
    if not level or level == "normal":
        return "normal"
    if os.name == "nt":
        return "normal (priority is not changed on Windows)"
    try:
        os.nice({"background": 19, "idle": 19, "below_normal": 5}[level])
        return "%s (nice %d)" % (level, os.nice(0))
    except (KeyError, OSError, AttributeError, ValueError) as exc:
        return "unchanged (%s)" % type(exc).__name__


def user_idle_s() -> Optional[float]:
    """Seconds since the last keyboard or mouse input in this session (Windows); None elsewhere or from a
    service session, where there is no desktop to protect."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        class LII(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
        lii = LII()
        lii.cbSize = ctypes.sizeof(LII)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            return None
        ctypes.windll.kernel32.GetTickCount.restype = ctypes.c_uint
        return ((ctypes.windll.kernel32.GetTickCount() - lii.dwTime) & 0xFFFFFFFF) / 1000.0
    except Exception:  # noqa: BLE001
        return None


class Pacer:
    _all: Dict[str, "Pacer"] = {}
    _mode = ("background", "idle", 0.0)          # (mode, why, checked at) shared by every judge
    _mode_lock = threading.Lock()
    _written = 0.0
    status_path: Optional[str] = None

    def __init__(self, name: str, max_conc: int, cfg: Dict[str, Any]):
        self.name, self.cfg = name, cfg
        self.max = max(1, int(max_conc))
        self.limit = float(min(self.max, max(1, int(cfg["active"]))))      # start low; earn the ramp
        self.in_flight = self.waiting = self.queued = self.done = self.errors = self.backoffs = 0
        self.rates: deque = deque(maxlen=64)
        self.next_start = 0.0
        self.paused = False
        self.last_why = "start"
        self.cv = threading.Condition()
        Pacer._all[name] = self

    # ------------------------------------------------------------------ mode (shared, checked once a second)
    @classmethod
    def mode(cls, cfg) -> tuple:
        with cls._mode_lock:
            m, why, at = cls._mode
            now = time.monotonic()
            if now - at < 1.0:
                return m, why
            idle = cfg["idle_s"]
            ui = user_idle_s() if cfg.get("user_input", True) else None
            try:
                # >= 0: a file time can round past time.time() (coarse clocks), which would read as live traffic
                live = max(0.0, time.time() - os.path.getmtime(beat_path()))
            except OSError:
                live = None
            if ui is not None and ui < idle:
                new = ("foreground", "user input %.0fs ago" % ui)
            elif live is not None and live < idle:
                new = ("foreground", "live request judged %.0fs ago" % live)
            else:
                new = ("background", "idle")
            if new[0] != m:
                print("[pacer] %s (%s)" % new, flush=True)
            cls._mode = (new[0], new[1], now)
            return new

    def _cap(self) -> int:
        m, _ = Pacer.mode(self.cfg)
        cap = max(1, int(self.limit))
        return min(cap, max(1, int(self.cfg["active"]))) if m == "foreground" else cap

    # ------------------------------------------------------------------ the gate
    def slot(self, size: int = 1000):
        return _Slot(self, size)

    def _acquire(self) -> bool:
        with self.cv:
            self.waiting += 1
            while True:
                now = time.monotonic()
                fg = Pacer.mode(self.cfg)[0] == "foreground"
                if not self.paused and self.in_flight < self._cap() and (not fg or now >= self.next_start):
                    break
                self.cv.wait(timeout=min(0.25, max(0.01, self.next_start - now)) if fg else 0.25)
            self.waiting -= 1
            self.in_flight += 1
            if fg:
                self.next_start = now + float(self.cfg["gap_s"])
            return fg

    def _release(self, ok: bool, seconds: float, size: int) -> None:
        with self.cv:
            self.in_flight -= 1
            self.done += 1
            rate = seconds * 1000.0 / max(1000, size)
            slow = len(self.rates) >= 8 and rate > float(self.cfg["slow"]) * statistics.median(self.rates)
            if ok:
                self.rates.append(rate)
            else:
                self.errors += 1
            if not ok or slow:
                if self.limit > 1:
                    self.backoffs += 1
                self.limit = max(1.0, self.limit / 2.0)
                self.last_why = "error" if not ok else "slow call (%.1fs per 1k chars)" % rate
            else:
                self.limit = min(float(self.max), self.limit + 1.0 / self.limit)
                self.last_why = "clean"
            self.cv.notify_all()
        Pacer.write_status()

    def hold(self, timeout: float = 300.0) -> bool:
        """Stop starting calls for this judge and wait for those in flight (e.g. to reload its model)."""
        end = time.monotonic() + timeout
        with self.cv:
            self.paused = True
            self.last_why = "held"
            while self.in_flight and time.monotonic() < end:
                self.cv.wait(timeout=0.25)
            return not self.in_flight

    def release_hold(self) -> None:
        with self.cv:
            self.paused = False
            self.cv.notify_all()

    # ------------------------------------------------------------------ status
    @classmethod
    def snapshot(cls) -> Dict[str, Any]:
        m, why, _ = cls._mode
        return {"mode": m, "why": why, "at": time.time(), "judges": {
            n: {"limit": round(p.limit, 2), "max": p.max, "in_flight": p.in_flight, "waiting": p.waiting,
                "queued": p.queued, "done": p.done, "errors": p.errors, "backoffs": p.backoffs, "held": p.paused,
                "median_s_per_1k_chars": round(statistics.median(p.rates), 3) if p.rates else None,
                "last": p.last_why} for n, p in cls._all.items()}}

    @classmethod
    def write_status(cls, force: bool = False) -> None:
        if not cls.status_path or (not force and time.monotonic() - cls._written < 1.0):
            return
        cls._written = time.monotonic()
        try:
            tmp = cls.status_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cls.snapshot(), f, indent=1)
            os.replace(tmp, cls.status_path)
        except OSError:
            pass


class _Slot:
    def __init__(self, p: Pacer, size: int):
        self.p, self.size = p, size

    def __enter__(self):
        self.p._acquire()
        self.t0 = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.p._release(exc_type is None, time.monotonic() - self.t0, self.size)
        return False


def build(names_conc: Dict[str, int], schema_cfg: Optional[dict], status_path: Optional[str] = None):
    """{judge: Pacer} for these judges, or {} when sla.pacer.enabled is false."""
    cfg = config(schema_cfg)
    if not cfg.get("enabled", True):
        return {}
    print("[pacer] process priority: %s" % lower_priority(cfg.get("nice")), flush=True)
    Pacer.status_path = status_path
    return {n: Pacer(n, c, cfg) for n, c in names_conc.items()}
