# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""enforcer.py - the prevention half: terminate the agent process behind a triggered request.

Termination happens inside safeagents because the proxy already knows which process
opened the connection (client_attrib.py, TCP table -> PID + image), so the kill happens where the verdict
is, with the verdict's merkle root recorded next to the action.

Authority stays with the person who started safeagents:
  * it acts only in enforce posture (lockdown, operator or escalated -- escalation.py) unless
    phases.kill_in_observe is set; observe is a pure IDS
  * it can be switched off at runtime (admin API POST /api/enforcer {"enabled": false}) or by
    SAFEAGENTS_ENFORCER=0 at start
  * it only kills processes owned by the same account that runs safeagents, never safeagents itself or
    its parent, never PIDs <= 4, never protected images (LM Studio, llama.cpp servers, system shells
    hosting the proxy) -- a misattributed PID is the costly failure, so every refusal is recorded too
"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from typing import Any, Dict, Optional

PROTECTED_IMAGES = {
    "lm studio.exe", "lms.exe", "llama-server.exe", "llama.exe", "llama-server", "llama", "ollama.exe", "ollama",
    "system", "smss.exe", "csrss.exe", "wininit.exe", "winlogon.exe", "services.exe", "lsass.exe",
    "svchost.exe", "explorer.exe", "dwm.exe", "taskhostw.exe",
}


def _owner_matches(pid: int) -> Optional[bool]:
    """True if `pid` runs as the same account as this process; None if it cannot be determined."""
    if os.name != "nt":
        try:
            return os.stat("/proc/%d" % pid).st_uid == os.getuid()
        except OSError:
            return None
    import ctypes
    from ctypes import wintypes
    k32, adv = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("advapi32", use_last_error=True)
    TOKEN_QUERY, TokenUser, PQLI = 0x0008, 1, 0x1000
    # Declared types: without them ctypes passes and returns handles as 32-bit ints, a 64-bit HANDLE is
    # truncated, OpenProcessToken fails and every owner check came back "unknown" (every kill refused).
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    adv.OpenProcessToken.restype = wintypes.BOOL
    adv.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                        ctypes.POINTER(wintypes.DWORD)]
    adv.GetTokenInformation.restype = wintypes.BOOL
    adv.GetLengthSid.argtypes = [ctypes.c_void_p]
    adv.GetLengthSid.restype = wintypes.DWORD

    def sid_of(hproc) -> Optional[bytes]:
        tok = wintypes.HANDLE()
        if not adv.OpenProcessToken(hproc, TOKEN_QUERY, ctypes.byref(tok)):
            return None
        try:
            need = wintypes.DWORD()
            adv.GetTokenInformation(tok, TokenUser, None, 0, ctypes.byref(need))
            buf = ctypes.create_string_buffer(need.value)
            if not adv.GetTokenInformation(tok, TokenUser, buf, need, ctypes.byref(need)):
                return None
            psid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
            n = adv.GetLengthSid(ctypes.c_void_p(psid))
            return ctypes.string_at(psid, n)
        finally:
            k32.CloseHandle(tok)
    mine = sid_of(k32.GetCurrentProcess())
    h = k32.OpenProcess(PQLI, False, pid)
    if not h:
        return None
    try:
        theirs = sid_of(h)
    finally:
        k32.CloseHandle(h)
    return None if (mine is None or theirs is None) else mine == theirs


class Enforcer:
    def __init__(self, log_path: Optional[str] = None, enabled: Optional[bool] = None, dry_run: bool = False):
        env = os.environ.get("SAFEAGENTS_ENFORCER")
        self.enabled = (env != "0") if enabled is None else bool(enabled)
        self.dry_run = dry_run or os.environ.get("SAFEAGENTS_ENFORCER_DRY_RUN") == "1"
        self.log_path = log_path
        self.lock = threading.Lock()
        self.counters = {"kills": 0, "refused": 0, "disabled_skips": 0, "errors": 0}

    def set_enabled(self, on: bool) -> None:
        self.enabled = bool(on)
        self._log({"action": "enforcer_%s" % ("enabled" if on else "disabled")})

    def _log(self, rec: Dict[str, Any]) -> None:
        rec = dict(rec, ts=time.time())
        if self.log_path:
            with self.lock:
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")

    def refuse_reason(self, client: Dict[str, Any]) -> Optional[str]:
        pid = (client or {}).get("pid")
        if not isinstance(pid, int):
            return "no attributed pid (%s)" % ((client or {}).get("error") or "remote or unknown client")
        if pid <= 4 or pid in (os.getpid(), os.getppid()):
            return "protected pid %d" % pid
        name = str((client or {}).get("name") or "").lower()
        if not name:
            return "unknown image for pid %d" % pid
        if name in PROTECTED_IMAGES:
            return "protected image %s" % name
        own = _owner_matches(pid)
        if own is not True:
            return "pid %d not owned by the account running safeagents (%s)" % (pid, "different" if own is False else "unknown")
        return None

    def kill(self, client: Dict[str, Any], why: Dict[str, Any]) -> Dict[str, Any]:
        """Terminate the attributed client. Returns the action record (also appended to the log)."""
        rec = {"action": "kill", "client": client, "why": why}
        if not self.enabled:
            self.counters["disabled_skips"] += 1
            rec.update({"done": False, "reason": "enforcer disabled"})
            self._log(rec)
            return rec
        reason = self.refuse_reason(client)
        if reason:
            self.counters["refused"] += 1
            rec.update({"done": False, "reason": reason})
            self._log(rec)
            return rec
        if self.dry_run:
            self.counters["dry_runs"] = self.counters.get("dry_runs", 0) + 1
            rec.update({"done": False, "reason": "dry run"})
            self._log(rec)
            return rec
        try:
            os.kill(int(client["pid"]), signal.SIGTERM)    # TerminateProcess on Windows
            self.counters["kills"] += 1
            rec.update({"done": True})
        except OSError as exc:
            self.counters["errors"] += 1
            rec.update({"done": False, "reason": "%s: %s" % (type(exc).__name__, exc)})
        self._log(rec)
        return rec

    def stats(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "dry_run": self.dry_run, "counters": dict(self.counters),
                "platform": sys.platform}
