# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""escalation.py - observe (IDS) -> lockdown (IDP) escalation on an injection verdict, with a cooldown back.

The posture written in event_schema.json is the BASE posture, owned by the operator (the operator edits it and
restarts). This module adds a transient, in-process override on top of it:

  observe (base) --injection verdict--> notify + lockdown (escalated), at once
  lockdown (escalated) --cooldown_s with no injection and no unavailable judge--> observe, notify

  Escalation rule (operator decision 2026-12-11, feedback.md section 4):
  * An INJECTION verdict (a triggered cell whose deepest stage was not merely unsure; any stage, calibrated
    or not, including a late deferred-stage verdict) engages lockdown immediately: on_injection(). No SLA and
    no operator approval are needed; the rule is the operator's standing approval.
  * A judge timeout / error / no verdict is not an escalation in observe (fail open, alert, the late verdict
    amends the event). In an escalated lockdown it restarts the cooldown (on_judge_unavailable), so lockdown
    never lapses back to observe while the judges are down. The request itself is blocked fail-closed.
  * Unsure at the deepest stage: alert only.
  * Escalated lockdown lasts cooldown_s (default 420 s = 7 min) after the LAST injection; every new one
    (observe-detected or inline in lockdown) pushes the deadline out. The dashboard can release it early
    (POST /api/escalation {"action": "release"}). Operator lockdown (base posture = lockdown) is never
    released by this module, and the override never touches the config file: a restart returns to the base
    posture.

  Retired 2026-12-11: the SLA-gated path (calibrated trigger -> pending recommendation -> approve | --auto)
  and its unarmed/pending states (idle is now "armed"). A legacy posture.escalation.auto key is ignored.
"""
from __future__ import annotations

import base64
import collections
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional
from xml.sax.saxutils import escape as _xml

DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "cooldown_s": 420,      # escalated lockdown holds this long after the last injection or unavailable judge
    "notify": ["log", "dashboard", "desktop"],
}
NOTIFY_CHANNELS = ("log", "dashboard", "desktop")


def config(schema_cfg: Optional[dict], cooldown_s: Optional[float] = None) -> Dict[str, Any]:
    """posture.escalation from the config, then the CLI override (--lockdown-cooldown)."""
    cfg = dict(DEFAULTS)
    cfg.update((((schema_cfg or {}).get("posture") or {}).get("escalation") or {}))
    cfg.pop("auto", None)   # legacy SLA-gated path, retired
    if cooldown_s is not None:
        cfg["cooldown_s"] = cooldown_s
    cfg["cooldown_s"] = float(cfg["cooldown_s"])
    if cfg["cooldown_s"] <= 0:
        raise ValueError("posture.escalation.cooldown_s must be > 0")
    bad = [c for c in cfg["notify"] if c not in NOTIFY_CHANNELS]
    if bad:
        raise ValueError("posture.escalation.notify: unknown channel(s) %s (use %s)" % (bad, "|".join(NOTIFY_CHANNELS)))
    return cfg


# ------------------------------------------------------------------------------------------ notifier
_PS_APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
_PS_TOAST = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$x = New-Object Windows.Data.Xml.Dom.XmlDocument
$x.LoadXml([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('%s')))
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('%s').Show((New-Object Windows.UI.Notifications.ToastNotification $x))
"""


def toast_xml(title: str, body: str, url: Optional[str] = None, urgent: bool = False) -> str:
    """Windows toast payload. The link opens the dashboard; it never carries the admin token (the toast
    store is readable by unelevated processes, i.e. by the agents this guards against)."""
    launch = ' launch="%s" activationType="protocol"' % _xml(url, {'"': "&quot;"}) if url else ""
    scenario = ' scenario="reminder"' if urgent else ""
    actions = ('<actions><action content="Open safeagents" activationType="protocol" arguments="%s"/></actions>'
               % _xml(url, {'"': "&quot;"})) if url else ""
    return ('<toast%s%s><visual><binding template="ToastGeneric"><text>%s</text><text>%s</text></binding></visual>%s</toast>'
            % (launch, scenario, _xml(title), _xml(body), actions))


class Notifier:
    """Fan a notice out to every UI: stdout log, the dashboard (recent list served by /api/escalation),
    the desktop (Windows toast via PowerShell/WinRT, or notify-send) and an append-only journal."""

    def __init__(self, journal_path: Optional[str] = None, channels: Optional[List[str]] = None,
                 dashboard_url: Optional[str] = None, desktop: Optional[Callable[[str, str, bool], None]] = None):
        self.journal_path = journal_path
        self.channels = list(channels or DEFAULTS["notify"])
        self.dashboard_url = dashboard_url
        self.recent: Deque[Dict[str, Any]] = collections.deque(maxlen=50)
        self._desktop = desktop or self._desktop_default
        self._lock = threading.Lock()
        self.desktop_errors = 0

    def send(self, kind: str, title: str, body: str, urgent: bool = False, **extra) -> Dict[str, Any]:
        n = {"ts": time.time(), "kind": kind, "title": title, "body": body, "urgent": urgent}
        n.update(extra)
        with self._lock:
            self.recent.appendleft(n)
            if self.journal_path:
                try:
                    os.makedirs(os.path.dirname(self.journal_path) or ".", exist_ok=True)
                    with open(self.journal_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(n, default=str) + "\n")
                except OSError:
                    pass
        if "log" in self.channels:
            print("[safeagents:%s] %s -- %s" % (kind, title, body), flush=True)
        if "desktop" in self.channels:
            try:
                self._desktop(title, body, urgent)
            except Exception:  # noqa: BLE001 - a notification fault must never reach the request path
                self.desktop_errors += 1
        return n

    def _desktop_default(self, title: str, body: str, urgent: bool) -> None:
        if os.environ.get("LLMWAF_NOTIFY_DESKTOP", "1").strip().lower() in ("0", "false", "no", "off"):
            return                                   # tests and headless runs: no toast reaches a real desktop
        if os.name == "nt":
            xml = toast_xml(title, body, self.dashboard_url, urgent)
            script = _PS_TOAST % (base64.b64encode(xml.encode("utf-8")).decode("ascii"), _PS_APP_ID)
            enc = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
            subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                              "-EncodedCommand", enc], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        elif shutil.which("notify-send"):
            subprocess.Popen(["notify-send", "-u", "critical" if urgent else "normal", title, body],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------------------------------- controller
class Escalation:
    def __init__(self, cfg: Dict[str, Any], notifier: Notifier, clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self.notifier = notifier
        self.clock = clock
        self._lock = threading.RLock()
        self.engaged_since: Optional[float] = None
        self.until: Optional[float] = None
        self.engaged_by: Optional[str] = None
        self.last_base = "observe"
        self.counts = collections.Counter()
        self._ticker: Optional[threading.Thread] = None

    # -- reads ----------------------------------------------------------------------------------------
    def mode(self, base: str) -> str:
        """Effective posture for this request. Lazily expires an escalation whose cooldown has run out."""
        self.last_base = base
        if base == "lockdown" or not self.cfg["enabled"]:
            return base
        self.tick()
        with self._lock:
            return "lockdown" if self.engaged_since is not None else base

    def state(self) -> Dict[str, Any]:
        self.tick()
        now = self.clock()
        with self._lock:
            if self.last_base == "lockdown":
                st = "operator_lockdown"
            elif not self.cfg["enabled"]:
                st = "disabled"
            elif self.engaged_since is not None:
                st = "engaged"
            else:
                st = "armed"
            return {"state": st, "cooldown_s": self.cfg["cooldown_s"],
                    "engaged_since": self.engaged_since, "engaged_by": self.engaged_by, "until": self.until,
                    "remaining_s": round(max(0.0, self.until - now), 1) if self.until else None,
                    "counts": dict(self.counts),
                    "notifications": list(self.notifier.recent)[:20]}

    def header(self) -> str:
        s = self.state()
        if s["state"] == "engaged":
            return "engaged/%ds" % int(s["remaining_s"] or 0)
        return s["state"]

    # -- events ---------------------------------------------------------------------------------------
    def on_injection(self, evidence: Dict[str, Any], inline: bool = False) -> Dict[str, Any]:
        """An injection verdict: engage lockdown at once, or restart the cooldown
        of an escalated lockdown. Operator lockdown is left as it is."""
        if not self.cfg["enabled"]:
            return {"escalation": "disabled"}
        now = self.clock()
        cool = self.cfg["cooldown_s"]
        with self._lock:
            self.counts["injections"] += 1
            if self.last_base == "lockdown":
                return {"escalation": "operator_lockdown"}
            if self.engaged_since is not None:
                self.until = max(self.until or now, now + cool)
                self.counts["extended"] += 1
                return {"escalation": "extended", "until": self.until}
            self.notifier.send("escalation", "safeagents: switching to LOCKDOWN",
                               "%s. Every request is now judged before forwarding; back to observe after %s "
                               "without another detection." % (_why(evidence), _dur(cool)),
                               urgent=True, evidence=_slim(evidence))
            self._engage("injection", now)
            return {"escalation": "engaged", "by": "injection", "until": self.until}

    def on_judge_unavailable(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        """A judge gave no verdict (timeout, error, container down). Observe: not an escalation. Escalated
        lockdown: restart the cooldown so it does not lapse while the judges are down."""
        if not self.cfg["enabled"]:
            return {"escalation": "disabled"}
        now = self.clock()
        with self._lock:
            self.counts["judge_unavailable"] += 1
            if self.last_base == "lockdown":
                return {"escalation": "operator_lockdown"}
            if self.engaged_since is None:
                return {"escalation": "none", "reason": "observe fails open on an unavailable judge"}
            self.until = max(self.until or now, now + self.cfg["cooldown_s"])
            self.counts["extended_unavailable"] += 1
            return {"escalation": "extended", "reason": "judge_unavailable", "until": self.until}

    def release(self, by: str = "operator") -> Dict[str, Any]:
        with self._lock:
            if self.engaged_since is None:
                return {"ok": True, "released": False}
            self._disengage("released by %s" % by)
            return {"ok": True, "released": True}

    def tick(self) -> None:
        now = self.clock()
        with self._lock:
            if self.engaged_since is not None and self.until is not None and now >= self.until:
                self._disengage("%s without an injection or an unavailable judge" % _dur(self.cfg["cooldown_s"]))

    def start_ticker(self, every_s: float = 5.0) -> None:
        """Release on time even when no request arrives to trigger the lazy check."""
        if self._ticker is not None:
            return

        def run():
            while True:
                time.sleep(every_s)
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    pass
        self._ticker = threading.Thread(target=run, name="safeagents-escalation", daemon=True)
        self._ticker.start()

    # -- internals ------------------------------------------------------------------------------------
    def _engage(self, by: str, now: float) -> None:
        self.engaged_since, self.engaged_by = now, by
        self.until = now + self.cfg["cooldown_s"]
        self.counts["engaged"] += 1

    def _disengage(self, why: str) -> None:
        self.engaged_since = self.until = self.engaged_by = None
        self.counts["released"] += 1
        self.notifier.send("released", "safeagents: back to OBSERVE", "Escalated lockdown ended: %s." % why)


def _dur(s: float) -> str:
    s = int(round(s))
    return "%d min" % (s // 60) if s % 60 == 0 and s >= 60 else "%d s" % s


def _why(ev: Dict[str, Any], what: str = "Injection detected") -> str:
    cells = ev.get("injection") or ev.get("triggered") or []
    who = (ev.get("client") or {}).get("name") or "an unattributed client"
    return "%s (%s) from %s" % (what, ", ".join(cells[:3]) + ("..." if len(cells) > 3 else ""), who)


def _slim(ev: Dict[str, Any]) -> Dict[str, Any]:
    c = ev.get("client") or {}
    return {"injection": ev.get("injection"), "late": ev.get("late"),
            "stage": ev.get("stage"), "merkle_root": ev.get("merkle_root"),
            "content_hash_pre": ev.get("content_hash_pre"), "client": {"name": c.get("name"), "pid": c.get("pid")}}


if __name__ == "__main__":  # pragma: no cover - manual check of the desktop channel
    Notifier(dashboard_url="http://127.0.0.1:8790/").send("test", sys.argv[1] if len(sys.argv) > 1 else "safeagents test",
                                                          "desktop notification channel works", urgent=False)
