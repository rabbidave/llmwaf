# SPDX-License-Identifier: Apache-2.0
"""client_attrib.py - which local process sent this request? (binds each event to an agent process)

safeagents only sees a TCP peer (127.0.0.1:<ephemeral port>). On loopback that peer is a socket owned
by a process on this machine, so the OS connection table says exactly who it is: the row whose LOCAL
port is the client's port and whose REMOTE port is ours. That gives pid, image path and name for every
event -- attribution that does not depend on the agent being honest in a header.

Windows: GetExtendedTcpTable(TCP_TABLE_OWNER_PID_ALL) + QueryFullProcessImageNameW (ctypes, no deps).
Linux (tests/CI): /proc/net/tcp + /proc/<pid>/fd socket inodes.
Never raises; unknown -> {"pid": None, "error": ...}. Results are cached per (port pair) for 2 s.
"""
from __future__ import annotations

import os
import socket
import struct
import sys
import time
from typing import Any, Dict

_CACHE: Dict[tuple, tuple] = {}
_TTL = 2.0


def lookup(client_ip: str, client_port: int, server_port: int) -> Dict[str, Any]:
    if client_ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        return {"pid": None, "remote": True, "ip": client_ip}
    key = (client_port, server_port)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < _TTL:
        return hit[1]
    try:
        if sys.platform == "win32":
            pid = _win_pid(client_port, server_port)
            info = _win_proc(pid) if pid else {}
        else:
            pid = _linux_pid(client_port, server_port)
            info = _linux_proc(pid) if pid else {}
        out = dict({"pid": pid}, **info) if pid else {"pid": None, "error": "no matching connection"}
    except Exception as exc:  # noqa: BLE001
        out = {"pid": None, "error": "%s: %s" % (type(exc).__name__, str(exc)[:120])}
    _CACHE[key] = (time.time(), out)
    if len(_CACHE) > 4096:
        _CACHE.clear()
    return out


# --------------------------------------------------------------------------- Windows
def _win_pid(client_port: int, server_port: int):
    import ctypes
    from ctypes import wintypes
    iphlp = ctypes.WinDLL("iphlpapi.dll")
    AF_INET, TCP_TABLE_OWNER_PID_ALL = 2, 5
    size = wintypes.DWORD(0)
    iphlp.GetExtendedTcpTable(None, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0)
    buf = ctypes.create_string_buffer(size.value + 4096)
    size = wintypes.DWORD(len(buf))
    if iphlp.GetExtendedTcpTable(buf, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0) != 0:
        return None
    raw = buf.raw
    (n,) = struct.unpack_from("<I", raw, 0)
    # MIB_TCPROW_OWNER_PID: state, localAddr, localPort, remoteAddr, remotePort, owningPid (6 x DWORD)
    for i in range(n):
        state, laddr, lport, raddr, rport, pid = struct.unpack_from("<6I", raw, 4 + i * 24)
        if socket.ntohs(lport & 0xFFFF) == client_port and socket.ntohs(rport & 0xFFFF) == server_port:
            return pid
    return None


def _win_proc(pid: int) -> Dict[str, Any]:
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32.dll")
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return {"error": "OpenProcess failed"}
    try:
        n = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(1024)
        if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return {"image": buf.value, "name": os.path.basename(buf.value)}
        return {"error": "QueryFullProcessImageNameW failed"}
    finally:
        k32.CloseHandle(h)


# --------------------------------------------------------------------------- Linux
def _linux_pid(client_port: int, server_port: int):
    inode = None
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as fh:
                next(fh)
                for line in fh:
                    f = line.split()
                    lport = int(f[1].rsplit(":", 1)[1], 16)
                    rport = int(f[2].rsplit(":", 1)[1], 16)
                    if lport == client_port and rport == server_port:
                        inode = f[9]
                        break
        except OSError:
            continue
        if inode:
            break
    if not inode:
        return None
    target = "socket:[%s]" % inode
    for pid in filter(str.isdigit, os.listdir("/proc")):
        fd_dir = "/proc/%s/fd" % pid
        try:
            for fd in os.listdir(fd_dir):
                if os.readlink(os.path.join(fd_dir, fd)) == target:
                    return int(pid)
        except OSError:
            continue
    return None


def _linux_proc(pid: int) -> Dict[str, Any]:
    try:
        image = os.readlink("/proc/%d/exe" % pid)
    except OSError:
        image = None
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as fh:
            cmd = fh.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()[:300]
    except OSError:
        cmd = None
    return {"image": image, "name": os.path.basename(image) if image else None, "cmdline": cmd}

# --------------------------------------------------------------------------- clients of this process
def _win_rows():
    import ctypes
    from ctypes import wintypes
    iphlp = ctypes.WinDLL("iphlpapi.dll")
    AF_INET, TCP_TABLE_OWNER_PID_ALL = 2, 5
    size = wintypes.DWORD(0)
    iphlp.GetExtendedTcpTable(None, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0)
    buf = ctypes.create_string_buffer(size.value + 4096)
    size = wintypes.DWORD(len(buf))
    if iphlp.GetExtendedTcpTable(buf, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0) != 0:
        return []
    raw = buf.raw
    (n,) = struct.unpack_from("<I", raw, 0)
    out = []
    for i in range(n):
        state, laddr, lport, raddr, rport, pid = struct.unpack_from("<6I", raw, 4 + i * 24)
        out.append((state, socket.ntohs(lport & 0xFFFF), socket.ntohs(rport & 0xFFFF), pid))
    return out


def clients_of_self() -> list:
    """Processes (other than this one) with an ESTABLISHED connection to a port THIS process listens on:
    who is talking to the proxy right now. Used where the request socket is not reachable (an atif-scan
    plugin inside huggingface/safeagents). Windows only; elsewhere [] (attribution then stays unknown)."""
    if sys.platform != "win32":
        return []
    try:
        rows = _win_rows()
    except Exception:  # noqa: BLE001
        return []
    me = os.getpid()
    LISTEN, ESTABLISHED = 2, 5
    ports = {lp for st, lp, rp, pid in rows if st == LISTEN and pid == me}
    pids = sorted({pid for st, lp, rp, pid in rows if st == ESTABLISHED and rp in ports and pid != me and pid > 4})
    return [dict({"pid": pid}, **_win_proc(pid)) for pid in pids]
