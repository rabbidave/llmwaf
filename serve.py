# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""serve.py - launch a catalogued model on its llama.cpp runtime when no running endpoint serves it; stop it when idle.

  python serve.py up clef-2 [--ttl 600]     launch (if not up) and print {base_url, model, paging}
  python serve.py down clef-2               stop it (and its companion)
  python serve.py status                    what serve.py has running
  python serve.py build llama.cpp-b12974-clef2   clone the runtime at its pinned ref, apply its patches, build
  python serve.py watch clef-2 --ttl 600    (internal) the idle watchdog each launch starts, detached

Lifecycle, eventually consistent across processes (state in <root>/serve/<name>.json):
  up      llama-server -m <localized GGUF> on a free loopback port, with the entry's server_args and env, then its
          companion (clef2-head: the NumPy joint head that turns hidden states into /v1/systemone answers) on a
          second port. Health-checked; the returned base_url is the companion's when there is one.
  touch   every judge call touches <root>/serve/<name>.used; the watchdog stops both processes once it is older
          than the TTL, or as soon as either process dies. The next call launches again.
  paging  the GGUF plus a compute margin against the free VRAM: if it does not fit, the runtime's own fitting
          (--fit on, else --n-cpu-moe) puts the rest of the weights in system RAM, and the state says "paging" so
          jit.py gives calls longer timeouts and defers timeouts instead of failing them.
  missing runtime: `build` is started detached, and calls are deferred until it finishes.

Runtime choice (jit._run_source asks in this order; the first that can serve the whole dialect wins):
  1. any running endpoint that already serves the binary in the judge's dialect (LM Studio included);
  2. LM Studio, when it lists the binary as that dialect's type (decision for systemone): `lms load --ttl`;
  3. serve.py on stock upstream llama.cpp (ggml-org, a release tag, no patches): no prompt;
  4. serve.py on anything else -- a fork, a patched build, or a companion process (third-party code from the
     model repo) -- only after a one-time approval of its fingerprint (git + commit + patch hashes + companion
     file hashes + env). A changed patch or companion asks again.
  Approval: `python serve.py approve clef-2` (prints what it approves), interactively on `up` from a terminal,
  never silently. Until then calls are deferred ("consent") and one desktop notification is shown.
  A model that ships only safetensors is not converted: catalogue a GGUF of it, or serve it elsewhere.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import localize  # noqa: E402

STOCK_GITS = ("https://github.com/ggml-org/llama.cpp", "https://github.com/ggerganov/llama.cpp")
COMPUTE_MARGIN_GIB = 3.0       # KV cache + compute buffers on top of the weights (a 16k ubatch is not small)
_launch_lock = threading.Lock()


def _deferred(msg: str, retry_after: float = 0.0):
    import judges as J
    return J.JudgeDeferred(msg, retry_after=retry_after)


def state_dir(cat=None) -> str:
    return os.path.join(localize.root(cat), "serve")


def _sp(name, ext, cat=None) -> str:
    return os.path.join(state_dir(cat), name + ext)


def load(name: str, cat=None) -> Dict[str, Any]:
    try:
        with open(_sp(name, ".json", cat), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save(name: str, st: Dict[str, Any], cat=None) -> None:
    os.makedirs(state_dir(cat), exist_ok=True)
    tmp = _sp(name, ".json.tmp", cat)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, _sp(name, ".json", cat))


def touch(name: str, cat=None) -> None:
    p = _sp(name, ".used", cat)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a"):
        pass
    os.utime(p, None)


def alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", "PID eq %d" % int(pid), "/NH"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        return str(int(pid)) in out
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_tree(pid: Optional[int]) -> None:
    if not pid or not alive(pid):
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(int(pid))], capture_output=True)
    else:
        import signal
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
        except OSError:
            pass


def healthy(base: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - 503 while llama.cpp loads, refused before it binds
        return False


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def runtime(cat, name: str) -> Dict[str, Any]:
    rt = dict(cat["runtimes"][name])
    d = os.path.expanduser(rt["dir"])                     # "~/..." is the user's home, on any OS
    rt["dir"] = d if os.path.isabs(d) else os.path.join(localize.root(cat), d)
    b = rt["binary"] if os.name == "nt" or not rt["binary"].endswith(".exe") else rt["binary"][:-4]
    rt["exe"] = os.path.join(rt["dir"], *b.split("/"))
    return rt


def _flags(exe: str) -> str:
    try:
        return subprocess.run([exe, "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60).stdout
    except Exception:  # noqa: BLE001
        return ""


def _detached() -> Dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": 0x00000008 | 0x00000200 | 0x08000000}   # DETACHED | NEW_GROUP | NO_WINDOW
    return {"start_new_session": True}


VCVARS = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"


def build_steps(cat, rt_name: str) -> List[List[str]]:
    """The argv steps that fetch the runtime at its pinned tag or commit, apply its patches, and build llama-server.
    Platform-neutral: build() runs them, inside the MSVC environment on Windows."""
    rt = runtime(cat, rt_name)
    patches = []
    for p in rt.get("patches") or []:
        patches.append(os.path.join(localize.model_dir(cat, cat["models"][p["model"]]), p["file"]))
        if not os.path.isfile(patches[-1]):
            localize.localize_model(p["model"], cat)
    d = rt["dir"]
    steps: List[List[str]] = []
    if not os.path.isdir(os.path.join(d, ".git")):
        if rt.get("ref"):
            steps.append(["git", "clone", "--depth", "1", "--branch", rt["ref"], rt["git"], d])
        else:                                             # pinned to a commit no tag names
            steps += [["git", "init", d], ["git", "-C", d, "fetch", "--depth", "1", rt["git"], rt["commit"]],
                      ["git", "-C", d, "checkout", "--detach", "FETCH_HEAD"]]
    for p in patches:
        steps.append(["git", "-C", d, "apply", "--whitespace=nowarn", p])
    cuda = rt.get("cuda", True) and bool(_cuda_home(rt) or shutil.which("nvcc"))
    gpu = ["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=%s" % rt.get("cuda_arch", "native")] if cuda else []
    build_dir = os.path.join(d, rt["binary"].split("/")[0])
    steps += [["cmake", "-S", d, "-B", build_dir] + (["-G", "Ninja"] if shutil.which("ninja") or os.name == "nt" else [])
              + gpu + ["-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF"],
              ["cmake", "--build", build_dir, "--config", "Release", "--target", "llama-server", "-j", str(os.cpu_count() or 4)]]
    return steps


def _cuda_home(rt) -> Optional[str]:
    b = rt.get("cuda_bin")
    return os.path.dirname(b.replace("/", os.sep)) if b and os.path.isdir(b.replace("/", os.sep)) else None


def build(cat, rt_name: str) -> int:
    """Run build_steps; 0 when the binary exists. A patch already applied (a resumed build) is skipped."""
    rt = runtime(cat, rt_name)
    if os.path.isfile(rt["exe"]):
        return 0
    env = dict(os.environ)
    home = _cuda_home(rt)
    if home:
        env["CUDA_PATH"] = home
        env["PATH"] = os.path.join(home, "bin") + os.pathsep + env.get("PATH", "")
    os.makedirs(state_dir(cat), exist_ok=True)
    with open(_sp("build-" + rt_name, ".log", cat), "ab") as log:
        for argv in build_steps(cat, rt_name):
            if argv[3:4] == ["apply"] and subprocess.run(argv[:4] + ["--reverse", "--check"] + argv[4:], env=env,
                                                         capture_output=True).returncode == 0:
                continue                                  # this patch is already in the tree
            log.write(("$ %s\n" % " ".join(argv)).encode("utf-8"))
            log.flush()
            if os.name == "nt" and argv[0] == "cmake":     # the compiler only exists inside vcvars; one string for cmd's quoting
                cmd = 'cmd /s /c ""%s" >nul && %s"' % (VCVARS, subprocess.list2cmdline(argv))
            else:
                cmd = argv
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
            if rc:
                return rc
    return 0 if os.path.isfile(rt["exe"]) else 16


def _fits(gguf: str) -> Dict[str, Any]:
    import jit
    need = os.path.getsize(gguf) / 2 ** 30 + COMPUTE_MARGIN_GIB
    free = jit.free_vram_gib()
    return {"need_gib": round(need, 2), "free_vram_gib": round(free, 2) if free is not None else None,
            "paging": bool(free is not None and need > free)}


def _wait_healthy(base: str, pids, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if healthy(base):
            return True
        if not all(alive(p) for p in pids):
            return False
        time.sleep(2.0)
    return False


def up(name: str, ttl: int = 600, load_timeout: float = 900.0, cat=None) -> Dict[str, Any]:
    """Make sure the model is served; returns {base_url, model, paging, ...}. Raises JudgeDeferred when not yet."""
    cat = cat or localize.catalog()
    st = load(name, cat)
    if st and alive(st.get("pid")) and (not st.get("companion_pid") or alive(st.get("companion_pid"))) \
            and healthy(st["base_url"]):
        touch(name, cat)
        return st
    with _launch_lock:
        import jit
        fl = jit._FileLock(_sp(name, ".lock", cat))
        if not fl.acquire(load_timeout):
            raise _deferred("loading: another process is still launching %s" % name, retry_after=60)
        try:
            st = load(name, cat)
            if st and alive(st.get("pid")) and healthy(st["base_url"]):
                touch(name, cat)
                return st
            for k in ("companion_pid", "pid"):
                kill_tree(st.get(k))                  # half-dead leftovers
            return _launch(name, ttl, load_timeout, cat)
        finally:
            fl.release()


# ------------------------------------------------------------------------------------------------ consent
def _sha_file(path: str) -> str:
    import hashlib
    if not os.path.isfile(path):
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def classify(name: str, cat=None) -> Dict[str, Any]:
    """stock | fork, why, and the fingerprint an approval is bound to."""
    import hashlib
    cat = cat or localize.catalog()
    entry = cat["models"][name]
    m = localize.describe_model(name, cat)
    rt = runtime(cat, m["runtime"])
    git = (rt.get("git") or "").rstrip("/")
    git = git[:-4] if git.endswith(".git") else git
    why = []
    if git not in STOCK_GITS:
        why.append("fork %s@%s" % (git, rt.get("commit") or rt.get("ref")))
    patches = []
    for p in rt.get("patches") or []:
        src = os.path.join(localize.describe_model(p["model"], cat)["dir"] if p.get("model") else rt["dir"], p["file"])
        patches.append([p["file"], _sha_file(src)])
        why.append("patch %s (from %s)" % (p["file"], p.get("model") or "runtime"))
    comp = []
    if entry.get("companion"):
        for root, _dirs, files in os.walk(m["dir"]):
            if ".cache" in root:
                continue
            for f in sorted(files):
                if f.endswith((".py", ".toml")):
                    full = os.path.join(root, f)
                    comp.append([os.path.relpath(full, m["dir"]).replace(os.sep, "/"), _sha_file(full)])
        comp.sort()
        why.append("companion %s (%d code files from %s)" % (entry["companion"], len(comp), entry["repo"]))
    if entry.get("env"):
        why.append("env " + " ".join("%s=%s" % kv for kv in sorted(entry["env"].items())))
    fp_src = {"git": git, "commit": rt.get("commit") or rt.get("ref"), "patches": patches,
              "companion": entry.get("companion"), "companion_files": comp, "env": entry.get("env") or {}}
    fp = hashlib.sha256(json.dumps(fp_src, sort_keys=True).encode("utf-8")).hexdigest()
    return {"name": name, "class": "fork" if why else "stock", "why": why, "fingerprint": fp,
            "runtime": m["runtime"], "git": git, "commit": fp_src["commit"]}


def _consent_path(cat) -> str:
    return os.path.join(localize.root(cat), "consent.json")


def _consents(cat) -> Dict[str, Any]:
    try:
        with open(_consent_path(cat), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def approved(name: str, c: Dict[str, Any], cat) -> bool:
    return c["class"] == "stock" or (_consents(cat).get(name) or {}).get("fingerprint") == c["fingerprint"]


def approve(name: str, cat=None, revoke: bool = False) -> Dict[str, Any]:
    cat = cat or localize.catalog()
    c = classify(name, cat)
    d = _consents(cat)
    if revoke:
        d.pop(name, None)
    else:
        d[name] = dict(c, approved_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs(localize.root(cat), exist_ok=True)
    tmp = _consent_path(cat) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=1)
    os.replace(tmp, _consent_path(cat))
    try:
        os.remove(_sp(name, ".consent-pending", cat))
    except OSError:
        pass
    return c


def _notify(title: str, body: str) -> None:
    try:
        import base64
        import escalation as E
        if os.name != "nt" or os.environ.get("LLMWAF_NOTIFY_DESKTOP", "1").strip().lower() in ("0", "false", "no", "off"):
            return
        xml = E.toast_xml(title, body)
        script = E._PS_TOAST % (base64.b64encode(xml.encode("utf-8")).decode("ascii"), E._PS_APP_ID)
        enc = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        subprocess.Popen(["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                          "-EncodedCommand", enc], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:  # noqa: BLE001 - a notification fault must never reach the judge path
        pass


def _interactive() -> bool:
    return os.environ.get("LLMWAF_NONINTERACTIVE") != "1" and sys.stdin is not None and sys.stdin.isatty() \
        and sys.stdout.isatty()


def require_consent(name: str, cat) -> Dict[str, Any]:
    """Stock runtimes pass. A fork / patch / companion passes once its fingerprint is approved; otherwise ask on a
    terminal, or defer ("consent") with one desktop notification per fingerprint."""
    c = classify(name, cat)
    if approved(name, c, cat):
        return c
    lines = ["%s needs a non-stock runtime:" % name] + ["  - " + w for w in c["why"]]
    if _interactive():
        print("\n".join(lines), file=sys.stderr)
        if input("Build/run it? [y/N] ").strip().lower() in ("y", "yes"):
            return approve(name, cat)
        raise _deferred("consent: declined for %s" % name, retry_after=3600)
    pend = _sp(name, ".consent-pending", cat)
    seen = None
    try:
        with open(pend, encoding="utf-8") as fh:
            seen = json.load(fh).get("fingerprint")
    except (OSError, ValueError):
        pass
    if seen != c["fingerprint"]:
        os.makedirs(state_dir(cat), exist_ok=True)
        with open(pend, "w", encoding="utf-8") as fh:
            json.dump(c, fh, indent=1)
        _notify("llmwaf: approve %s?" % name,
                "%s. Run: python serve.py approve %s" % ("; ".join(c["why"]), name))
    raise _deferred("consent: %s needs approval (%s); run `python serve.py approve %s`" % (
        name, "; ".join(c["why"]), name), retry_after=900)


def _launch(name, ttl, load_timeout, cat) -> Dict[str, Any]:
    entry = cat["models"][name]
    m = localize.describe_model(name, cat)
    if not m["present"]:
        raise _deferred("loading: %s is not localized (python localize.py model %s)" % (name, name), retry_after=300)
    require_consent(name, cat)                        # before any build or launch
    rt_name = m["runtime"]
    rt = runtime(cat, rt_name)
    if not os.path.isfile(rt["exe"]):
        blog = _sp("build-" + rt_name, ".started", cat)
        if not os.path.exists(blog) or time.time() - os.path.getmtime(blog) > 3 * 3600:
            os.makedirs(state_dir(cat), exist_ok=True)
            open(blog, "w").close()
            subprocess.Popen([sys.executable, os.path.abspath(__file__), "build", rt_name],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_detached())
        raise _deferred("loading: building runtime %s (%s@%s); see %s" % (
            rt_name, rt["git"], rt.get("ref") or rt["commit"][:10], _sp("build-" + rt_name, ".log", cat)), retry_after=600)
    fit = _fits(m["gguf"])
    port = free_port()
    args = [rt["exe"], "-m", m["gguf"], "--host", "127.0.0.1", "--port", str(port), "--alias", m["model_id"]]
    args += list(entry.get("server_args") or [])
    help_text = _flags(rt["exe"])
    if fit["paging"] and "--fit" in help_text:
        args += ["--fit", "on"]                       # llama.cpp moves what does not fit to system RAM itself
    elif fit["paging"] and "--n-cpu-moe" in help_text:
        args += ["-ngl", "99", "--n-cpu-moe", "99"]   # MoE experts in RAM, attention on the GPU
    else:
        args += ["-ngl", "99"]
    env = dict(os.environ, **{k: str(v) for k, v in (entry.get("env") or {}).items()})
    if rt.get("cuda_bin"):
        env["PATH"] = rt["cuda_bin"].replace("/", os.sep) + os.pathsep + env.get("PATH", "")
    os.makedirs(state_dir(cat), exist_ok=True)
    log = open(_sp(name, ".log", cat), "ab")
    srv = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, **_detached())
    backbone = "http://127.0.0.1:%d" % port
    st = {"name": name, "model": m["model_id"], "pid": srv.pid, "port": port, "backbone_url": backbone,
          "base_url": backbone, "runtime": rt_name, "paging": fit["paging"], "fit": fit, "args": args[1:],
          "started": time.time(), "ttl": int(ttl), "dialect": m["dialect"]}
    _save(name, dict(st, state="loading"), cat)
    if not _wait_healthy(backbone, [srv.pid], load_timeout):
        kill_tree(srv.pid)
        tail = _tail(_sp(name, ".log", cat))
        _save(name, dict(st, state="failed", why=tail), cat)
        import jit
        if jit._MEM_WORDS.search(tail):
            raise _deferred("oom: %s did not load on %s (%s)" % (name, rt_name, tail[-160:]), retry_after=600)
        raise _deferred("loading: %s did not come up on %s within %ds (%s)" % (name, rt_name, load_timeout, tail[-160:]),
                        retry_after=120)
    if entry.get("companion") == "clef2-head":
        cport = free_port()
        cmd = ["uv", "run", "--no-project", "--with", "numpy", "--with", "safetensors", "--with", "tokenizers",
               "--with", "gguf", "python", os.path.join(HERE, "clef2_head.py"), "--model-dir", m["dir"], "serve",
               "--gguf", m["gguf"], "--head-dir", m["dir"], "--llama-url", backbone, "--port", str(cport),
               "--name", m["model_id"]]
        comp = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, **_detached())
        st.update(companion_pid=comp.pid, companion_port=cport, base_url="http://127.0.0.1:%d" % cport)
        if not _wait_healthy(st["base_url"], [comp.pid, srv.pid], 300):
            kill_tree(comp.pid)
            kill_tree(srv.pid)
            _save(name, dict(st, state="failed", why=_tail(_sp(name, ".log", cat))), cat)
            raise _deferred("loading: %s head server did not come up (%s)" % (name, _tail(_sp(name, ".log", cat))[-160:]),
                            retry_after=120)
    st["state"] = "paging" if fit["paging"] else "up"
    _save(name, st, cat)
    _note(st["base_url"], m["model_id"], True, m["dialect"])
    touch(name, cat)
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "watch", name, "--ttl", str(int(ttl))],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_detached())
    return st


def _tail(path: str, n: int = 1200) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _note(base_url: str, model: str, loaded: bool, dialect: Optional[str] = None) -> None:
    """Route the proxy to (or away from) a runtime launched here as soon as it is up (or down)."""
    try:
        import runtimes
        runtimes.note(base_url, model, loaded, server="llama.cpp", dialects=[dialect] if dialect else None)
    except Exception:  # noqa: BLE001 - routing catches up at the next runtimes poll
        pass


def down(name: str, cat=None, why: str = "stopped") -> None:
    st = load(name, cat)
    for k in ("companion_pid", "pid"):
        kill_tree(st.get(k))
    if st.get("base_url") and st.get("model"):
        _note(st["base_url"], st["model"], False)
    if st:
        _save(name, dict(st, state=why, stopped=time.time()), cat)


def watch(name: str, ttl: int, cat=None, poll: float = 10.0) -> int:
    """Stop the model once it has been idle for ttl seconds, or once either of its processes dies."""
    used = _sp(name, ".used", cat)
    st = load(name, cat)
    pid0 = st.get("pid")
    while True:
        time.sleep(poll)
        st = load(name, cat)
        if st.get("pid") != pid0:                     # relaunched by someone else: that launch has its own watchdog
            return 0
        try:
            idle = time.time() - os.path.getmtime(used)
        except OSError:
            idle = ttl + 1
        if idle > ttl:
            down(name, cat, why="idle")
            return 0
        if not alive(st.get("pid")) or (st.get("companion_pid") and not alive(st.get("companion_pid"))):
            down(name, cat, why="died")
            return 0


def running(cat=None) -> Dict[str, Dict[str, Any]]:
    out = {}
    d = state_dir(cat)
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            st = load(f[:-5], cat)
            if st.get("state") in ("up", "paging") and alive(st.get("pid")):
                out[f[:-5]] = st
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("up", "down", "status", "build", "watch", "approve", "revoke", "consent"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--ttl", type=int, default=600)
    a = ap.parse_args(argv)
    cat = localize.catalog()
    if a.cmd == "build":
        return build(cat, a.name)
    if a.cmd == "watch":
        return watch(a.name, a.ttl, cat)
    if a.cmd == "down":
        down(a.name, cat)
        return 0
    if a.cmd in ("approve", "revoke"):
        c = approve(a.name, cat, revoke=a.cmd == "revoke")
        print("%s %s (%s, fingerprint %s)" % ("revoked" if a.cmd == "revoke" else "approved", a.name, c["class"],
                                            c["fingerprint"][:12]))
        for w in c["why"]:
            print("  - " + w)
        return 0
    if a.cmd == "consent":
        out = {}
        for n in cat["models"]:
            try:
                c = classify(n, cat)
                out[n] = {"class": c["class"], "approved": approved(n, c, cat), "why": c["why"]}
            except Exception as exc:  # noqa: BLE001
                out[n] = {"error": str(exc)}
        print(json.dumps(out, indent=1))
        return 0
    if a.cmd == "status":
        print(json.dumps(running(cat), indent=1))
        return 0
    try:
        print(json.dumps(up(a.name, ttl=a.ttl, cat=cat), indent=1))
        return 0
    except Exception as exc:  # noqa: BLE001
        print("not up: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
