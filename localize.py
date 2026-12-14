# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""localize.py - fetch the models and corpora safeagents uses with the hf CLI, pinned, and name models by their binary.

  python localize.py model clef-2          hf download <repo> <gguf + files> --revision <commit> into <root>/models/<repo>
  python localize.py corpus llmail         hf download --repo-type dataset into <LLMWAF_HOME>/corpora/...
  python localize.py all                   every model and corpus in localize.json
  python localize.py status [--json]       what is local, at which commit, and each model's id

Pinned: a catalogue entry without "revision" is resolved to the repo's current commit at its first localize and
written to <root>/localize.lock.json; every later run fetches that commit. Seeded: a file already on disk under a
seed dir (LM Studio's models folder) at <owner>/<repo>/<file> is hard-linked into place first, so hf download
checks it against the Hub's sha256 and keeps it instead of downloading it again (a 28 GB GGUF costs one hash).
Model ids come from the binary: Clef-2-Q2_K_XL.gguf -> clef-2@q2_k_xl, clairic-flash.Q2_K.gguf -> clairic-flash@q2_k.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from typing import Any, Dict, List, Optional

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:   # siblings, also under python -I
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = os.path.join(HERE, "localize.json")
_QUANT = re.compile(r"[-._](I?Q\d[A-Za-z0-9_]*|MXFP4[A-Za-z0-9_]*|BF16|F16|F32)$", re.I)


def catalog(path: str = CATALOG) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def root(cat: Optional[Dict[str, Any]] = None) -> str:
    cat = cat or catalog()
    return os.path.expanduser(os.environ.get("LLMWAF_LOCALIZE_ROOT") or cat.get("root") or "~/.llmwaf")


def home() -> str:
    """Where corpora live (bsp_corpus reads <LLMWAF_HOME>/corpora)."""
    return os.environ.get("LLMWAF_HOME") or HERE


def model_id(filename: str) -> str:
    """The id a binary goes by: lower-case stem, '@', lower-case quant (if the name carries one)."""
    stem = os.path.basename(filename)
    for ext in (".gguf", ".safetensors", ".bin"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
    stem = re.sub(r"-0000\d-of-0000\d$", "", stem)
    m = _QUANT.search(stem)
    return (stem[: m.start()].lower() + "@" + m.group(1).lower()) if m else stem.lower()


def _lock_path(cat) -> str:
    return os.path.join(root(cat), "localize.lock.json")


def lock(cat) -> Dict[str, Any]:
    try:
        with open(_lock_path(cat), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_lock(cat, data) -> None:
    os.makedirs(root(cat), exist_ok=True)
    tmp = _lock_path(cat) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, _lock_path(cat))


def resolve_revision(repo: str, kind: str = "model") -> str:
    url = "https://huggingface.co/api/%ss/%s" % ("dataset" if kind == "dataset" else "model", repo)
    req = urllib.request.Request(url)
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", "Bearer " + tok)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))["sha"]


def hf_cmd() -> List[str]:
    """The Hugging Face CLI: `hf` when installed, else `uvx hf` (uv fetches it on first use, as model cards do)."""
    exe = shutil.which("hf")
    if exe:
        return [exe]
    if shutil.which("uvx"):
        return [shutil.which("uvx"), "hf"]
    raise SystemExit("neither the hf CLI nor uv is installed (https://docs.astral.sh/uv/)")


def model_dir(cat, entry) -> str:
    return os.path.join(root(cat), "models", *entry["repo"].split("/"))


def corpus_dir(entry) -> str:
    d = entry.get("dir") or os.path.join("corpora", entry["repo"].split("/")[-1])
    return d if os.path.isabs(d) else os.path.join(home(), d)


def _seed(cat, entry, dest: str, files: List[str]) -> List[str]:
    """Hard-link files that already exist under a seed dir; returns the ones linked."""
    linked = []
    for sd in cat.get("seed_dirs") or []:
        src_dir = os.path.join(os.path.expanduser(sd), *entry["repo"].split("/"))
        for f in files:
            if any(c in f for c in "*?["):
                continue
            src, dst = os.path.join(src_dir, f), os.path.join(dest, f)
            if os.path.isfile(src) and not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                try:
                    os.link(src, dst)
                    linked.append(f)
                except OSError:
                    pass                                  # another volume: hf download fetches it
    return linked


def _pin(cat, name: str, entry: Dict[str, Any], kind: str) -> str:
    """The revision to fetch. Models are locked to their first-resolved commit (their code and weights run here).
    Corpora track the latest: re-resolved on every localize, the commit recorded in the lock for status and evidence."""
    if entry.get("revision"):
        return entry["revision"]
    lk = lock(cat)
    key = "%s:%s" % (kind, name)
    if kind == "corpus":
        lk[key] = {"repo": entry["repo"], "revision": resolve_revision(entry["repo"], entry.get("type", kind))}
        _save_lock(cat, lk)
    elif not (lk.get(key) or {}).get("revision"):
        lk[key] = {"repo": entry["repo"], "revision": resolve_revision(entry["repo"], entry.get("type", kind))}
        _save_lock(cat, lk)
    return lk[key]["revision"]


def _download(entry, files: List[str], rev: str, dest: str, repo_type: str) -> None:
    cmd = hf_cmd() + ["download", entry["repo"]] + files + ["--revision", rev, "--local-dir", dest]
    if repo_type == "dataset":
        cmd += ["--repo-type", "dataset"]
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("hf download %s failed (%d): %s" % (entry["repo"], r.returncode, (r.stderr or r.stdout)[-400:]))


def _sha256_of(dest: str, f: str) -> Optional[str]:
    """The Hub sha256 hf recorded for this file in <local-dir>/.cache/huggingface/download (LFS files only)."""
    p = os.path.join(dest, ".cache", "huggingface", "download", f + ".metadata")
    try:
        lines = open(p, encoding="utf-8").read().split()
        return lines[1] if len(lines) > 1 and re.fullmatch(r"[0-9a-f]{64}", lines[1]) else None
    except OSError:
        return None


def localize_model(name: str, cat=None) -> Dict[str, Any]:
    cat = cat or catalog()
    entry = cat["models"][name]
    dest = model_dir(cat, entry)
    os.makedirs(dest, exist_ok=True)
    rev = _pin(cat, name, entry, "model")
    files = [entry["gguf"]] + list(entry.get("files") or [])
    linked = _seed(cat, entry, dest, files)
    _download(entry, files, rev, dest, "model")
    out = describe_model(name, cat)
    out["seeded"] = linked
    return out


def describe_model(name: str, cat=None) -> Dict[str, Any]:
    cat = cat or catalog()
    entry = cat["models"][name]
    dest = model_dir(cat, entry)
    gguf = os.path.join(dest, entry["gguf"])
    return {"name": name, "repo": entry["repo"], "revision": entry.get("revision") or (lock(cat).get("model:" + name) or {}).get("revision"),
            "dir": dest, "gguf": gguf, "present": os.path.isfile(gguf), "model_id": model_id(entry["gguf"]),
            "sha256": _sha256_of(dest, entry["gguf"]), "bytes": os.path.getsize(gguf) if os.path.isfile(gguf) else None,
            "runtime": entry.get("runtime") or cat.get("default_runtime"), "dialect": entry.get("dialect", "chat"),
            "corpora": entry.get("corpora") or []}


def localize_corpus(name: str, cat=None) -> Dict[str, Any]:
    cat = cat or catalog()
    entry = cat["corpora"][name]
    dest = corpus_dir(entry)
    os.makedirs(dest, exist_ok=True)
    rev = _pin(cat, name, entry, "corpus")
    _download(entry, list(entry.get("files") or []), rev, dest, "dataset")
    return {"name": name, "repo": entry["repo"], "revision": rev, "dir": dest}


def models_for(corpus: str, cat=None) -> List[str]:
    """The catalogued models that go with a corpus."""
    cat = cat or catalog()
    return [n for n, e in cat["models"].items() if corpus in (e.get("corpora") or [])]


def status(cat=None) -> Dict[str, Any]:
    cat = cat or catalog()
    lk = lock(cat)
    out = {"root": root(cat), "models": {n: describe_model(n, cat) for n in cat["models"]}, "corpora": {}}
    for n, e in cat["corpora"].items():
        d = corpus_dir(e)
        want = e.get("files") or []
        present = all(os.path.exists(os.path.join(d, f)) for f in want) if want else os.path.isdir(d) and bool(os.listdir(d))
        out["corpora"][n] = {"repo": e["repo"], "dir": d, "present": present,
                             "revision": e.get("revision") or (lk.get("corpus:" + n) or {}).get("revision")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("model", "corpus", "all", "status"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    cat = catalog()
    if a.what == "status":
        st = status(cat)
        if a.json:
            print(json.dumps(st, indent=1))
            return 0
        print("root: %s" % st["root"])
        for n, m in st["models"].items():
            print("  model  %-12s %-34s %s  %s" % (n, m["model_id"], "local" if m["present"] else "MISSING",
                                                  (m["revision"] or "unpinned")[:12]))
        for n, c in st["corpora"].items():
            print("  corpus %-12s %-34s %s  %s" % (n, c["repo"], "local" if c["present"] else "MISSING",
                                                  (c["revision"] or "unpinned")[:12]))
        return 0
    todo = ([("model", n) for n in cat["models"]] + [("corpus", n) for n in cat["corpora"]]) if a.what == "all" \
        else [(a.what, a.name)]
    rc = 0
    for kind, n in todo:
        try:
            r = localize_model(n, cat) if kind == "model" else localize_corpus(n, cat)
            print("%s %s: %s" % (kind, n, json.dumps(r)))
        except Exception as exc:  # noqa: BLE001 - report each, go on with the rest
            rc = 1
            print("%s %s: FAILED %s" % (kind, n, exc), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
