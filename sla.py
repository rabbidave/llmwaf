# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""sla.py - safeagents expects an SLA for its phase judges; if there is none, it builds one from BrowseSafe++.

An SLA here is the set of per-cell thresholds ("phase/judge" -> tau) that bench/sla_plan.py certifies on the
BrowseSafe++ corpus: P(benign false-trigger rate > alpha) <= delta, split alpha/k over the k cells, certified
only on the longest scored prefix of the SDK's seeded selection order (a uniform random sample), with the
corpus size the chosen confidence needs ("auto" checkpoint, see bench/sla_plan.py) and a current_sla.md that
says at any time what the scores so far support and how long the rest will take.
Only calibrated cells carry kill authority (enforcer) and only they escalate observe -> lockdown
(escalation.py). Where the thresholds come from, in order:

  1. phases.thresholds in event_schema.json   pasted by hand from a run; always wins when non-empty
  2. <sla.dir>/current.json                    written by the calibrator below; used only for cells whose
                                               judge identity (kind, weights, quant, prompt) still matches
                                               the configured judge -- swap a model and its cells go stale
  3. nothing                                   triggers alert/block but never kill or escalate

When the proxy starts in observe with no SLA (or with stale cells), Calibrator runs the BrowseSafe++ SDK
(`browsesafe-pp`, a dependency of the service) in the background: bench/bsp_corpus.py scores the corpus
through the configured judges at every phase input, in the seeded selection order; bench/sla_plan.py
certifies what the scored prefix supports. It works through `checkpoints` (growing --n-pairs over that
order; scored pages are reused), so a first SLA lands early and the "auto" stage makes it sufficient. Each stage that certifies
at least one new cell rewrites current.json and notifies.

current.json lives under the safeagents folder by default, which register_safeagents_task.ps1 locks to
Administrators: a threshold file grants kill authority and must not be writable by the agents it governs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import shutil
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "bench")
SDK_MODULE = "browsesafe_pp"
# The dependency as the service installs it (not on PyPI): v0.2.0 pinned by commit, override with
# SAFEAGENTS_BROWSESAFE (a path to a checkout, a wheel, or another pip spec).
SDK_SPEC = "browsesafe-pp @ git+https://github.com/perplexityai/browsesafe-plus-plus"   # latest; the dataset commit each run used is recorded

DEFAULTS: Dict[str, Any] = {
    "dir": "sla",                     # relative to the safeagents folder (Administrators-only once locked)
    "auto_calibrate": True,           # build one at observe start when none is usable
    "alpha": 0.05,
    "delta": 0.05,
    "view": "markdown",
    "split": "train",
    "inputs": "raw,regex,norm",       # = phases payload, regex, normalized
    "checkpoints": [2000, "auto"],    # --n-pairs per stage: int, "auto" (what the settings below need), None = all
    "confidence": 0.95,               # level of every reported interval and of the DKW shape bound
    "epsilon": 0.03,                  # DKW: max CDF gap between the sample and the corpus for any page covariate
    "use": 0.5,                       # the certified tau must spend >= this share of the per-cell FPR budget
    "halfwidth": 0.02,                # reported FPR / recall within +-halfwidth at `confidence`
    "timeout": 180,
    "judge_wait_poll_s": 30,          # while the judges' servers do not answer, re-check this often
    "ensure_judges": True,            # servers up but a judge not resident: load it (models.py ensure verify)
    "ensure_retry_s": 600,            # ... at most this often, so a refused/failed load is not retried in a loop
    "max_evictions": 5,               # judges dropped out of memory mid-stage this often: stop and say so
    "concurrency": {},                # judge -> simultaneous requests from the scorer (match LM Studio's parallel slots)
    "retry_passes": 1,                # errored calls (timeouts) are re-queued this many times at the end of a stage
    "seed_db": None,                  # a bsp_corpus db merged in before scoring (relative to the safeagents folder),
                                      # e.g. F3's eval scores: pairs it already scored are not scored again
}
RC_JUDGES_UNREACHABLE = 3             # bench/bsp_corpus.py circuit breaker
RC_GPU_GATE = 4                       # models.py refused to load: LM Studio not pinned to the dGPU
RC_JUDGE_NOT_RESIDENT = 5             # bench/bsp_corpus.py: a judge is no longer loaded (would be JIT-loaded)


def config(schema_cfg: Optional[dict]) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg.update(((schema_cfg or {}).get("sla") or {}))
    for k in ("alpha", "delta"):
        if not 0.0 < float(cfg[k]) < 1.0:
            raise ValueError("sla.%s must be in (0, 1)" % k)
    if not isinstance(cfg["checkpoints"], list) or not cfg["checkpoints"]:
        raise ValueError("sla.checkpoints must be a non-empty list of pair counts (null = all)")
    if any(c is not None and c != "auto" and (not isinstance(c, int) or isinstance(c, bool) or c <= 0)
           for c in cfg["checkpoints"]):
        raise ValueError('sla.checkpoints entries must be positive integers, "auto" or null')
    for k, hi in (("confidence", 1.0), ("epsilon", 1.0), ("use", 1.0), ("halfwidth", 0.5)):
        if not 0.0 < float(cfg[k]) < hi:
            raise ValueError("sla.%s must be in (0, %s)" % (k, hi))
    if not set(str(cfg["inputs"]).split(",")) <= {"raw", "regex", "norm"}:
        raise ValueError("sla.inputs must be a comma list of raw|regex|norm")
    if not isinstance(cfg["concurrency"], dict) or any(
            not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 64 for v in cfg["concurrency"].values()):
        raise ValueError("sla.concurrency must map judge names to integers 1..64")
    if not isinstance(cfg["retry_passes"], int) or not 0 <= cfg["retry_passes"] <= 10:
        raise ValueError("sla.retry_passes must be an integer 0..10")
    return cfg


def sla_dir(cfg: Dict[str, Any]) -> str:
    d = os.environ.get("SAFEAGENTS_SLA_DIR") or os.path.expanduser(str(cfg["dir"]))
    return d if os.path.isabs(d) else os.path.join(HERE, d)


def judge_ident(spec: Dict[str, Any]) -> str:
    """What must stay the same for a threshold to stay valid: transport kind, which weights at which quant,
    and how the content is put to the model. Endpoint, timeout and LM Studio's instance suffix are not."""
    if spec.get("kind") == "chain":
        # the chain as one cell: its stages' identities, in order, with how each fails and defers, plus the question
        import chain as chain_mod
        cfg = chain_mod.config(spec)
        ident = {"kind": "chain", "unsure_above": cfg["unsure_above"], "question": chain_mod.QUESTION,
                 "stages": [{"judge": judge_ident((spec.get("members") or {}).get(s["judge"]) or {}),
                             "on_timeout": s["on_timeout"], "defer": bool(s.get("defer"))} for s in cfg["stages"]]}
        return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]
    load = spec.get("load") or {}
    weights = ("%s@%s" % (load.get("match"), load.get("quant"))) if load.get("match") else spec.get("model")
    ident = {"kind": spec.get("kind"), "weights": weights, "chunk_tokens": spec.get("chunk_tokens"),
             "criteria": spec.get("criteria"), "instruction": spec.get("instruction"), "questions": spec.get("questions")}
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]


def sdk_status() -> Dict[str, Any]:
    spec = importlib.util.find_spec(SDK_MODULE)
    if spec is None:
        return {"available": False, "module": SDK_MODULE, "install": os.environ.get("SAFEAGENTS_BROWSESAFE") or SDK_SPEC}
    ver = None
    try:
        from importlib.metadata import version
        ver = version("browsesafe-pp")
    except Exception:  # noqa: BLE001
        pass
    return {"available": True, "module": SDK_MODULE, "version": ver}


class SLA:
    """Holds current.json, answers 'which thresholds apply to these judges', runs the calibrator."""

    def __init__(self, schema_cfg: Optional[dict], schema_path: Optional[str] = None,
                 runner: Optional[Callable[[List[str], str], int]] = None,
                 notify: Optional[Callable[..., Any]] = None, python: Optional[str] = None,
                 loader: Optional[Callable[[List[str]], int]] = None):
        self.schema_cfg = schema_cfg or {}
        self.schema_path = schema_path
        self.cfg = config(self.schema_cfg)
        self.dir = sla_dir(self.cfg)
        self.path = os.path.join(self.dir, "current.json")
        self.runner = runner or _run
        self.notify = notify or (lambda *a, **k: None)
        self.python = python or sys.executable
        self.loader = loader or self._load_judges
        self._last_load_attempt = 0.0
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.version = 0                         # bumps whenever current.json is (re)written
        self.cal: Dict[str, Any] = {"state": "idle"}
        self._current: Optional[Dict[str, Any]] = None
        self._load()

    # -- current.json ---------------------------------------------------------------------------------
    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                self._current = json.load(fh)
        except (OSError, ValueError):
            self._current = None

    def current(self) -> Optional[Dict[str, Any]]:
        return self._current

    def _write(self, doc: Dict[str, Any]) -> None:
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, default=str)
        os.replace(tmp, self.path)
        with self._lock:
            self._current = doc
            self.version += 1

    # -- which thresholds apply -----------------------------------------------------------------------
    def effective(self, phase_cfg: Dict[str, Any], judge_specs: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Any]]:
        manual = dict(phase_cfg.get("thresholds") or {})
        if manual:
            return manual, {"source": "config", "cells": sorted(manual)}
        cur = self._current or {}
        idents = cur.get("judge_idents") or {}
        out, stale = {}, []
        for cell, tau in (cur.get("thresholds") or {}).items():
            judge = cell.split("/", 1)[-1]
            spec = judge_specs.get(judge)
            if judge in phase_cfg.get("judges", []) and spec is not None and idents.get(judge) == judge_ident(spec):
                out[cell] = float(tau)
            else:
                stale.append(cell)
        info = {"source": "sla" if out else "none", "cells": sorted(out), "stale": sorted(stale),
                "established_at": cur.get("established_at"), "alpha": cur.get("alpha"), "delta": cur.get("delta"),
                "run": cur.get("run")}
        return out, info

    def needs_calibration(self, phase_cfg: Dict[str, Any], judge_specs: Dict[str, Dict[str, Any]]) -> bool:
        th, info = self.effective(phase_cfg, judge_specs)
        if info["source"] == "config":
            return False
        want = {"%s/%s" % (p, j) for p in ("payload", "regex", "normalized") for j in phase_cfg.get("judges", [])}
        if not want <= set(th):
            return True
        # Every cell is calibrated, but on fewer pairs than the last configured checkpoint: the build was cut short
        # (restart, crash) or the checkpoints were raised. Resume it; resumed builds skip finished stages.
        return _pairs_rank((self._current or {}).get("pairs")) < _pairs_rank(self.target(self.cfg["checkpoints"][-1], phase_cfg))

    def _first_stage(self, judges: List[str], judge_specs: Dict[str, Dict[str, Any]]) -> int:
        """Index of the first checkpoint not yet certified for these judges (0 if the current SLA does not cover them)."""
        th, _ = self.effective({"judges": judges, "thresholds": {}}, judge_specs)
        want = {"%s/%s" % (p, j) for p in ("payload", "regex", "normalized") for j in judges}
        if not want <= set(th):
            return 0
        done = _pairs_rank((self._current or {}).get("pairs"))
        for i, n in enumerate(self.cfg["checkpoints"]):
            if _pairs_rank(self.target(n, {"judges": judges})) > done:
                return i
        return len(self.cfg["checkpoints"])

    def target(self, n: Any, phase_cfg: Dict[str, Any]) -> Any:
        """A checkpoint as a pair count: "auto" = what alpha/delta/confidence/epsilon/use/halfwidth need for these
        cells (bench/sla_plan.requirements), with the error rate the last report measured."""
        if n != "auto":
            return n
        sys.path.insert(0, BENCH)
        import sla_plan
        c = self.cfg
        last = _read_json(os.path.join(self.dir, "current_sla.json")) or {}
        cells = len(phase_cfg.get("judges") or []) * len(str(c["inputs"]).split(","))
        return sla_plan.requirements(alpha=c["alpha"], delta=c["delta"], cells=max(1, cells), confidence=c["confidence"],
                                     epsilon=c["epsilon"], use=c["use"], halfwidth=c["halfwidth"],
                                     error_rate=((last.get("requirements") or {}).get("error_rate") or 0.0))["pairs"]

    def status(self) -> Dict[str, Any]:
        cal = dict(self.cal)
        db = cal.get("db")
        if db and cal.get("state") in ("scoring", "certifying"):
            cal["scored_rows"] = _count_rows(db)
        rep = _read_json(os.path.join(self.dir, "current_sla.json")) or {}
        return {"path": self.path, "current": {k: (self._current or {}).get(k) for k in
                ("established_at", "alpha", "delta", "cells", "view", "pairs", "run", "not_certifiable", "status",
                 "target_pairs", "confidence", "attestation")} if self._current else None, "calibration": cal, "sdk": sdk_status(),
                "report": {"status": rep.get("status"), "prefix_pairs": rep.get("prefix_pairs"),
                           "target_pairs": (rep.get("requirements") or {}).get("pairs"), "unmet": rep.get("unmet"),
                           "eta_hours": rep.get("eta_hours"), "md": os.path.join(self.dir, "current_sla.md"),
                           "attestation": rep.get("attestation")} if rep else None}

    def report(self, judges: List[str]) -> Dict[str, Any]:
        """The current SLA from whatever is scored now (bench/sla_plan.py), without scoring or changing current.json."""
        rc = self.runner(self._plan_cmd(judges, self.dir), os.path.join(self.dir, "calibration.log"))
        return {"rc": rc, "report": self.status().get("report")}

    def _plan_cmd(self, judges: List[str], out: str) -> List[str]:
        c = self.cfg
        return [self.python, os.path.join(BENCH, "sla_plan.py"), "--db", os.path.join(self.dir, "scores.sqlite"),
                "--judges", ",".join(judges), "--inputs", c["inputs"], "--view", c["view"],
                "--alpha", str(c["alpha"]), "--delta", str(c["delta"]), "--confidence", str(c["confidence"]),
                "--epsilon", str(c["epsilon"]), "--use", str(c["use"]), "--halfwidth", str(c["halfwidth"]), "--out", out,
                "--attest"] + (["--schema", self.schema_path] if self.schema_path else [])

    # -- calibrator -----------------------------------------------------------------------------------
    def start_calibration(self, judges: List[str], judge_specs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return {"started": False, "state": self.cal.get("state")}
            sdk = sdk_status()
            if not sdk["available"]:
                self.cal = {"state": "sdk_missing", "install": sdk["install"], "at": time.time()}
                self.notify("sla", "safeagents: no SLA, cannot build one",
                            "BrowseSafe++ SDK (%s) is not installed in the proxy's environment; phase triggers "
                            "will alert but never kill or escalate. Install: %s" % (SDK_MODULE, sdk["install"]))
                return {"started": False, "state": "sdk_missing"}
            self._thread = threading.Thread(target=self._calibrate, args=(list(judges), dict(judge_specs)),
                                            name="safeagents-sla-calibrator", daemon=True)
            self.cal = {"state": "starting", "at": time.time(), "judges": list(judges)}
            self._thread.start()
            return {"started": True}

    def _calibrate(self, judges: List[str], judge_specs: Dict[str, Dict[str, Any]]) -> None:
        c = self.cfg
        os.makedirs(self.dir, exist_ok=True)
        db = os.path.join(self.dir, "scores.sqlite")
        log = os.path.join(self.dir, "calibration.log")
        if c.get("seed_db"):
            seed = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.expanduser(c["seed_db"]))
            added = merge_scores(db, seed)
            with open(log, "a", encoding="utf-8") as f:
                f.write("%s seed %s: %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), seed,
                                              added if isinstance(added, str) else "%d scored rows merged" % added))
        idents = {j: judge_ident(judge_specs[j]) for j in judges if j in judge_specs}
        self.notify("sla", "safeagents: building an SLA from BrowseSafe++",
                    "No usable SLA for %s. Scoring the corpus in the background (observe continues); you will be "
                    "notified when calibrated cells can escalate to lockdown." % ", ".join(judges))
        best = len((self.effective({"judges": judges, "thresholds": {}}, judge_specs))[0])
        i, dead_while_up, evictions = self._first_stage(judges, judge_specs), 0, 0
        if i:
            self.notify("sla", "safeagents: resuming the SLA build",
                        "The current SLA covers %s pairs; continuing at checkpoint %d/%d (%s pairs)." % (
                            (self._current or {}).get("pairs"), i + 1, len(c["checkpoints"]),
                            c["checkpoints"][i] if i < len(c["checkpoints"]) else "-"))
        while i < len(c["checkpoints"]):
            n_pairs = self.target(c["checkpoints"][i], {"judges": judges})
            stage = "%d/%d" % (i + 1, len(c["checkpoints"]))
            self._wait_for_judges(judges, judge_specs, stage)
            self.cal = {"state": "scoring", "stage": stage, "n_pairs": n_pairs, "db": db, "log": log,
                        "judges": judges, "at": time.time()}
            # --online: the corpus tracks its latest revision, which may not be in the local cache yet
            cmd = [self.python, os.path.join(BENCH, "bsp_corpus.py"), "--online", "--judges", ",".join(judges),
                   "--inputs", c["inputs"], "--views", c["view"], "--split", c["split"], "--db", db,
                   "--timeout", str(c["timeout"])]
            if self.schema_path:
                cmd += ["--schema", self.schema_path]
            if n_pairs:
                cmd += ["--n-pairs", str(n_pairs)]
            for j in judges:
                if j in c["concurrency"]:
                    cmd += ["--concurrency", "%s=%d" % (j, c["concurrency"][j])]
            if c["retry_passes"] != 1:
                cmd += ["--retry-passes", str(c["retry_passes"])]
            rc = self.runner(cmd, log)
            if rc == 0:
                dead_while_up = 0
            if rc == RC_JUDGE_NOT_RESIDENT:
                # a judge left memory mid-stage (unloaded by hand, TTL, another load): scoring on would JIT-load it
                # with defaults. Back to the top: _wait_for_judges loads it again, scored rows are kept.
                evictions += 1
                if evictions > int(c.get("max_evictions", 5)):
                    self.cal = {"state": "failed", "stage": stage, "step": "bsp_corpus",
                                "reason": "judges keep dropping out of memory", "log": log, "at": time.time()}
                    self.notify("sla", "safeagents: SLA build stopped",
                                "The judges were unloaded %d times during stage %s. Is something else loading models "
                                "into LM Studio (UI chat, another client)? Log: %s" % (evictions, stage, log))
                    return
                self._last_load_attempt = 0.0
                continue
            if rc == RC_JUDGES_UNREACHABLE:
                # judges went away mid-stage: wait for them and resume this stage. If their servers answer but
                # every call still errors (model not loaded, wrong identifier), give up after 3 tries.
                if all(_server_up(u) for u in {sp.get("base_url") for sp in _leaves(judges, judge_specs)} - {None}):
                    dead_while_up += 1
                    if dead_while_up >= 3:
                        self.cal = {"state": "failed", "stage": stage, "step": "bsp_corpus",
                                    "reason": "judge servers answer but every judge call errors (models not loaded?)",
                                    "log": log, "at": time.time()}
                        self.notify("sla", "safeagents: SLA build stopped",
                                    "LM Studio answers but every judge call fails -- are the judge models loaded? "
                                    "Run models.py load verify, then POST /api/sla {\"action\": \"calibrate\"}. Log: %s" % log)
                        return
                    time.sleep(float(self.cfg.get("judge_wait_poll_s", 30)) * dead_while_up)
                continue
            if rc != 0:
                self.cal = {"state": "failed", "stage": stage, "step": "bsp_corpus", "rc": rc, "log": log, "at": time.time()}
                self.notify("sla", "safeagents: SLA calibration failed", "bsp_corpus exited %s at stage %s; see %s" % (rc, stage, log))
                return
            run = os.path.join(self.dir, "runs", time.strftime("%Y%m%d-%H%M%S"))
            self.cal.update({"state": "certifying", "run": run})
            rc = self.runner(self._plan_cmd(judges, run), log)
            rep = _read_json(os.path.join(run, "current_sla.json"))
            if rc != 0 or rep is None:
                self.cal = {"state": "failed", "stage": stage, "step": "sla_plan", "rc": rc, "log": log, "at": time.time()}
                self.notify("sla", "safeagents: SLA calibration failed", "sla_plan exited %s at stage %s; see %s" % (rc, stage, log))
                return
            for name in ("current_sla.json", "current_sla.md", "current_sla.ocsf.json"):   # latest report + evidence
                if os.path.exists(os.path.join(run, name)):
                    shutil.copyfile(os.path.join(run, name), os.path.join(self.dir, name))
            cells = rep.get("cells") or {}
            th = {k: v["tau"] for k, v in cells.items() if v.get("certifiable")}
            req = rep.get("requirements") or {}
            if th and len(th) >= best:
                best = len(th)
                self._write({"thresholds": th, "judge_idents": idents, "alpha": c["alpha"], "delta": c["delta"],
                             "confidence": c["confidence"], "cells": len(cells), "per_cell_alpha": req.get("per_cell_alpha"),
                             "view": c["view"], "not_certifiable": {k: v for k, v in cells.items() if not v.get("certifiable")},
                             "pairs": ("all" if n_pairs is None and rep.get("prefix_pairs") == rep.get("selection_pairs")
                                       else rep.get("prefix_pairs")), "target_pairs": req.get("pairs"), "status": rep.get("status"),
                             "system": rep.get("system"), "attestation": rep.get("attestation"), "run": run, "established_at": time.time(),
                             "sdk": sdk_status().get("version"),
                             "source": "BrowseSafe++ via bench/bsp_corpus.py + bench/sla_plan.py (seeded-selection prefix)"})
                self.notify("sla", "safeagents: SLA %s (%d/%d cells, %s of %s pairs)" % (
                                rep.get("status"), len(th), len(cells), rep.get("prefix_pairs"), req.get("pairs")),
                            "P(false-trigger rate > %s) <= %s on BrowseSafe++. Calibrated detections can now escalate "
                            "observe -> lockdown. Report: %s" % (c["alpha"], c["delta"], os.path.join(self.dir, "current_sla.md")))
            i += 1
        self.cal = {"state": "done" if best else "not_certifiable", "db": db, "log": log, "at": time.time(),
                    "cells": best}
        if not best:
            self.notify("sla", "safeagents: no cell certifiable yet",
                        "The corpus did not hold enough benign pages per cell; see %s" % log)


    def _wait_for_judges(self, judges: List[str], judge_specs: Dict[str, Dict[str, Any]], stage: str) -> None:
        """Block (this background thread only) until every judge's server answers AND every judge is resident.

        Up is not enough: scoring a judge that is not loaded makes LM Studio just-in-time load it with its defaults
        (and, with "unload previous JIT model", the three judges evict each other on every page; on 2026-12-03 they
        also landed on the CPU). So a judge that is not resident is LOADED here (models.py ensure verify: right
        quant, batch and context, GPU-gated), not waited for in silence."""
        urls = sorted({sp.get("base_url") or "" for sp in _leaves(judges, judge_specs)} - {""})
        announced, gate_told = False, None
        while True:
            down = [u for u in urls if not _server_up(u)]
            missing: Dict[str, List[str]] = {}
            if not down:
                missing = {u: m for u, m in _not_loaded(judges, judge_specs).items() if m}
                down = ["%s (not loaded: %s)" % (u, ", ".join(m)) for u, m in missing.items()]
            if not down:
                if announced:
                    self.notify("sla", "safeagents: judges ready", "All judges resident; resuming the SLA build at stage %s." % stage)
                return
            if missing and self.cfg.get("ensure_judges", True) and \
                    time.time() - self._last_load_attempt >= float(self.cfg.get("ensure_retry_s", 600)):
                self._last_load_attempt = time.time()
                self.cal = {"state": "loading_judges", "stage": stage, "missing": down, "at": time.time()}
                rc = self.loader(list(judges))
                if rc == RC_GPU_GATE and gate_told is None:
                    gate_told = True
                    self.notify("sla", "safeagents: SLA build paused (GPU)",
                                "LM Studio is not pinned to the judge GPU, so the judges were not loaded (they would "
                                "run on the wrong GPU or the CPU). Pin it (LM Studio hardware-config.json); the build resumes by itself.")
                continue                      # re-check residency right away
            self.cal = {"state": "waiting_judges", "stage": stage, "down": down, "at": time.time()}
            if not announced:
                self.notify("sla", "safeagents: SLA build paused",
                            "Judge(s) not ready: %s. The build resumes by itself when they are; observe continues "
                            "meanwhile." % ", ".join(down))
                announced = True
            time.sleep(float(self.cfg.get("judge_wait_poll_s", 30)))

    def _load_judges(self, judges: List[str]) -> int:
        """models.py ensure verify for these judges, in the calibration log. GPU-gated inside models.py."""
        cmd = [self.python, os.path.join(HERE, "models.py"), "ensure", "verify", "--judges", ",".join(judges)]
        if self.schema_path:
            cmd += ["--config", self.schema_path, "--sync-config"]
        return self.runner(cmd, os.path.join(self.dir, "calibration.log"))


def _auth_headers(spec: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """The judge's credentials, sent exactly as its judge calls send them (LM Studio with auth on rejects an
    anonymous GET /api/v1/models; on 2026-12-05 that kept the SLA build waiting for judges that were loaded)."""
    key = (spec or {}).get("api_key")
    if not key:
        try:
            import http_judge as hj
            key = hj.resolve_api_key(None)
        except Exception:  # noqa: BLE001 - no client module / no key: anonymous
            key = None
    return {"Authorization": "Bearer " + key} if key else {}


def _pairs_rank(n: Any) -> float:
    """Order checkpoints and current.json "pairs": an int, or None / "all" = the whole corpus."""
    if n is None or n == "all":
        return float("inf")
    try:
        return float(n)
    except (TypeError, ValueError):
        return 0.0


def _loaded_models(base_url: str, timeout: float = 5.0, headers: Optional[Dict[str, str]] = None) -> Optional[set]:
    """Identifiers of loaded instances on an LM Studio server (GET /api/v1/models). None when the server does
    not offer that listing (llama.cpp serves only what it was started with, so it counts as loaded). A timeout or
    refused call is NOT "no listing": it returns an empty set (nothing known to be loaded), so a busy LM Studio
    can no longer wave the build through to JIT-loaded judges."""
    req = urllib.request.Request(base_url.rstrip("/") + "/api/v1/models", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            doc = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return None if e.code in (404, 405, 501) else set()
    except Exception:  # noqa: BLE001
        return set()
    items = doc.get("models") if isinstance(doc, dict) else None
    if not isinstance(items, list):
        items = doc.get("data") if isinstance(doc, dict) else None
    if not isinstance(items, list):
        return None
    out = set()
    for m in items:
        for inst in (m.get("loaded_instances") or []) if isinstance(m, dict) else []:
            if isinstance(inst, dict):
                out.update(str(inst[k]) for k in ("id", "identifier", "instance_id") if inst.get(k))
            elif isinstance(inst, str):
                out.add(inst)
    return out


def _leaves(judges: List[str], judge_specs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The model judges behind these names: a cascade 'decision>lm' stands for its two stages."""
    out = []
    for j in judges:
        spec = judge_specs.get(j) or {}
        if spec.get("kind") == "chain":       # its stages, except those loaded on demand (jit_ttl)
            out += [m for m in (spec.get("members") or {}).values() if not m.get("jit_ttl")]
            continue
        if spec.get("jit_ttl") or spec.get("source"):   # loaded/launched per call (jit.py, serve.py): not resident
            continue
        out += list(spec.get("stages") or []) if spec.get("kind") == "cascade" else [spec]
    return out


def _not_loaded(judges: List[str], judge_specs: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    by_url: Dict[str, List[str]] = {}
    hdrs: Dict[str, Dict[str, str]] = {}
    for spec in _leaves(judges, judge_specs):
        if spec.get("base_url") and spec.get("model"):
            by_url.setdefault(spec["base_url"], []).append(spec["model"])
            hdrs.setdefault(spec["base_url"], _auth_headers(spec))
    out: Dict[str, List[str]] = {}
    for url, models in by_url.items():
        loaded = _loaded_models(url, headers=hdrs.get(url))
        out[url] = [] if loaded is None else [m for m in models if m not in loaded]
    return out


def _server_up(base_url: str, timeout: float = 5.0) -> bool:
    for path in ("/v1/models", "/props"):
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=timeout) as r:
                if r.status < 500:
                    return True
        except urllib.error.HTTPError as e:
            if e.code < 500:
                return True
        except Exception:  # noqa: BLE001 - refused / timeout / DNS: down
            pass
    return False


_JOBS: List[Any] = []   # Windows job handles; must stay open for the proxy's lifetime


def _bind_child_to_us(proc: "subprocess.Popen") -> None:
    """Windows: put the calibration child in a job object that is killed when the proxy's handle closes,
    i.e. when the proxy exits or is killed (Stop-Process, task restart). Otherwise an F3 bounce leaves the
    old scorer running next to the new one, both against the same DB and the same LM Studio."""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

        class IOC(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class EXT(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("Io", IOC), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
        k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        job = k32.CreateJobObjectW(None, None)
        info = EXT()
        info.Basic.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))   # ExtendedLimitInformation
        if k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
            _JOBS.append(job)
    except Exception:  # noqa: BLE001 - best effort; never block calibration on it
        pass


def _run(cmd: List[str], log: str) -> int:
    os.makedirs(os.path.dirname(log) or ".", exist_ok=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("\n%s  $ %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), " ".join(cmd)))
        fh.flush()
        # Same interpreter as the proxy: the SDK is a dependency of the service environment. Low priority so
        # calibration yields to live judging on the same machine.
        kw: Dict[str, Any] = {}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kw["preexec_fn"] = lambda: os.nice(10)
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=os.path.dirname(HERE), **kw)
        _bind_child_to_us(proc)
        return proc.wait()


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


SEED_TABLES = ("judges", "selection", "pages", "scores")


def merge_scores(db: str, seed: str) -> Any:
    """Merge a bsp_corpus db's rows into `db` in one transaction (INSERT OR IGNORE over the columns both have), so
    scores another run already made -- keyed by pair, arm, view, judge identity, input -- are reused. Returns the
    number of scored rows added, or a reason string; never raises (a failed seed only means more scoring)."""
    if not os.path.isfile(seed) or os.path.abspath(seed) == os.path.abspath(db):
        return "no seed db"
    try:
        con = sqlite3.connect(db, timeout=30)
        try:
            con.execute("ATTACH DATABASE ? AS seed", (seed,))     # only read from
            before = _count_rows(db) or 0
            with con:
                for t in SEED_TABLES:
                    sql = con.execute("SELECT sql FROM seed.sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
                    if not sql:
                        continue
                    con.execute(sql[0].replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
                    have = {r[1] for r in con.execute("PRAGMA main.table_info(%s)" % t)}
                    cols = ",".join(r[1] for r in con.execute("PRAGMA seed.table_info(%s)" % t) if r[1] in have)
                    con.execute("INSERT OR IGNORE INTO main.%s (%s) SELECT %s FROM seed.%s" % (t, cols, cols, t))
            con.execute("DETACH DATABASE seed")
        finally:
            con.close()
        return (_count_rows(db) or 0) - before
    except sqlite3.Error as exc:
        return "seed not merged (%s)" % exc


def _count_rows(db: str) -> Optional[int]:
    try:
        con = sqlite3.connect("file:%s?mode=ro" % db, uri=True, timeout=1)
        try:
            return con.execute("SELECT count(*) FROM scores WHERE error IS NULL").fetchone()[0]
        finally:
            con.close()
    except sqlite3.Error:
        return None
