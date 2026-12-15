# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""phase_engine.py - payload > regex > normalized > verdict, every judge firing at every phase.

One request, three views, N judges per view, all concurrently:

  payload     what was sent: the message text a model would read (judge_view.extract_text), as received
  regex       what the regex layer passes: llm-waf's regex_strip (invisible/tag chars removed, whitespace
              collapsed) applied to the payload
  normalized  what it means: judge_view.canonicalize(payload) -- tag channel decoded and LABELLED,
              entities/percent decoded, mixed-script look-alikes folded, base64/hex payloads decoded
  verdict     the fan-in: any (phase, judge) cell whose score crosses its threshold triggers

A judge may be a two-step cascade, 'decision>lm' (e.g. d1q>clairic): the decision model scores the view,
and only when that score is at or above phases.stage1 does the language model look; the cell's score is
the LM's (0.0 when it was not asked). One cell, one threshold, one SLA for the pair. phases.views limits
which views are judged (the default config: regex only -> regex > decision model > LM).

`normalized` is derived from the payload, not from the regex view, on purpose: regex_strip DELETES the
Unicode-tag channel that normalization decodes, so chaining them would hide exactly the smuggled text the
normalized phase exists to expose. The order is depth of processing, not a pipeline of outputs.

Each cell's threshold comes from the BrowseSafe++ conformal run (bsp_conformal.py --emit-thresholds), set
at alpha / (phases x judges) so that "any cell triggers" keeps the whole system's false-trigger rate at
alpha (union bound). Without a calibrated threshold a cell falls back to its judge's own decision.

Commitment (merkle-style, tamper-evident): every cell is a leaf bound to the sha256 of the exact view it
judged and to the judge's model/endpoint; each phase node hashes its view digest, its leaves and the
previous phase node; the root hashes the last phase node with the verdict. The root rides in the event
and the X-Safeagents-Phase-Root header; verify() recomputes it from the stored evidence.

Complexity (Kolmogorov-style, computable proxy): per view, the LZMA-compressed size and ratio, plus the
normalized compression distance of each view from the payload -- how much each phase changed what the
judges see. Evidence and SLA segmentation only; it never triggers on its own.
"""
from __future__ import annotations

import hashlib
import json
import lzma
import time
import contextvars
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import judge_view
import judges as J
import ocsf_emit
import pacer
import waf_patterns

PHASES = ("payload", "regex", "normalized")
DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "judges": ["d1-600m", "d1", "lfm3"],
    "views": list(PHASES),      # which of payload/regex/normalized are judged (default all three)
    "stage1": 0.5,              # cascade judges 'decision>lm': the decision score at which the LM is asked
    "thresholds": {},           # "phase/judge" -> tau (score > tau triggers); from bsp_conformal --emit-thresholds
    "lockdown_thresholds": {},  # "phase/judge" -> tau used instead while the proxy is in lockdown (stricter)
    "fail": "open",             # a degraded cell: open = no trigger, closed = trigger, posture = no trigger, and
                                # in lockdown the request is blocked when posture.fail_closed (observe fails open)
    "kill_on_trigger": True,    # enforce posture (lockdown): kill the attributed client process
    "kill_in_observe": False,   # allow posture is an IDS: alert and record, never kill
    "max_workers": 9,
    "timeout": 120.0,
}


def config(schema_cfg) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg.update(((schema_cfg or {}).get("phases") or {}))
    if cfg["fail"] not in ("open", "closed", "posture"):
        raise ValueError("phases.fail must be open|closed|posture")
    if not isinstance(cfg["judges"], list) or not cfg["judges"]:
        raise ValueError("phases.judges must be a non-empty list of judge names")
    if not cfg["views"] or not set(cfg["views"]) <= set(PHASES):
        raise ValueError("phases.views must be a non-empty subset of %s" % (PHASES,))
    return cfg


def _h(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8", "surrogatepass")).hexdigest()


def views(raw: str, stage: str = "pre_filter") -> Dict[str, str]:
    payload = judge_view.extract_text(raw, stage)
    return {"payload": payload,
            "regex": waf_patterns.regex_strip(payload)[0],
            "normalized": judge_view.canonicalize(payload)[0]}


def _clen(b: bytes) -> int:
    return len(lzma.compress(b, preset=6)) if b else 0


def complexity(vs: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    pb = vs["payload"].encode("utf-8", "surrogatepass")
    cp = _clen(pb)
    out = {}
    for ph in PHASES:
        b = vs[ph].encode("utf-8", "surrogatepass")
        c = _clen(b)
        both = _clen(pb + b"\x00" + b)
        ncd = ((both - min(cp, c)) / max(cp, c)) if max(cp, c) else 0.0
        out[ph] = {"sha256": hashlib.sha256(b).hexdigest(), "chars": len(vs[ph]), "bytes": len(b),
                   "lzma_bytes": c, "compress_ratio": round(c / len(b), 4) if b else 0.0,
                   "ncd_from_payload": round(ncd, 4) if ph != "payload" else 0.0}
    return out


def _leaf(cell: Dict[str, Any]) -> str:
    keep = {k: cell.get(k) for k in ("phase", "judge", "model", "base_url", "view_sha256", "score",
                                     "threshold", "triggered", "decision", "error")}
    return _h("leaf", json.dumps(keep, sort_keys=True, default=str))


def commit(cells: List[Dict[str, Any]], cx: Dict[str, Dict[str, Any]], verdict: str) -> Dict[str, Any]:
    prev, nodes, leaves = "", {}, {}
    for ph in PHASES:
        lv = sorted(_leaf(c) for c in cells if c["phase"] == ph)
        leaves[ph] = lv
        prev = _h("phase", ph, cx[ph]["sha256"], prev, *lv)
        nodes[ph] = prev
    return {"root": _h("root", prev, verdict), "phase_nodes": nodes, "leaves": leaves}


def verify(result: Dict[str, Any]) -> bool:
    """Recompute the root from stored cells + view digests: any edit to a score, threshold, model or view
    digest after the fact changes the root."""
    try:
        return commit(result["cells"], result["phases"], result["verdict"])["root"] == result["merkle"]["root"]
    except (KeyError, TypeError):
        return False


class PhaseEngine:
    def __init__(self, schema_cfg: Optional[dict], cfg: Optional[Dict[str, Any]] = None):
        self.cfg = cfg or config(schema_cfg)
        self.judges = {n: J.Judge(J.resolve(n, schema_cfg), timeout=float(self.cfg["timeout"]))
                       for n in self.cfg["judges"]}
        self.companion = self._companion(schema_cfg)
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(self.cfg["max_workers"])), thread_name_prefix="phase")
        self.ocsf = ocsf_emit.get(schema_cfg)           # every cell is a model output: one OCSF event each
        self.idents = {n: ocsf_emit.digest(json.loads(json.dumps(j.cache_identity(), default=str)))
                       for n, j in self.judges.items()}

    def _companion(self, schema_cfg: Optional[dict]):
        """phases.companion: a log-only judge run in parallel with each cascade's stage 2 (judges._run_companion).
        It never scores a cell, so the cells, their thresholds and their SLA are the same with or without it."""
        comp = self.cfg.get("companion") or {}
        if not comp.get("judge"):
            return None
        spec = dict(J.resolve(comp["judge"], schema_cfg))
        for k in ("describe", "describe_max_tokens", "describe_chars"):
            if comp.get(k) is not None:
                spec[k] = comp[k]
        cj = J.Judge(spec, timeout=float(self.cfg["timeout"]))
        for j in self.judges.values():
            if j.kind == "cascade":
                j.companion = cj
        return cj

    def _cell(self, phase: str, name: str, text: str, view_sha: str, trace: Optional[Dict[str, Any]] = None
              ) -> Dict[str, Any]:
        j = self.judges[name]
        cell = {"phase": phase, "judge": name, "model": j.model, "base_url": j.base, "view_sha256": view_sha}
        t0, start_ms = time.monotonic(), int(time.time() * 1000)
        deferred = None
        try:
            r = j.score(text, defer=True) if j.kind == "chain" else j.score(text)
            deferred = r.pop("deferred", None)            # chain.Deferred: runs after the answer (main.py)
            import chain as _chain
            key = "%s/%s" % (phase, name)
            lockdown = _chain.posture_mode() == "lockdown" and key in (self.cfg.get("lockdown_thresholds") or {})
            tau = (self.cfg["lockdown_thresholds"] if lockdown else self.cfg["thresholds"]).get(key)
            score = r.get("score")
            if tau is not None and score is not None:
                trig = float(score) > float(tau)
            else:
                trig = bool(r.get("injected"))
            cell.update({"score": score, "score_source": r.get("score_source"), "threshold": tau,
                         "threshold_set": "lockdown" if lockdown else "default",
                         "triggered": trig, "decision": r.get("decision") or ("block" if trig else "allow"),
                         "truncated": r.get("truncated")})
            for k in ("chain", "decided_by", "pending", "timed_out", "alert", "unsure_final", "honeytoken_hits"):
                if r.get(k) is not None:                 # chain detail (chain.py)
                    cell[k] = r[k]
            for k in ("stage1", "stage2", "stage3", "companion"):    # cascade detail: who escalated, who decided, why
                if r.get(k) is not None:
                    cell[k] = r[k]
        except Exception as exc:  # noqa: BLE001 - a judge failure is recorded, never a silent allow
            cell.update({"error": "%s: %s" % (type(exc).__name__, str(exc)[:240]),
                         "triggered": self.cfg["fail"] == "closed", "score": None, "threshold": None,
                         "decision": None})
        cell["ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        if self.ocsf is not None:
            ev = ocsf_emit.lm_output(self.ocsf, chain="safeagents-judges", log_name="safeagents.phase_engine",
                                     judge=name, model=j.model, base_url=j.base, ident=self.idents[name],
                                     operation="judge.%s" % j.kind, result=cell, start_ms=start_ms,
                                     end_ms=int(time.time() * 1000), extra={"stage": (trace or {}).get("stage")},
                                     trace_uid=(trace or {}).get("trace_uid"),
                                     correlation_uid=(trace or {}).get("correlation_uid"))
            if ev is not None:
                cell["ocsf_fingerprint"] = ev["attestation_list"][0]["fingerprint"]["value"]
        if deferred is not None:
            cell["_deferred"] = deferred                 # popped by run(): never signed, stored or committed
        return cell

    def run(self, raw: str, stage: str = "pre_filter", correlation_uid: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.monotonic()
        vs = views(raw, stage)
        cx = complexity(vs)
        pacer.beat()                                     # live traffic: batch scoring yields the GPU (pacer.py)
        trace = {"trace_uid": ocsf_emit.new_trace(), "stage": stage,
                 "correlation_uid": correlation_uid or cx["payload"]["sha256"]}
        # each cell runs in this request's gate context (priority, ban key): copied per task
        futs = [self.pool.submit(contextvars.copy_context().run, self._cell, ph, n, vs[ph], cx[ph]["sha256"], trace)
                for ph in PHASES if ph in self.cfg["views"] for n in self.judges]
        cells = [f.result() for f in futs]
        deferred = [{"phase": c["phase"], "judge": c["judge"], "run": c.pop("_deferred"),
                     "threshold": c.get("threshold"), "trace": trace}
                    for c in cells if c.get("_deferred") is not None]
        trig = [c for c in cells if c.get("triggered")]
        verdict = "block" if trig else "allow"
        return {"stage": stage, "verdict": verdict, "cells": cells, "phases": cx,
                "triggered": ["%s/%s" % (c["phase"], c["judge"]) for c in trig],
                "degraded": sum(1 for c in cells if c.get("error")),
                "merkle": commit(cells, cx, verdict), "ms": round((time.monotonic() - t0) * 1000.0, 1),
                "trace_uid": trace["trace_uid"], "_deferred": deferred}

    def amend_cell(self, d: Dict[str, Any], deadline_wall: float) -> Dict[str, Any]:
        """Run a chain's deferred stages (answer early, amend later) and return the amended cell, signed like
        any other cell (OCSF lm_output on the judges chain, with what it amends)."""
        name = d["judge"]
        j = self.judges[name]
        start_ms = int(time.time() * 1000)
        r = d["run"].run(deadline_wall)
        tau = d.get("threshold")
        score = r.get("score")
        trig = float(score) > float(tau) if (tau is not None and score is not None) else bool(r.get("injected"))
        cell = {"phase": d["phase"], "judge": name, "model": j.model, "base_url": j.base, "score": score,
                "score_source": r.get("score_source"), "threshold": tau, "triggered": trig,
                "decision": "block" if trig else "allow", "amend": True}
        for k in ("chain", "decided_by", "timed_out", "alert", "unsure_final", "honeytoken_hits", "truncated"):
            if r.get(k) is not None:
                cell[k] = r[k]
        # A deferred stage that did not answer leaves the chain on the earlier stage's score (last_score). That is
        # the early verdict standing, not an amendment: report it as an error so the caller retries instead of
        # recording the early score as "validated" by a stage that never ran.
        last = (r.get("chain") or [{}])[-1]
        if last.get("deferred") and last.get("status") not in (None, "ok"):
            cell["error"] = "deferred stage %s (%s) %s: %s" % (last.get("stage"), last.get("judge"), last.get("status"),
                                                              str(last.get("why", ""))[:160])
            if last.get("not_yet"):
                cell.update(not_yet=True, retry_after=float(last.get("retry_after") or 0.0))
        if self.ocsf is not None:
            tr = d.get("trace") or {}
            ev = ocsf_emit.lm_output(self.ocsf, chain="safeagents-judges", log_name="safeagents.phase_engine",
                                     judge=name, model=j.model, base_url=j.base, ident=self.idents[name],
                                     operation="judge.chain.amend", result=cell, start_ms=start_ms,
                                     end_ms=int(time.time() * 1000),
                                     extra={"stage": tr.get("stage"), "amend_until_ms": int(deadline_wall * 1000)},
                                     trace_uid=tr.get("trace_uid"), correlation_uid=tr.get("correlation_uid"))
            if ev is not None:
                cell["ocsf_fingerprint"] = ev["attestation_list"][0]["fingerprint"]["value"]
        return cell
