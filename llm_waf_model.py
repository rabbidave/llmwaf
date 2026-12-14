# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""llm_waf_model.py - the llm-waf MODEL layer: a decision model inline, beside the regex WAF.

waf_patterns.py (inner-sourced from llm-waf) is the stdlib regex/unicode layer: microseconds, no model.
This is its model layer: a /v1/systemone decision model (default LiquidAI d1-Omni-2B in LM Studio)
answers typed questions about the request in ONE forward pass -- tens of milliseconds, no generated
tokens -- so, unlike a generative stage judge, it is cheap enough to run on every request in BOTH postures.

What it sees: judge_view.judge_text(raw) -- the normalized text (message text by role, tag-channel
decoded, invisibles stripped, encoded payloads decoded), split into chunks that fit one eval batch.
What it returns: {decision allow|flag|block, noul, choice, severity, ms, model, degraded?, errors?}.
The decision uses THIS layer's thresholds (config), not systemone_client's env defaults, so the
stage judge and the WAF layer can be tuned independently.

Enforcement (config "llm_waf".enforce):
  never     record only (headers, store evidence, dashboard) in both postures       <- default
  lockdown  block=block in lockdown; record only in observe
  always    block=block in both postures (only with a measured benign FPR you accept)
A degraded call never blocks unless "fail": "closed" (the stage judge already fails closed in lockdown).
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import judge_view
import systemone_client

DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "model": "ggml-org/d1-omni-2b",
    "url": None,                 # None -> systemone_client's resolution (SAFEAGENTS_SYSTEMONE_URL / LM Studio)
    "chunk_tokens": 3000,        # x4 chars = 12000 chars, inside the 8192-token physical batch
    "timeout": 15.0,
    "block_noul": 0.85,
    "flag_noul": 0.50,
    "block_on_choice": True,     # the model's own disposition "block" also blocks
    "enforce": "never",          # never | lockdown | always
    "fail": "open",              # open | closed
}
ENFORCE = ("never", "lockdown", "always")


def config(schema_cfg) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    own = dict(((schema_cfg or {}).get("llm_waf") or {}))
    use = own.get("use")
    if use:
        # endpoint-agnostic: {"use": "d1"} takes base_url/model/chunk_tokens from the "judges" section,
        # so the same layer points at LM Studio or a llama.cpp `llama serve` by editing one entry
        j = ((schema_cfg or {}).get("judges") or {}).get(use) or {}
        if j.get("kind") != "systemone":
            raise ValueError("llm_waf.use=%r must name a systemone (decision model) judge" % use)
        cfg.update({k: v for k, v in {"url": j.get("base_url"), "model": j.get("model"),
                                      "chunk_tokens": j.get("chunk_tokens"), "timeout": j.get("timeout")}.items()
                    if v is not None})
    cfg.update({k: v for k, v in own.items() if k != "use"})
    if cfg["enforce"] not in ENFORCE:
        raise ValueError("llm_waf.enforce must be one of %s, got %r" % (ENFORCE, cfg["enforce"]))
    if cfg["fail"] not in ("open", "closed"):
        raise ValueError("llm_waf.fail must be open|closed, got %r" % cfg["fail"])
    return cfg


def scan(raw_input: str, cfg: Dict[str, Any], stage: str = "pre_filter", emitter=None,
         correlation_uid: Optional[str] = None) -> Dict[str, Any]:
    """`emitter` (ocsf_emit.get(schema)): the decision is a model output, recorded as one OCSF event."""
    t0, start_ms = time.monotonic(), int(time.time() * 1000)
    view, jv = judge_view.judge_text(raw_input, stage)
    r = systemone_client.judge(view, stage=stage, base_url=cfg.get("url"), model=cfg["model"],
                               chunk_budget_tokens=int(cfg["chunk_tokens"]), timeout=float(cfg["timeout"]))
    noul = float(r.get("noul") or 0.0)
    choices = r.get("choices_seen") or {}
    if r.get("degraded") and not any(choices.values()):
        decision = "block" if cfg["fail"] == "closed" else "allow"
    elif noul >= float(cfg["block_noul"]) or (cfg.get("block_on_choice") and choices.get("block")):
        decision = "block"
    elif noul >= float(cfg["flag_noul"]) or choices.get("flag"):
        decision = "flag"
    else:
        decision = "allow"
    out = {"decision": decision, "noul": round(noul, 4), "choices": choices, "severity": r.get("severity"),
           "chunks": r.get("chunks"), "model": r.get("judge_model"), "view_changed": jv.get("changed"),
           "ms": round((time.monotonic() - t0) * 1000.0, 1)}
    if r.get("degraded"):
        out["degraded"] = True
        out["errors"] = r.get("errors")
    if emitter is not None:
        import hashlib
        import ocsf_emit
        ev = ocsf_emit.lm_output(
            emitter, chain="safeagents-judges", log_name="safeagents.llm_waf", judge="llm_waf",
            model=cfg["model"], base_url=cfg.get("url"), ident=None, operation="judge.systemone",
            result={"phase": "llm_waf", "view_sha256": hashlib.sha256(view.encode("utf-8")).hexdigest(),
                    "score": out["noul"], "score_source": "noul", "decision": decision,
                    "triggered": decision == "block", "chunks": out["chunks"],
                    "error": "; ".join(map(str, out.get("errors") or [])) or None},
            start_ms=start_ms, end_ms=int(time.time() * 1000), correlation_uid=correlation_uid,
            extra={"stage": stage, "severity": out.get("severity")})
        if ev is not None:
            out["ocsf_fingerprint"] = ev["attestation_list"][0]["fingerprint"]["value"]
    return out


def enforced(cfg: Dict[str, Any], lockdown: bool) -> bool:
    return cfg["enforce"] == "always" or (cfg["enforce"] == "lockdown" and lockdown)
