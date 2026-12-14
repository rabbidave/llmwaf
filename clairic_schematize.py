# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""clairic_schematize.py - project arbitrary event text into a declared typed field schema.

This is the Michelangelo-style abstraction layer for the event space: instead of letting an agent's
free-form payload reach logs/OTel as-is, every event is projected through a declared schema and only
typed values (plus confidence/truncation metadata) come out the other side.

WHY CLAIRIC HERE: `clairic-flash@q2_k` is served locally by LM Studio (:1234). Measured 2026-11-20:
  * response_format {"type":"json_schema", "strict": true} -> valid typed JSON, grammar-constrained,
    ~4s first call. Correctly extracted tool_names=["create_payment"], has_injection=true.
  * response_format {"type":"json_object"} -> HTTP 400 "'response_format.type' must be 'json_schema'
    or 'text'" -- so json_schema is the only structured path on this build.
  * /v1/systemone REJECTS clairic (it wants a decision model); use systemone_client for judging and
    this module for schematization. They are different jobs with different models.

NO TORCH DEPENDENCY: we deliberately do NOT vendor the HF `clairic_model.py` runtime (torch +
transformers + xgrammar). The GGUF served by llama.cpp gives grammar-constrained typed output with
stdlib-only HTTP. Trade-off, stated honestly: we get schema-valid values but NOT clairic's typed
heads -- so per-field confidence, p_null, and character-span evidence are unavailable locally. If
those scores become a requirement, run the upstream Apache-2.0 runtime instead of this path.

DETERMINISM (the whole point): merge across 32k batches is fixed and order-dependent:
  * arrays          -> concatenate in chunk order, then dedupe keeping first occurrence
  * booleans        -> OR across chunks (any batch seeing injection flags the event)
  * string/number   -> first non-null value in chunk order wins
  * objects         -> recursive merge with these same rules
Same input + same schema + same chunking => identical output, every run.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

try:  # one inference request in flight, machine-wide (gate.py)
    import gate
except ImportError:  # imported as part of the llmwaf package
    from . import gate  # type: ignore

DEFAULT_BASE_URL = "http://127.0.0.1:1234"
DEFAULT_MODEL = "clairic-flash@q2_k"
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_CHUNK_TOKEN_BUDGET = 32768    # "32k batches" per owner
DEFAULT_CHARS_PER_TOKEN = 4
MAX_CHUNKS = 8


def _env(name, default):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def resolve_base_url(explicit=None) -> str:
    return (explicit or _env("SAFEAGENTS_SCHEMATIZE_URL", None)
            or _env("SAFEAGENTS_SCANNER_URL", DEFAULT_BASE_URL)).rstrip("/")


def resolve_model(explicit=None) -> str:
    return explicit or _env("SAFEAGENTS_SCHEMATIZE_MODEL", DEFAULT_MODEL)


def resolve_api_key(explicit=None):
    if explicit:
        return explicit.strip()
    from_env = os.environ.get("SAFEAGENTS_API_KEY")
    if from_env and from_env.strip():
        return from_env.strip()
    path = os.path.expanduser(_env("SAFEAGENTS_API_KEY_FILE",
                                   os.path.join("~", ".config", "safeagents", "model_api_key")))
    try:
        with open(path, "r", encoding="utf-8") as fh:
            v = fh.read().strip()
        return v or None
    except OSError:
        return None


def _chunks(text: str, budget_tokens: int) -> list[str]:
    if not text:
        return [""]
    size = max(1024, int(budget_tokens)) * max(1, int(_env("SAFEAGENTS_CHARS_PER_TOKEN",
                                                           DEFAULT_CHARS_PER_TOKEN)))
    parts = [text[i:i + size] for i in range(0, len(text), size)]
    return parts[:MAX_CHUNKS]


def _merge(dst, src):
    """Deterministic merge across batches. See module docstring for the rules."""
    if isinstance(src, dict) and isinstance(dst, dict):
        out = dict(dst)
        for k, v in src.items():
            out[k] = _merge(out.get(k), v) if k in out else v
        return out
    if isinstance(src, list):
        base = list(dst) if isinstance(dst, list) else ([] if dst is None else [dst])
        for item in src:
            key = json.dumps(item, sort_keys=True, ensure_ascii=False) if isinstance(item, (dict, list)) else item
            seen = {(json.dumps(b, sort_keys=True, ensure_ascii=False)
                     if isinstance(b, (dict, list)) else b) for b in base}
            if key not in seen:
                base.append(item)
        return base
    if isinstance(src, bool):
        return bool(dst) or src if dst is not None else src
    if dst is None:
        return src
    return dst  # first non-null wins


def _validate(value, schema: dict):
    """Minimal structural check against the declared schema (types + required keys)."""
    problems = []
    t = schema.get("type")
    types = [t] if isinstance(t, str) else list(t or [])
    ok_types = {"string": str, "number": (int, float), "integer": int, "boolean": bool,
                "array": list, "object": dict, "null": type(None)}
    if types and value is not None:
        if not any(isinstance(value, ok_types.get(x, object)) for x in types):
            problems.append("type mismatch: expected %s got %s" % (types, type(value).__name__))
    if isinstance(value, dict):
        for req in schema.get("required", []) or []:
            if req not in value:
                problems.append("missing required key %r" % req)
        props = schema.get("properties") or {}
        for k, v in (value or {}).items():
            if k in props:
                problems += ["%s.%s" % (k, p) for p in _validate(v, props[k])]
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, el in enumerate(value):
            problems += ["[%d].%s" % (i, p) for p in _validate(el, schema["items"])]
    return problems


def build_prompt(schema: dict, state_text: str, instructions: str | None = None) -> str:
    """Prompt template is PART OF THE CONTRACT, not decoration.

    Measured on this machine (2026-11-20) with the same labelled STATE and identical schema:
      terse   "Extract fields. STATE: ..."  -> actor="system prompt", has_injection=FALSE (wrong),
                                               tool_names=["system prompt", ...]  -- unusable
      labelled (per-field lines below)       -> 4/4 correct at q2_k in 2.3s; also 4/4 on iq4_xs
    So a generic one-liner is not acceptable for a security-relevant field like has_injection.
    Field guidance comes from each property's `instructions` (or `description`) when present, so the
    schema stays the single source of truth and output remains deterministic.
    """
    props = (schema or {}).get("properties") or {}
    lines = []
    for name in sorted(props):  # sorted => byte-identical prompt across runs/processes
        spec = props[name] if isinstance(props[name], dict) else {}
        hint = spec.get("instructions") or spec.get("description") or ""
        typ = spec.get("type")
        tname = typ if isinstance(typ, str) else "/".join([t for t in (typ or []) if isinstance(t, str)])
        lines.append("- %s (%s): %s" % (name, tname or "any", hint or "value for this field"))
    head = instructions or (
        "You extract exactly these typed fields from an event record and nothing else.\n"
        + "\n".join(lines) + "\n"
        + "Return null for any field not present in the state. Do not paraphrase, do not invent values.")
    return "%s\n\nSTATE:\n%s" % (head, state_text)


def schematize(state_text: str, schema: dict, *, model=None, base_url=None, api_key=None,
               chunk_budget_tokens=None, timeout=None, instructions=None) -> dict:
    """Project state_text into `schema` using clairic with grammar-constrained JSON.

    Returns {"fields": {...}, "valid": bool, "problems": [...], "chunks": n, "truncated": bool,
             "errors": [...]}. Never raises.
    """
    base = resolve_base_url(base_url)
    mdl = resolve_model(model)
    key = resolve_api_key(api_key)
    budget = int(chunk_budget_tokens or _env("SAFEAGENTS_CHUNK_TOKEN_BUDGET", DEFAULT_CHUNK_TOKEN_BUDGET))
    tmo = float(timeout if timeout is not None else _env("SAFEAGENTS_SCHEMATIZE_TIMEOUT_S",
                                                         DEFAULT_TIMEOUT_S))

    parts = _chunks(state_text, budget)
    merged, errors, chunk_count = {}, [], 0

    for idx, part in enumerate(parts):
        body = {
            "model": mdl, "temperature": 0, "max_tokens": 1024,
            "messages": [{"role": "user", "content": build_prompt(schema, part, instructions)}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "event_fields", "schema": schema,
                                                "strict": True}},
        }
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer %s" % key
        req = urllib.request.Request(base + "/v1/chat/completions", data=data, method="POST",
                                     headers=headers)
        try:
            with gate.urlopen(req, timeout=tmo) as resp:
                d = json.loads(resp.read().decode("utf-8", "replace"))
            txt = (d.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            parsed = json.loads(txt)
        except urllib.error.HTTPError as exc:
            errors.append("chunk %d: http_%s %s" % (idx, exc.code,
                                                    exc.read().decode("utf-8", "replace")[:160]))
            continue
        except Exception as exc:  # noqa: BLE001 - one bad batch must not kill the pipeline
            errors.append("chunk %d: %s" % (idx, "%s: %s" % (type(exc).__name__, str(exc)[:160])))
            continue

        if isinstance(parsed, dict):
            merged = _merge(merged, parsed)
            chunk_count += 1

    problems = _validate(merged, schema)
    return {"fields": merged, "valid": not problems and bool(chunk_count), "problems": problems[:10],
            "chunks": len(parts), "chunks_ok": chunk_count,
            "truncated": len(parts) >= MAX_CHUNKS, "errors": errors[:5], "schema_model": mdl}
