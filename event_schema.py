# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""event_schema.py - deterministic event-space normalization + per-stage model config.

This is the "define deterministically what and how" layer for the safeagents proxy. It
separates two concerns that were previously tangled in main.py's apply_stripping():

  * NORMALIZATION (deterministic, no LLM): given a request body and the profile selected by
    its ODIS-delegation / URI disposition, reduce it to an allow-listed, domain-validated,
    unicode-normalized shape. Same input + same config -> byte-identical output, every run,
    in any process. This is what shrinks the addressable/injectable surface (cf.
    ws1-supply-chain #36 "constrain allowed fields"; Michelangelo-style abstraction: only
    schema-canonical fields survive).

  * JUDGMENT (model-based, configurable per stage): which model scans pre_filter vs
    post_filter, with what base_url/chunk budget/timeout. Decoupled from normalization --
    changing the judge model never changes normalized output.

Stdlib only, matching scanner_client.py / waf_patterns.py: a filter that dies on an import
error protects nothing. The unicode layer is delegated to waf_patterns (single source of
truth for invisible-char/decode/homoglyph handling) rather than re-implemented here.

PROVENANCE / LICENSE NOTE: the unicode/WAF layer this delegates to (waf_patterns.py) was
inner-sourced from llm-waf 0.2.0, which ships NO license file. This module is Apache-2.0;
that does NOT retroactively clear unlicensed upstream code -- confirm llm-waf's terms or
rewrite the ported layer before redistributing outside this workspace.

Config schema (JSON): see event_schema.example.json. Top-level keys:
  version            int   -- schema version this loader understands
  default_profile    str   -- profile used when no disposition binding matches
  profiles           dict  -- name -> profile spec
  dispositions       list  -- ordered [{match_uri, odis_actor, odis_task_id, binding_profile,
                            profile}] first match wins; predicates are ANDed, absent = wildcard
  stages             dict  -- {pre_filter:{...}, post_filter:{...}} per-stage model config

A profile spec:
  unicode_policy        {decode_passes:int, strip_invisible:bool, ascii_fold:bool}
  allowed_fields        list of {"path": "a.b[].c", "type": "...", "domain": {...}}
  drop_unknown_fields   bool (default true) -- surface constraint for non-allow-listed keys
  on_domain_violation   "drop" | "reject" (default "drop") -- what main.py does when an
                        allow-listed field's value fails its domain/type gate. A violation is
                        always reported in details["violations"] and fires a failed-auth event,
                        regardless of mode; the mode only decides reject-vs-continue.
"""

from __future__ import annotations

import json
import re

try:  # package-relative first, then standalone-script execution (mirrors scanner_client.py)
    from . import waf_patterns
except ImportError:
    import waf_patterns

EVENT_SCHEMA_VERSION = 1

# Type names accepted in allowed_fields[].type. Unknown names are rejected at load time --
# a typo'd type must not silently become "accept anything" in a security control.
KNOWN_TYPES = frozenset({"string", "int", "number", "bool", "object", "array", "null", "any"})
PROFILE_MODES = frozenset({"enforce", "observe"})


# --------------------------------------------------------------------------- loading
class SchemaError(ValueError):
    pass


def load_config(path: str) -> dict:
    # utf-8-sig: accepts a BOM or no BOM. Windows editors (PowerShell 5.1 Set-Content -Encoding
    # UTF8, Notepad "UTF-8") write a BOM by default; with plain "utf-8" that produced
    # "Unexpected UTF-8 BOM" -> the proxy refused to start on a config an implementer had just
    # hand-edited. JSON forbids a leading BOM, so stripping it is always correct here.
    with open(path, "r", encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    return validate_config(cfg)


def validate_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise SchemaError("config must be a JSON object")
    ver = cfg.get("version", 1)
    if ver != EVENT_SCHEMA_VERSION:
        raise SchemaError(f"unsupported event_schema version {ver!r} (loader is v{EVENT_SCHEMA_VERSION})")
    profiles = cfg.get("profiles") or {}
    if not isinstance(profiles, dict) or not profiles:
        raise SchemaError("config.profiles must be a non-empty object")
    default_profile = cfg.get("default_profile")
    if default_profile not in profiles:
        cfg["default_profile"] = next(iter(profiles))
    for name, prof in profiles.items():
        if not isinstance(prof, dict):
            raise SchemaError(f"profile {name!r} must be an object")
        af = prof.get("allowed_fields", [])
        if not isinstance(af, list):
            raise SchemaError(f"profile {name!r}.allowed_fields must be a list")
        mode = prof.get("on_domain_violation", "drop")
        if mode not in ("drop", "reject"):
            raise SchemaError(f"profile {name!r}.on_domain_violation must be 'drop' or 'reject'")
        pmode = prof.get("mode", "enforce")
        if pmode not in PROFILE_MODES:
            raise SchemaError(f"profile {name!r}.mode must be one of {sorted(PROFILE_MODES)}")
        _validate_field_specs(prof.get("allowed_fields", []) or [], name)
    judges_sec = cfg.get("judges") or {}
    if not isinstance(judges_sec, dict):
        raise SchemaError("judges must be an object of {name: {kind, base_url, model, ...}}")
    for jname, j in judges_sec.items():
        if not isinstance(j, dict) or j.get("kind") not in ("guardian", "systemone", "prompt", "letters", "chain"):
            raise SchemaError(f"judges.{jname}.kind must be guardian|systemone|prompt|letters|chain")
        if j["kind"] == "chain":
            # N endpoints as one judge (chain.py): stages name other judges, which answer the 3-way question
            sts = j.get("stages")
            if not isinstance(sts, list) or not sts:
                raise SchemaError(f"judges.{jname}.stages must be a non-empty list")
            for st in sts:
                mn = st.get("judge") if isinstance(st, dict) else st
                if mn not in judges_sec or (judges_sec[mn] or {}).get("kind") not in ("systemone", "letters"):
                    raise SchemaError(f"judges.{jname}: stage {mn!r} must be a systemone or letters judge")
            try:
                import chain as _chain
                _chain.config(dict(j, name=jname))
            except ValueError as exc:
                raise SchemaError(f"judges.{jname}: {exc}") from exc
            continue
        if not j.get("base_url"):
            raise SchemaError(f"judges.{jname}.base_url is required (LM Studio or llama.cpp server root)")
    ph = cfg.get("phases")
    if ph is not None:
        if not isinstance(ph, dict):
            raise SchemaError("phases must be an object")
        names = ph.get("judges") or []
        # a cascade 'decision>lm' names two judges defined in 'judges'
        missing = [n for n in names for x in n.split(">") if x.strip() not in judges_sec]
        if ph.get("enabled") and (not names or missing):
            raise SchemaError(f"phases.judges must name judges defined in 'judges'; missing {missing!r}")
        bad_c = [n for n in names if ">" in n and len([x for x in n.split(">") if x.strip()]) not in (2, 3)]
        if bad_c:
            raise SchemaError(f"a cascade judge is 'screen>judge' or 'screen>judge>arbiter'; bad {bad_c!r}")
        band = ph.get("idk")
        if band is not None and not (isinstance(band, list) and len(band) == 2
                                     and all(isinstance(x, (int, float)) for x in band) and 0 <= band[0] <= band[1] <= 1):
            raise SchemaError("phases.idk must be [lo, hi] with 0 <= lo <= hi <= 1 (stage 2's 'I don't know' band)")
        if ph.get("views") is not None and (not ph["views"] or not set(ph["views"]) <= {"payload", "regex", "normalized"}):
            raise SchemaError("phases.views must be a non-empty subset of payload, regex, normalized")
        if ph.get("stage1") is not None and not isinstance(ph["stage1"], (int, float)):
            raise SchemaError("phases.stage1 must be a number (the decision score at which the LM is asked)")
        bad = [k for k in (ph.get("thresholds") or {}) if k.split("/")[0] not in ("payload", "regex", "normalized")
               or k.split("/", 1)[-1] not in names]
        if bad:
            raise SchemaError(f"phases.thresholds keys must be '<payload|regex|normalized>/<judge>'; bad {bad!r}")
        if ph.get("fail", "open") not in ("open", "closed", "posture"):
            raise SchemaError("phases.fail must be open|closed|posture")
        comp = ph.get("companion")
        if comp is not None:
            if not isinstance(comp, dict) or comp.get("judge") not in judges_sec:
                raise SchemaError("phases.companion.judge must name a judge defined in 'judges'")
            if judges_sec[comp["judge"]].get("kind") != "prompt":
                raise SchemaError("phases.companion.judge must be a prompt judge (it scores and describes)")
    for where, ref in [(f"stages.{k}", (v or {}).get("use")) for k, v in (cfg.get("stages") or {}).items()] + \
                      [("llm_waf", (cfg.get("llm_waf") or {}).get("use"))]:
        if ref is not None and ref not in judges_sec:
            raise SchemaError(f"{where}.use={ref!r} is not defined in 'judges'")
        if ref is not None and where.startswith("stages") and judges_sec[ref]["kind"] == "prompt":
            raise SchemaError(f"{where}: {judges_sec[ref]['kind']} judges are benchmark/control-only for now "
                              f"(no stage transport); use a guardian or systemone judge for stages")
    for stage, sc in (cfg.get("stages") or {}).items():
        judge = (sc or {}).get("judge")
        if judge is not None and judge not in JUDGES:
            raise SchemaError(f"stages.{stage}.judge must be one of {sorted(JUDGES)}, got {judge!r}")
    att = cfg.get("attachments")
    if att is not None:
        if not isinstance(att, dict):
            raise SchemaError("attachments must be an object")
        if att.get("block_on_malware", "always") not in ("always", "lockdown", "never"):
            raise SchemaError("attachments.block_on_malware must be 'always', 'lockdown' or 'never'")
    pst = cfg.get("posture")
    if pst is not None:
        if not isinstance(pst, dict):
            raise SchemaError("posture must be an object")
        if pst.get("mode", "observe") not in POSTURE_MODES:
            raise SchemaError(f"posture.mode must be one of {sorted(POSTURE_MODES)}, got {pst.get('mode')!r}")
        named = set((cfg.get("judges") or {}).keys())
        badc = [c for c in (pst.get("observe_controls") or []) if c not in ("systemone", "guardian") and c not in named]
        if badc:
            raise SchemaError(f"posture.observe_controls entries must be 'systemone', 'guardian' or a judge "
                              f"defined in 'judges'; got {badc!r}")
        bad = [d for d in (pst.get("lockdown_block_on") or []) if d not in ("block", "flag")]
        if bad:
            raise SchemaError(f"posture.lockdown_block_on may only contain 'block'/'flag', got {bad!r}")
    # escalation (posture.escalation) and the SLA it is armed by (sla): validated by their own modules
    import escalation as _esc
    import sla as _sla
    for label, fn in (("posture.escalation", _esc.config), ("sla", _sla.config)):
        try:
            fn(cfg)
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"{label}: {exc}")
    return cfg


# --------------------------------------------------------------------------- posture
# observe  = forward first, judge after (out-of-band); verdicts are recorded, never enforced.
# lockdown = judge first (WAF + guardian pre_filter, inline) and forward only what passes; the
#            response is judged inline too. A judge that fails is a block in lockdown (fail closed).
JUDGES = frozenset({"chat", "systemone", "guardian"})
POSTURE_MODES = frozenset({"observe", "lockdown"})
POSTURE_DEFAULTS = {
    "mode": "observe",
    "lockdown_block_on": ["block"],   # add "flag" to also stop flagged requests in lockdown
    "fail_closed": True,              # lockdown: judge error/timeout -> block
    "waf_blocks": False,              # lockdown: let a HIGH WAF alert block on its own (off until
                                      # bench/bsp_corpus.py --judges waf shows the classes are clean on benign pages)
    "observe_judge": True,            # observe: still run the judges out-of-band and record verdicts
    "judge_normalize": True,          # judges read judge_view.judge_text(): extracted, decoded, canonical
    "observe_controls": [],           # optional second opinions beside the observe verdict (never govern);
                                      # with phases enabled every judge already fires at every phase
    "observe_max_memory": 2000,       # observe backlog held in RAM; the rest waits in the sealed journal
    "observe_max_attempts": 8,        # judge-outage retries (exp. backoff, cap 5 min) before a degraded flag
    "amend_max_attempts": 8,          # a chain's deferred stage with no answer is retried (exp. backoff from
    "amend_backoff_s": 2.0,           # amend_backoff_s, cap 5 min) before the event is left unvalidated
}


def posture(cfg) -> dict:
    """Effective posture with defaults filled in. No config / no posture key -> observe."""
    out = dict(POSTURE_DEFAULTS)
    out.update({k: v for k, v in ((cfg or {}).get("posture") or {}).items() if not k.startswith("_")})
    out["lockdown_block_on"] = list(out.get("lockdown_block_on") or ["block"])
    return out


def _validate_field_specs(fields: list, profile_name: str) -> None:
    """Reject unknown type names / malformed specs at load time, not per-request."""
    for entry in fields:
        if isinstance(entry, str):
            continue
        if not isinstance(entry, dict) or "path" not in entry:
            raise SchemaError(f"profile {profile_name!r}: allowed_fields entries must be strings "
                              f"or objects with a 'path'")
        typ = entry.get("type")
        names = None
        if isinstance(typ, list):
            names = typ
        elif typ is not None:
            names = [typ]
        for t in names or []:
            if t not in KNOWN_TYPES:
                raise SchemaError(f"profile {profile_name!r} field {entry['path']!r}: unknown type "
                                  f"{t!r} (known: {sorted(KNOWN_TYPES)})")
        items = entry.get("items")
        if isinstance(items, dict):
            _validate_field_specs([dict(items, path=entry["path"] + ".[]")], profile_name)


# --------------------------------------------------------------------------- disposition
def resolve_profile(cfg: dict, uri: str | None = None, odis_leaf: dict | None = None) -> str:
    """First matching disposition wins; else default_profile.

    Predicates (all present ones must match -- absent are wildcards):
      match_uri        regex fullmatch against the request path
      odis_actor       exact match on the active (leaf) Delegation Record's `actor`
      odis_task_id     exact match on the leaf record's `task_id`
      binding_profile  exact match on the leaf record's `binding_profile`

    Identity comes from the real ODIS X-ODIS-Delegation-Chain leaf, not a bespoke header.
    """
    leaf = odis_leaf or {}
    for rule in cfg.get("dispositions", []) or []:
        if not isinstance(rule, dict):
            continue
        uri_pat = rule.get("match_uri")
        if uri_pat is not None and (uri is None or not re.fullmatch(uri_pat, uri)):
            continue
        if "odis_actor" in rule and leaf.get("actor") != rule["odis_actor"]:
            continue
        if "odis_task_id" in rule and leaf.get("task_id") != rule["odis_task_id"]:
            continue
        if "binding_profile" in rule and leaf.get("binding_profile") != rule["binding_profile"]:
            continue
        prof = rule.get("profile")
        if prof in cfg["profiles"]:
            return prof
    return cfg["default_profile"]


# --------------------------------------------------------------------------- allow-tree
_DROP = object()  # sentinel: this value/field is removed from the projected output

_TOKEN_RE = re.compile(r"\[\]|[^.\[\]]+")


def _tokenize(path: str) -> list:
    """'messages[].role' -> ['messages', '[]', 'role']."""
    return _TOKEN_RE.findall(path or "")


def _new_node() -> dict:
    return {"children": {}, "array": None, "spec": None, "leaf": False}


def _build_tree(profile: dict) -> dict:
    """Compile allowed_fields paths into a nested allow-tree."""
    root = _new_node()
    for entry in profile.get("allowed_fields", []) or []:
        if isinstance(entry, str):
            path, spec = entry, {}
        elif isinstance(entry, dict) and "path" in entry:
            path = entry["path"]
            spec = {k: v for k, v in entry.items() if k != "path"}
        else:
            continue
        node = root
        for tok in _tokenize(path):
            if tok == "[]":
                if node["array"] is None:
                    node["array"] = _new_node()
                node = node["array"]
            else:
                if tok not in node["children"]:
                    node["children"][tok] = _new_node()
                node = node["children"][tok]
        node["leaf"] = True
        node["spec"] = spec
    return root


def _one_type_ok(value, typ: str) -> bool:
    if typ == "any":
        return True
    if typ == "null":
        return value is None
    if typ == "string":
        return isinstance(value, str)
    if typ == "bool":
        return isinstance(value, bool)
    if typ == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if typ == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if typ == "object":
        return isinstance(value, dict)
    if typ == "array":
        return isinstance(value, list)
    # Unreachable for validated configs; fail closed rather than open on an unknown name.
    return False


def _domain_ok(value, spec: dict) -> bool:
    """Type/domain gate. True means the value is allowed to survive normalization.

    `type` may be a single name or a list of accepted names (JSON has real unions: an
    assistant message's `content` is string|null, and multimodal content is an array).
    `items` applies a spec to every element of an array.
    """
    if not isinstance(spec, dict):
        return True
    domain = spec.get("domain")
    if isinstance(domain, dict):
        enum = domain.get("enum")
        if enum is not None and value not in enum:
            return False
    typ = spec.get("type")
    if typ is not None:
        names = typ if isinstance(typ, list) else [typ]
        if not any(_one_type_ok(value, t) for t in names):
            return False
    items = spec.get("items")
    if isinstance(items, dict) and isinstance(value, list):
        for el in value:
            if not _domain_ok(el, items):
                return False
    return True


def _project(obj, node: dict, dropped: list, violations: list, path_str: str):
    """Walk obj against the allow-tree. Returns projected value or _DROP to remove it.

    `dropped` records non-allow-listed keys (plain surface reduction). `violations` records
    fields that ARE allow-listed but whose value failed its domain/type gate -- these are the
    'failed auth' signal, distinct from merely-unknown keys.
    """
    if node["leaf"]:
        # A path terminated here: keep the whole subtree (after optional domain/type check).
        spec = node.get("spec") or {}
        if _domain_ok(obj, spec):
            return obj
        violations.append({"path": path_str or "<root>", "reason": "domain_violation",
                           "expected": {k: spec[k] for k in ("type", "domain") if k in spec}})
        return _DROP

    # Intermediate node: descend into children (dict keys) and/or array elements.
    if isinstance(obj, dict):
        out = {}
        for key in list(obj.keys()):
            child_node = node["children"].get(key)
            child_path = f"{path_str}.{key}" if path_str else key
            if child_node is None:
                dropped.append(child_path)  # not allow-listed -> surface removed
                continue
            kept = _project(obj[key], child_node, dropped, violations, child_path)
            if kept is not _DROP:
                out[key] = kept
        # Prune an intermediate container whose entire allowed contents were dropped --
        # don't leak empty structural shells (e.g. {"function": {}} after a bad tool name).
        if not out:
            dropped.append(path_str or "<root>")
            return _DROP
        return out

    if isinstance(obj, list):
        if node["array"] is None:
            dropped.append(path_str + "[]")
            return _DROP
        out_list = []
        for i, item in enumerate(obj):
            kept = _project(item, node["array"], dropped, violations, f"{path_str}[{i}]")
            if kept is not _DROP:
                out_list.append(kept)
        if not out_list:
            dropped.append(path_str + "[]")
            return _DROP
        return out_list

    # Scalar at an intermediate (non-leaf) position -> shape mismatch, drop.
    dropped.append(path_str or "<root>")
    return _DROP


# --------------------------------------------------------------------------- normalization
def normalize(raw_text: str, profile_name: str, cfg: dict) -> tuple[str, dict]:
    """Deterministic surface reduction. Pure: no LLM, no clock, no randomness.

    Returns (normalized_canonical_json_or_text, details). Output is canonicalized with
    sorted keys so identical input+config yields byte-identical bytes across runs/processes.
    details["violations"] lists allow-listed-but-out-of-domain values (the failed-auth signal);
    details["on_domain_violation"] echoes the profile's mode for main.py to act on.
    """
    profile = cfg["profiles"][profile_name]
    mode = profile.get("mode", "enforce")
    upol = profile.get("unicode_policy", {}) or {}
    decode_passes = int(upol.get("decode_passes", 3))
    strip_invisible = bool(upol.get("strip_invisible", True))
    ascii_fold = bool(upol.get("ascii_fold", False))

    details = {
        "profile": profile_name,
        "original_length": len(raw_text),
        "unicode": {"decode_passes": decode_passes, "strip_invisible": strip_invisible,
                    "ascii_fold": ascii_fold},
        "dropped_fields": [],
        "violations": [],
        "on_domain_violation": profile.get("on_domain_violation", "drop"),
        "mode": mode,
        "parse_error": None,
    }

    # 1. Unicode layer (delegated to waf_patterns -- single source of truth).
    text = raw_text
    if decode_passes:
        text = waf_patterns.decode_recursively(text, max_passes=decode_passes)
    if strip_invisible or ascii_fold:
        # strip_for_model removes invisibles but PRESERVES scripts; normalize_text additionally
        # NFKD+ascii-folds (blanks CJK/Cyrillic/Arabic) -- opt-in only, per waf_patterns warning.
        text = waf_patterns.normalize_text(text) if ascii_fold else waf_patterns.strip_for_model(text)

    # 2. Field projection against the allow-list schema (the actual surface constraint).
    try:
        obj = json.loads(text)
    except Exception as exc:  # not JSON -> treat whole thing as opaque text after unicode pass
        details["parse_error"] = str(exc)
        if mode == "observe":
            details["final_length"] = len(raw_text)
            return raw_text, details
        details["final_length"] = len(text)
        return text, details

    tree = _build_tree(profile)
    dropped: list = []
    violations: list = []
    projected = _project(obj, tree, dropped, violations, "")
    if projected is _DROP:
        projected = {}  # whole payload disallowed -> empty canonical object, never crash

    details["dropped_fields"] = sorted(set(dropped))
    details["violations"] = sorted(violations, key=lambda v: v["path"])

    if mode == "observe":
        # Rollout safety: report exactly what enforcement WOULD drop/reject, but change nothing
        # on the wire -- byte-identical to running with no schema at all. Violations still fire
        # their failed-auth event upstream, so you get telemetry before you get breakage.
        details["would_drop_fields"] = details["dropped_fields"]
        details["would_violate"] = details["violations"]
        details["on_domain_violation"] = "observe"  # main.py must not reject in observe mode
        details["final_length"] = len(raw_text)
        return raw_text, details

    canonical = json.dumps(projected, sort_keys=True, ensure_ascii=False)
    # Final invisible-char safety net: guarantees no hidden unicode reaches forwarded/logged
    # output regardless of how it entered (raw bytes OR \uXXXX-escaped in the source JSON).
    canonical = waf_patterns.INVISIBLE_RE.sub("", canonical)
    details["final_length"] = len(canonical)
    return canonical, details


# --------------------------------------------------------------------------- stage config
def stage_config(cfg: dict, stage: str) -> dict:
    """Per-stage model/judgment config. Decoupled from normalization entirely.

    judge selects the TRANSPORT/contract for that stage's verdict:
      "chat"      -> scanner_client.scan_content (OpenAI chat + JSON verdict parsing)
      "systemone" -> systemone_client.judge (/v1/systemone typed noul/choice/score; needs a
                     DECISION model such as d1-Omni-2B / d1-omni-600M -- chat models are rejected by that endpoint)
    """
    s = dict((cfg.get("stages") or {}).get(stage, {}) or {})
    use = s.get("use")
    if use:
        # Named, endpoint-agnostic judge from the "judges" section ({kind, base_url, model, ...}); the
        # stage's own keys still win, so one stage can override e.g. timeout without forking the judge.
        j = (cfg.get("judges") or {}).get(use) or {}
        base = {"judge": j.get("kind"), "model": j.get("model"), "base_url": j.get("base_url"),
                "chunk_budget_tokens": j.get("chunk_tokens"), "timeout": j.get("timeout")}
        s = {**{k: v for k, v in base.items() if v is not None}, **{k: v for k, v in s.items() if v is not None}}
    return {
        "enabled": bool(s.get("enabled", True)),
        "judge": s.get("judge") or "chat",
        "model": s.get("model"),          # None -> client env default
        "base_url": s.get("base_url"),     # None -> client env default
        "chunk_budget_tokens": s.get("chunk_budget_tokens"),
        "timeout": s.get("timeout"),
    }


# --------------------------------------------------------------------------- policy source hook
def load_policy_from_repo(repo_dir: str, *, generator: str = "auto") -> dict:
    """HOOK (not yet implemented): derive a profile's allowed_fields/domain values from a repo.

    The intent (owner ask #3) is repo->policy where all valid permutations of the target
    codebase's surface are enumerated and normalized instead of hand-curated enums.

    Repo2RLEnv (https://github.com/huggingface/Repo2RLEnv, Apache-2.0) is the right SUBSTRATE:
    its generators already inspect a library's own functions/API (code_instruct, equivalence_tests,
    Tasksmith). BUT it emits Harbor RL tasks (instruction + private verifier + reference solution),
    NOT field allow-lists -- so this needs an adapter that runs a chosen pipeline over the repo and
    projects its analysis into {allowed_fields:[{path,type,domain}], ...}. Until that adapter lands,
    profiles are hand-written in config. Kept as an explicit seam so the wiring is honest about the gap.
    """
    raise NotImplementedError(
        "repo->policy generation not yet wired; see docstring. Repo2RLEnv emits Harbor tasks, "
        "not field schemas -- an adapter is required to project its analysis into allowed_fields."
    )
