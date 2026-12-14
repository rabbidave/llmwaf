# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""Unit tests for event_schema.py -- deterministic event-space normalization.

Stdlib unittest, no network, no model required. Run from anywhere:

    python tests/test_event_schema.py

These are the regression guards for the two bugs found while building this layer:
  (a) intermediate allow-tree nodes must NOT be treated as leaves;
  (b) an empty structural shell must not leak after its only allowed child is dropped.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import event_schema  # noqa: E402

EXAMPLE_CFG = os.path.join(ROOT, "event_schema.example.json")


def cfg():
    return event_schema.load_config(EXAMPLE_CFG)


def norm(payload, profile, config=None):
    """normalize() a dict payload; returns (canonical_str, details)."""
    return event_schema.normalize(json.dumps(payload), profile, config or cfg())


# --------------------------------------------------------------------------- config
class TestConfigValidation(unittest.TestCase):
    def test_example_config_loads(self):
        c = cfg()
        self.assertEqual(c["version"], 1)
        self.assertIn("chat_openai", c["profiles"])
        self.assertEqual(c["default_profile"], "chat_openai")

    def test_rejects_unknown_version(self):
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config({"version": 99, "profiles": {"p": {}}})

    def test_rejects_empty_profiles(self):
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config({"version": 1, "profiles": {}})

    def test_rejects_bad_violation_mode(self):
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config(
                {"version": 1, "default_profile": "p",
                 "profiles": {"p": {"on_domain_violation": "shrug"}}})

    def test_missing_default_profile_is_coerced(self):
        c = event_schema.validate_config({"version": 1, "profiles": {"first": {}, "second": {}}})
        self.assertEqual(c["default_profile"], "first")


class TestConfigFileLoading(unittest.TestCase):
    """load_config must survive how implementers actually save a config file on Windows."""

    def _write(self, text: str, encoding: str) -> str:
        import tempfile
        fd, path = tempfile.mkstemp(prefix="es-cfg-", suffix=".json")
        with os.fdopen(fd, "w", encoding=encoding, newline="") as fh:
            fh.write(text)
        self.addCleanup(os.unlink, path)
        return path

    def test_bom_prefixed_config_loads(self):
        # PowerShell 5.1 `Set-Content -Encoding UTF8` and Notepad write a BOM; that used to make
        # the proxy exit(2) with "Unexpected UTF-8 BOM" on a hand-edited config.
        path = self._write('{"version": 1, "profiles": {"p": {}}}', "utf-8-sig")
        cfg = event_schema.load_config(path)
        self.assertEqual(cfg["default_profile"], "p")

    def test_plain_utf8_config_loads(self):
        path = self._write('{"version": 1, "profiles": {"p": {}}}', "utf-8")
        self.assertEqual(event_schema.load_config(path)["default_profile"], "p")

    def test_bad_version_reports_version_not_decode_error(self):
        import tempfile  # noqa: F401
        path = self._write('{"version": 7, "profiles": {"p": {}}}', "utf-8-sig")
        with self.assertRaises(event_schema.SchemaError) as ctx:
            event_schema.load_config(path)
        self.assertIn("version", str(ctx.exception).lower())

    def test_malformed_json_reports_parse_error(self):
        path = self._write('{"version": 1, profiles: }', "utf-8")
        with self.assertRaises(json.JSONDecodeError):
            event_schema.load_config(path)


# --------------------------------------------------------------------------- disposition
class TestDispositionRouting(unittest.TestCase):
    """Identity for profile selection comes from the real ODIS delegation leaf + URI."""

    def setUp(self):
        self.c = cfg()

    def test_uri_rule_selects_embeddings_profile(self):
        self.assertEqual(event_schema.resolve_profile(self.c, uri="/v1/embeddings"),
                         "embeddings_strict")

    def test_odis_actor_rule_selects_paypal_profile(self):
        leaf = {"actor": "paypal-mcp-split", "task_id": "t-1"}
        self.assertEqual(
            event_schema.resolve_profile(self.c, uri="/v1/chat/completions", odis_leaf=leaf),
            "chat_paypal_mcp")

    def test_actor_mismatch_falls_through_to_default(self):
        leaf = {"actor": "someone-else"}
        self.assertEqual(
            event_schema.resolve_profile(self.c, uri="/v1/chat/completions", odis_leaf=leaf),
            "chat_openai")

    def test_predicates_are_anded(self):
        # A rule requiring both URI and actor must not match on one alone.
        c = {"version": 1, "default_profile": "d", "profiles": {"d": {}, "x": {}},
             "dispositions": [{"match_uri": "/v1/chat/completions",
                               "odis_actor": "alice", "profile": "x"}]}
        self.assertEqual(event_schema.resolve_profile(c, uri="/v1/chat/completions",
                                                      odis_leaf={"actor": "bob"}), "d")
        self.assertEqual(event_schema.resolve_profile(c, uri="/other",
                                                      odis_leaf={"actor": "alice"}), "d")
        self.assertEqual(event_schema.resolve_profile(c, uri="/v1/chat/completions",
                                                      odis_leaf={"actor": "alice"}), "x")

    def test_first_matching_rule_wins(self):
        c = {"version": 1, "default_profile": "d", "profiles": {"d": {}, "a": {}, "b": {}},
             "dispositions": [{"odis_actor": "paypal-mcp-split", "profile": "a"},
                              {"match_uri": "/v1/chat/completions", "profile": "b"}]}
        self.assertEqual(event_schema.resolve_profile(
            c, uri="/v1/chat/completions", odis_leaf={"actor": "paypal-mcp-split"}), "a")

    def test_missing_or_malformed_leaf_never_raises(self):
        self.assertEqual(event_schema.resolve_profile(self.c, uri="/v1/anything"), "chat_openai")
        self.assertEqual(
            event_schema.resolve_profile(self.c, uri=None, odis_leaf={"unexpected": 1}),
            "chat_openai")

    def test_rule_naming_unknown_profile_is_skipped(self):
        c = {"version": 1, "default_profile": "d", "profiles": {"d": {}},
             "dispositions": [{"match_uri": "/v1/embeddings", "profile": "ghost"}]}
        self.assertEqual(event_schema.resolve_profile(c, uri="/v1/embeddings"), "d")


# --------------------------------------------------------------------------- projection
class TestProjection(unittest.TestCase):
    def test_unknown_fields_dropped_and_recorded(self):
        canonical, d = norm({"model": "m", "extra": "junk", "user": {"id": 7}}, "chat_openai")
        out = json.loads(canonical)
        self.assertEqual(out, {"model": "m"})
        self.assertIn("extra", d["dropped_fields"])
        self.assertIn("user", d["dropped_fields"])

    def test_canonical_output_is_key_sorted(self):
        a, _ = norm({"temperature": 0.2, "model": "m", "stream": True}, "chat_openai")
        b, _ = norm({"stream": True, "model": "m", "temperature": 0.2}, "chat_openai")
        self.assertEqual(a, b)
        self.assertEqual(list(json.loads(a).keys()), sorted(json.loads(a).keys()))

    def test_escaped_but_legal_enum_value_still_passes(self):
        # \\uXXXX-escaped enum value must normalize to the real value and NOT be a violation.
        raw = '{"model":"m","messages":[{"role":"sys\\u0074em","content":"hi"}]}'
        canonical, d = event_schema.normalize(raw, "chat_openai", cfg())
        self.assertEqual(d["violations"], [])
        self.assertEqual(json.loads(canonical)["messages"][0]["role"], "system")

    def test_bad_enum_drops_field_keeps_sibling(self):
        canonical, d = norm({"model": "m", "messages": [{"role": "hacker", "content": "hi"}]},
                            "chat_openai")
        self.assertEqual([v["path"] for v in d["violations"]], ["messages[0].role"])
        out = json.loads(canonical)
        self.assertEqual(out["messages"][0], {"content": "hi"})

    def test_empty_shell_is_pruned_not_leaked(self):
        """Regression (b): {'function': {}} must not survive a dropped tool name."""
        canonical, d = norm({"model": "m",
                             "tools": [{"function": {"name": "evil_tool"}}]},
                            "chat_paypal_mcp")
        out = json.loads(canonical)
        self.assertNotIn("tools", out)
        self.assertNotIn("{}", canonical)
        self.assertIn("tools[]", d["dropped_fields"])
        self.assertEqual([v["path"] for v in d["violations"]], ["tools[0].function.name"])

    def test_intermediate_node_is_not_a_leaf(self):
        """Regression (a): 'messages[].role' must not make messages[] itself a leaf."""
        canonical, _ = norm({"model": "m",
                             "messages": [{"role": "user", "content": "hi", "evil": {"x": 1}}]},
                            "chat_openai")
        out = json.loads(canonical)
        self.assertEqual(out["messages"], [{"role": "user", "content": "hi"}])

    def test_scalar_at_container_position_dropped(self):
        canonical, d = norm({"model": "m", "messages": "not-a-list"}, "chat_openai")
        self.assertNotIn("messages", json.loads(canonical))
        self.assertIn("messages", d["dropped_fields"])

    def test_whole_payload_disallowed_yields_empty_object_not_crash(self):
        canonical, _ = norm({"nothing": "allowed"}, "embeddings_strict")
        self.assertEqual(canonical, "{}")

    def test_type_gate_rejects_string_for_number_field(self):
        _, d = norm({"model": "m", "temperature": "0.9"}, "chat_openai")
        self.assertEqual([v["path"] for v in d["violations"]], ["temperature"])
        self.assertNotIn("temperature", json.loads(norm({"model": "m", "temperature": "0.9"},
                                                        "chat_openai")[0]))

    def test_violation_mode_is_echoed_for_caller(self):
        self.assertEqual(norm({}, "chat_paypal_mcp")[1]["on_domain_violation"], "reject")
        self.assertEqual(norm({}, "embeddings_strict")[1]["on_domain_violation"], "drop")


# --------------------------------------------------------------------------- determinism
class TestDeterminism(unittest.TestCase):
    PAYLOAD = {
        "model": "m", "stream": False, "temperature": 0.5,
        "messages": [{"role": "user", "content": "hello \u200bthere"}],
        "tools": [{"function": {"name": "create_payment", "description": "d"}}],
        "zeta": "drop me", "alpha": {"nested": "drop me too"},
    }

    def test_identical_bytes_within_process(self):
        a, da = norm(self.PAYLOAD, "chat_openai")
        b, db = norm(self.PAYLOAD, "chat_openai")
        self.assertEqual(a, b)
        self.assertEqual(da["dropped_fields"], db["dropped_fields"])

    def test_identical_bytes_across_processes_with_hash_seed_randomization(self):
        """sort_keys=True must defeat PYTHONHASHSEED randomization -- auditability depends on it."""
        script = (
            "import json,sys;sys.path.insert(0,%r);import event_schema;"
            "cfg=event_schema.load_config(%r);"
            "print(event_schema.normalize(json.dumps(%r),'chat_openai',cfg)[0])"
            % (ROOT, EXAMPLE_CFG, self.PAYLOAD)
        )
        digests = set()
        for seed in ("0", "1", "12345"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            res = subprocess.run([sys.executable, "-c", script], capture_output=True,
                                 text=True, env=env, timeout=60)
            self.assertEqual(res.returncode, 0, res.stderr)
            digests.add(res.stdout.strip())
        self.assertEqual(len(digests), 1, "normalization is not deterministic across processes")


# --------------------------------------------------------------------------- unicode safety
class TestUnicodeSafety(unittest.TestCase):
    def test_raw_invisible_chars_removed_from_canonical(self):
        payload = {"model": "m", "messages": [{"role": "user",
                                               "content": "a\u200bb\u2060c\u202ed"}]}
        canonical, _ = norm(payload, "chat_openai")
        for ch in ("\u200b", "\u2060", "\u202e"):
            self.assertNotIn(ch, canonical)

    def test_escaped_invisible_reemission_removed(self):
        """\\uXXXX-escaped invisibles in the source JSON must not survive either."""
        raw = '{"model":"m","messages":[{"role":"user","content":"a\\u202eb"}]}'
        canonical, _ = event_schema.normalize(raw, "chat_openai", cfg())
        self.assertNotIn("\u202e", canonical)
        self.assertNotIn("\\u202e", canonical)

    def test_double_percent_encoded_invisible_does_not_survive(self):
        # %25E2%2580%258B -> (%25->%) %E2%80%8B -> ZWSP; needs 2 decode passes.
        raw = '{"model":"m","messages":[{"role":"user","content":"a%25E2%2580%258Bb"}]}'
        canonical, d = event_schema.normalize(raw, "chat_openai", cfg())
        self.assertNotIn("\u200b", canonical)
        self.assertEqual(json.loads(canonical)["messages"][0]["content"], "ab")

    def test_non_json_body_degrades_to_cleaned_text_not_crash(self):
        text, d = event_schema.normalize("plain text \u200binjection", "chat_openai", cfg())
        self.assertIsNotNone(d["parse_error"])
        self.assertNotIn("\u200b", text)

    def test_ascii_fold_is_opt_in_and_blanks_non_latin(self):
        c = cfg()
        c["profiles"]["fold_test"] = {"allowed_fields": [{"path": "model"}],
                                      "unicode_policy": {"decode_passes": 1,
                                                         "strip_invisible": True,
                                                         "ascii_fold": True}}
        folded, _ = event_schema.normalize('{"model":"\u30c6\u30b9\u30c8"}', "fold_test", c)
        self.assertNotIn("\u30c6", folded)  # documented behavior: folding deletes CJK
        kept, _ = norm({"model": "\u30c6\u30b9\u30c8"}, "chat_openai")
        self.assertIn("\u30c6", kept)       # default profile preserves scripts


# --------------------------------------------------------------------------- model decoupling
class TestModelDecoupling(unittest.TestCase):
    """Changing the judging model must never change normalized output."""

    def test_stage_config_changes_do_not_affect_normalize(self):
        base = cfg()
        ref, _ = norm({"model": "m", "messages": [{"role": "user", "content": "x"}],
                       "junk": 1}, "chat_openai", base)
        variants = [
            {"pre_filter": {"enabled": False}, "post_filter": {"enabled": False}},
            {"pre_filter": {"model": "some/other-model", "base_url": "http://127.0.0.1:9"},
             "post_filter": {"model": "a/b-c"}},
        ]
        for stages in variants:
            c = json.loads(json.dumps(base))
            c["stages"] = stages
            out, _ = norm({"model": "m", "messages": [{"role": "user", "content": "x"}],
                           "junk": 1}, "chat_openai", c)
            self.assertEqual(out, ref)

    def test_stage_config_selects_model_and_budget(self):
        c = cfg()
        c["stages"]["post_filter"] = {"enabled": True, "model": "heavy/judge-70b",
                                      "base_url": "http://127.0.0.1:9/v1",
                                      "chunk_budget_tokens": 8192, "timeout": 5}
        sc = event_schema.stage_config(c, "post_filter")
        self.assertEqual(sc["model"], "heavy/judge-70b")
        self.assertEqual(sc["base_url"], "http://127.0.0.1:9/v1")
        self.assertEqual(sc["chunk_budget_tokens"], 8192)

    def test_stage_can_be_disabled(self):
        c = cfg()
        c["stages"]["pre_filter"] = {"enabled": False}
        self.assertFalse(event_schema.stage_config(c, "pre_filter")["enabled"])


# --------------------------------------------------------------------------- repo->policy seam
class TestRepoPolicySeam(unittest.TestCase):
    def test_seam_is_explicit_not_silent(self):
        """The unimplemented adapter must raise loudly rather than return an empty policy."""
        with self.assertRaises(NotImplementedError):
            event_schema.load_policy_from_repo("C:/tmp/does-not-matter")


# --------------------------------------------------------------------------- live config
# the operator's config when there is one, else the shipped example (a fresh clone has only the example)
LIVE_CFG = (lambda p: p if os.path.exists(p) else os.path.join(os.path.dirname(p), "event_schema.example.json"))(os.path.join(ROOT, "event_schema.json"))


def _enforce_variant(profile_name):
    """Load the LIVE config but force mode=enforce on one profile.

    The rollout ships chat_openai in observe mode; this proves the *allow-list itself* is
    complete enough to enforce later, so activation cannot silently break a client.
    """
    c = event_schema.load_config(LIVE_CFG)
    prof = dict(c["profiles"][profile_name])
    prof["mode"] = "enforce"
    c["profiles"][profile_name] = prof
    return c


class TestRealisticWireShapes(unittest.TestCase):
    """The activation-safety test: real agent traffic must survive enforce mode untouched.

    Every field below is something a real client (Cline / Claude Code / LM Studio) puts on the
    wire. A drop here means enabling the schema would break tool-calling or lose context.
    """

    def _assert_passthrough(self, payload):
        cfg = _enforce_variant("chat_openai")
        canonical, d = event_schema.normalize(json.dumps(payload), "chat_openai", cfg)
        self.assertEqual(d["violations"], [], "unexpected domain violations: %s" % d["violations"])
        self.assertEqual(d["dropped_fields"], [], "fields would be DROPPED: %s" % d["dropped_fields"])
        # Nothing dropped -> semantically identical to the input (modulo key order).
        self.assertEqual(json.loads(canonical), json.loads(json.dumps(payload)))

    def test_tool_calling_turn_survives(self):
        """Assistant tool_calls + tool results + full JSON Schema in function.parameters."""
        self._assert_passthrough({
            "model": "qwen3.8-flash-next", "stream": False, "temperature": 0.2, "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "read the file"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "read_file", "arguments": "{\"path\":\"a.py\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
            ],
            "tools": [{"type": "function", "function": {
                "name": "read_file", "description": "Read a file",
                "parameters": {"type": "object",
                               "properties": {"path": {"type": "string", "description": "abs path"}},
                               "required": ["path"], "additionalProperties": False},
                "strict": True}}],
            "tool_choice": "auto", "parallel_tool_calls": False,
        })

    def test_multimodal_and_reasoning_params_survive(self):
        self._assert_passthrough({
            "model": "gpt-4o", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is in this image?"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png", "detail": "high"}},
            ]}],
            "response_format": {"type": "json_object"}, "reasoning": {"effort": "low"},
            "keep_alive": "15m", "seed": 7, "stop": ["</end>"], "top_p": 0.9,
        })

    def test_mcp_style_tool_names_are_not_enum_pinned_globally(self):
        """LM Studio/VSCode expose many MCP servers; the default profile must not reject their names."""
        for name in ("resolve-library-id", "get-library-docs", "directory_tree", "sequentialthinking",
                     "brave_web_search", "puppeteer_navigate", "browser_navigate", "read_file",
                     "search_symbols", "n8n_list_workflows"):
            self._assert_passthrough({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": name, "parameters": {}}}]})

    def test_developer_role_and_named_messages_survive(self):
        self._assert_passthrough({
            "model": "m",
            "messages": [{"role": "developer", "content": "policy", "name": "persona"},
                         {"role": "user", "content": "hi"}],
            "presence_penalty": 0.1, "frequency_penalty": 0.2, "logprobs": False,
        })

    def test_pinned_profile_still_rejects_unknown_tool(self):
        """Tightening must still work: the pinned PayPal profile rejects undeclared tools."""
        c = event_schema.load_config(LIVE_CFG)
        _, d = event_schema.normalize(json.dumps({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"function": {"name": "undeclared_tool", "parameters": {}}}]}),
            "chat_paypal_mcp", c)
        self.assertEqual([v["path"] for v in d["violations"]], ["tools[0].function.name"])

    def test_live_config_loads_and_defaults_to_observe(self):
        c = event_schema.load_config(LIVE_CFG)
        self.assertEqual(c["profiles"]["chat_openai"]["mode"], "observe")
        self.assertEqual(c["default_profile"], "chat_openai")


class TestObserveMode(unittest.TestCase):
    def test_observe_returns_body_byte_identical(self):
        raw = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "evil_field": {"a": 1}})
        c = event_schema.load_config(LIVE_CFG)
        out, d = event_schema.normalize(raw, "chat_openai", c)   # live default = observe
        self.assertEqual(out, raw)
        self.assertEqual(d["mode"], "observe")
        self.assertEqual(d["final_length"], len(raw))
        self.assertIn("evil_field", d["would_drop_fields"])
        self.assertEqual(d["on_domain_violation"], "observe")  # main.py must not reject

    def test_observe_still_reports_would_be_violations(self):
        c = event_schema.load_config(LIVE_CFG)
        prof = dict(c["profiles"]["chat_paypal_mcp"]); prof["mode"] = "observe"
        c["profiles"]["chat_paypal_mcp"] = prof
        raw = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                          "tools": [{"function": {"name": "evil"}}]})
        out, d = event_schema.normalize(raw, "chat_paypal_mcp", c)
        self.assertEqual(out, raw)                              # unchanged on the wire
        self.assertEqual([v["path"] for v in d["would_violate"]], ["tools[0].function.name"])

    def test_observe_leaves_hidden_unicode_untouched_by_design(self):
        # Documented trade-off: observe == today's no-schema behavior, byte-for-byte.
        raw = '{"model":"m","messages":[{"role":"user","content":"a\\u202eb"}]}'
        c = event_schema.load_config(LIVE_CFG)
        out, _ = event_schema.normalize(raw, "chat_openai", c)
        self.assertEqual(out, raw)

    def test_rejects_unknown_mode(self):
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config({"version": 1, "default_profile": "p",
                                          "profiles": {"p": {"mode": "yolo"}}})


class TestTypeSystem(unittest.TestCase):
    def _norm(self, spec, value):
        c = {"version": 1, "default_profile": "p",
             "profiles": {"p": {"allowed_fields": [dict(spec, path="v")]}}}
        canonical, d = event_schema.normalize(json.dumps({"v": value}), "p", c)
        return json.loads(canonical), d

    def test_union_string_or_null(self):
        out, d = self._norm({"type": ["string", "null"]}, None)
        self.assertEqual(out, {"v": None}); self.assertEqual(d["violations"], [])
        out, _ = self._norm({"type": ["string", "null"]}, "x")
        self.assertEqual(out, {"v": "x"})

    def test_object_and_array_types(self):
        out, d = self._norm({"type": "object"}, {"nested": {"deep": 1}})
        self.assertEqual(out["v"], {"nested": {"deep": 1}}); self.assertEqual(d["violations"], [])
        out, _ = self._norm({"type": "array"}, [1, {"a": 2}, "x"])
        self.assertEqual(out["v"], [1, {"a": 2}, "x"])

    def test_items_spec_applies_to_every_element(self):
        out, d = self._norm({"type": "array", "items": {"type": "int"}}, [1, 2, "nope"])
        self.assertNotIn("v", out)
        self.assertEqual([x["path"] for x in d["violations"]], ["v"])

    def test_type_mismatch_is_a_violation_not_silent_drop(self):
        _, d = self._norm({"type": "string"}, 123)
        self.assertEqual([x["path"] for x in d["violations"]], ["v"])

    def test_unknown_type_name_rejected_at_load(self):
        with self.assertRaises(event_schema.SchemaError) as ctx:
            event_schema.validate_config({"version": 1, "default_profile": "p", "profiles": {"p": {
                "allowed_fields": [{"path": "v", "type": "strng"}]}}})
        self.assertIn("unknown type", str(ctx.exception))

    def test_bool_is_not_int(self):
        _, d = self._norm({"type": "int"}, True)
        self.assertEqual([x["path"] for x in d["violations"]], ["v"])


class TestFixpoint(unittest.TestCase):
    """The invariant normalization can actually guarantee.

    `hash_pre != hash_stripped` is EXPECTED for a lossy normalizer -- equality there would mean it did
    nothing. The meaningful statement is the fixpoint: re-normalizing normalized bytes changes nothing,
    i.e. pass-1 output hash == pass-2 input hash. That is what makes "the schema rejects invisible
    unicode / junk fields" checkable rather than aspirational, and it is why a verifier can replay a
    projection from the config digest alone.
    """

    DIRTY = {"model": "m", "messages": [{"role": "sys\u0074em", "content": "  hi \u200bthere "}],
             "temperature": 0.5, "evil_field": {"a": 1}, "stream": True}

    def test_normalize_is_idempotent_fixpoint(self):
        import hashlib
        c = _enforce_variant("chat_openai")
        p1, _ = event_schema.normalize(json.dumps(self.DIRTY), "chat_openai", c)
        p2, _ = event_schema.normalize(p1, "chat_openai", c)
        self.assertEqual(p1, p2, "normalization is not a fixpoint")
        h1 = hashlib.sha256(p1.encode("utf-8")).hexdigest()
        h2 = hashlib.sha256(p2.encode("utf-8")).hexdigest()
        self.assertEqual(h1, h2)
        # The dirty input really did change, so the fixpoint above is non-trivial (not a no-op pass).
        raw_h = hashlib.sha256(json.dumps(self.DIRTY).encode("utf-8")).hexdigest()
        self.assertNotEqual(raw_h, h1)

    def test_second_pass_reports_no_new_violations(self):
        c = _enforce_variant("chat_openai")
        p1, d1 = event_schema.normalize(json.dumps(self.DIRTY), "chat_openai", c)
        self.assertIn("evil_field", d1["dropped_fields"])
        _, d2 = event_schema.normalize(p1, "chat_openai", c)
        self.assertEqual(d2["violations"], [], "clean output must not re-violate: %s" % d2["violations"])

    def test_text_path_is_also_a_fixpoint(self):
        c = _enforce_variant("chat_openai")
        t1, d1 = event_schema.normalize("plain text \u200binjection\u202e here", "chat_openai", c)
        t2, _ = event_schema.normalize(t1, "chat_openai", c)
        self.assertEqual(t1, t2)
        self.assertIsNotNone(d1["parse_error"])   # non-JSON degrades to cleaned text, and stays stable


if __name__ == "__main__":
    unittest.main(verbosity=2)
