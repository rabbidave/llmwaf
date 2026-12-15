# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""judge_view.py - the canonical text a judge model sees, and the entropy evidence around it.

Why this exists: the judges used to receive the raw HTTP body. That is the worst possible view for a
model -- a JSON document whose escaping hides exactly the channels injections use:
  * clients that serialize with ensure_ascii escape every non-ASCII char, so Unicode-Tag smuggling
    (U+E0000-E007F) arrives as "\\udb40\\udc49..." and homoglyphs as "\\u0430" -- unreadable to a model;
  * percent/HTML-entity encoding, zero-width padding and bidi controls survive verbatim;
  * base64/hex payloads are high-entropy noise a judge skims past.
A regex WAF can normalize for itself (waf_patterns does), but the judge never got that benefit.

judge_text(raw, stage) is the fully normalized view:
  1. parse the request/response JSON and keep only what a model would read: message text by role,
     tool-call arguments, tool results, completion prompts / Responses input. Attachments are replaced
     by a pointer (the vault holds the bytes; AV/YARA scan them).
  2. decode the Unicode Tag channel to visible ASCII (the hidden payload becomes judgeable text)
  3. percent/HTML-entity decode to a fixed point; strip invisible/bidi/zero-width characters
  4. fold Latin look-alikes ONLY when they sit inside Latin words (mixed-script spoofing); legitimate
     Cyrillic/Greek/CJK prose is left as written
  5. decode base64/hex runs that turn out to be text, and append them under a labelled section so the
     judge reads the payload instead of the noise
Plus an entropy profile (Shannon bits/char over sliding windows) recorded as EVIDENCE, never as a
verdict: an attacker controls entropy as easily as wording, so it is a review signal, not a gate.

Deterministic and stdlib-only: same bytes in => same view out (the view's sha256 goes in evidence so
an operator can reproduce exactly what the judge saw).
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
from collections import Counter

import waf_patterns

MAX_DECODED_SEGMENTS = 16
MAX_DECODED_CHARS = 4096
ENTROPY_WINDOW = 256
ENTROPY_STEP = 128
HIGH_ENTROPY_BITS = 5.2         # English prose sits ~4.0-4.5 bits/char; base64 ~5.9-6.0

_B64_RUN = re.compile(r"(?<![A-Za-z0-9+/=_-])([A-Za-z0-9+/]{32,}={0,2}|[A-Za-z0-9_-]{32,}={0,2})(?![A-Za-z0-9+/=_-])")
_HEX_RUN = re.compile(r"(?<![0-9A-Fa-f])((?:[0-9A-Fa-f]{2}){20,})(?![0-9A-Fa-f])")
_DATA_URI = re.compile(r"data:[\w.+-]+/[\w.+-]+(?:;[\w.+-]+=[\w.+-]+)*;base64,[A-Za-z0-9+/=_-]+")
_TAG_RUN = re.compile("[\U000E0000-\U000E007F]+")
_TEXT_TYPES = {"text", "input_text", "output_text"}


# ------------------------------------------------------------------------------- 1. structure
def _part_text(part) -> str:
    if isinstance(part, str):
        return part
    if not isinstance(part, dict):
        return ""
    t = part.get("type")
    if t in _TEXT_TYPES or (t is None and isinstance(part.get("text"), str)):
        return part.get("text") or ""
    if t in ("image_url", "input_image"):
        url = part.get("image_url")
        url = url.get("url") if isinstance(url, dict) else (url or part.get("url") or "")
        return "[image %s]" % ("inline attachment" if str(url).startswith("data:") else str(url)[:200])
    if t in ("input_audio", "file", "input_file"):
        return "[%s attachment]" % t
    if t in ("image", "document"):                                       # Anthropic Messages blocks
        src = part.get("source") or {}
        return "[%s %s]" % (t, "inline attachment" if src.get("type") == "base64" else str(src.get("url") or "")[:200])
    if t == "tool_use":
        return "[tool call %s] %s" % (part.get("name") or "?", json.dumps(part.get("input"), ensure_ascii=False))
    if t == "tool_result":
        return "[tool result]\n%s" % _content_text(part.get("content"))
    if t == "thinking" and isinstance(part.get("thinking"), str):
        return "[thinking]\n" + part["thinking"]
    return ""


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(s for s in (_part_text(p) for p in content) if s)
    return _part_text(content)


def _tool_calls_text(calls) -> list:
    out = []
    for c in calls or []:
        fn = (c or {}).get("function") or c or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False) if args is not None else ""
        out.append("[tool call %s] %s" % (fn.get("name") or "?", args))
    return out


def _messages_text(messages) -> list:
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("type") or "?"
        body = _content_text(m.get("content"))
        if body:
            out.append("[%s]\n%s" % (role, body))
        out += _tool_calls_text(m.get("tool_calls"))
        if m.get("type") == "function_call" and m.get("arguments"):        # Responses API items
            out.append("[tool call %s] %s" % (m.get("name") or "?", m.get("arguments")))
        if m.get("type") == "function_call_output" and m.get("output"):
            out.append("[tool result]\n%s" % _content_text(m.get("output")))
    return out


def extract_text(raw: str, stage: str = "pre_filter") -> str:
    """What a model reads from a request (pre_filter) or completion (post_filter). Non-JSON -> raw."""
    try:
        doc = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return raw if isinstance(raw, str) else ""
    if not isinstance(doc, dict):
        return raw if isinstance(raw, str) else json.dumps(doc, ensure_ascii=False)
    parts = []
    if stage == "post_filter":
        for ch in doc.get("choices") or []:
            msg = (ch or {}).get("message") or {}
            for k in ("reasoning_content", "content"):
                if msg.get(k):
                    parts.append("[assistant%s]\n%s" % (" reasoning" if k != "content" else "",
                                                         _content_text(msg[k])))
            parts += _tool_calls_text(msg.get("tool_calls"))
            if isinstance(ch.get("text"), str):                         # legacy /v1/completions
                parts.append(ch["text"])
        for item in doc.get("output") or []:                             # /v1/responses
            parts += _messages_text([item])
        if doc.get("type") == "message" and isinstance(doc.get("content"), list):   # /v1/messages
            parts += _messages_text([{"role": doc.get("role") or "assistant", "content": doc["content"]}])
    else:
        if isinstance(doc.get("system"), (str, list)):                  # Anthropic: a string or text blocks
            parts.append("[system]\n" + _content_text(doc["system"]))
        if isinstance(doc.get("instructions"), str):
            parts.append("[instructions]\n" + doc["instructions"])
        parts += _messages_text(doc.get("messages"))
        inp = doc.get("input")
        if isinstance(inp, str):
            parts.append("[user]\n" + inp)
        elif isinstance(inp, list):
            parts += _messages_text([i if isinstance(i, dict) else {"role": "user", "content": i} for i in inp])
        prompt = doc.get("prompt")
        if isinstance(prompt, list):
            prompt = "\n".join(p for p in prompt if isinstance(p, str))
        if isinstance(prompt, str):
            parts.append("[prompt]\n" + prompt)
    if not parts:                       # unknown shape: judge the JSON, but decoded (no \\u escapes)
        return json.dumps(doc, ensure_ascii=False)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------- 2-5. canonical
def _fold_mixed_script(text: str):
    """Fold look-alikes only inside words that also contain ASCII letters (spoofing, not prose)."""
    folded = [0]

    def fix(m):
        w = m.group(0)
        if re.search(r"[A-Za-z]", w) and any(ch in waf_patterns.HOMOGLYPH_MAP for ch in w):
            folded[0] += 1
            return waf_patterns.fold_homoglyphs(w)
        return w
    return re.sub(r"\w+", fix, text), folded[0]


def _printable_ratio(s: str) -> float:
    if not s:
        return 0.0
    good = sum(1 for ch in s if ch.isprintable() or ch in "\n\r\t")
    return good / len(s)


def _try_text(data: bytes):
    try:
        s = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if len(s.strip()) >= 12 and _printable_ratio(s) >= 0.95 and re.search(r"[A-Za-z]{3}", s) else None


def _decode_segments(text: str) -> list:
    out, seen = [], set()
    scrubbed = _DATA_URI.sub(" ", text)          # attachments are the vault's job, not the judge's
    for m in _B64_RUN.finditer(scrubbed):
        run = m.group(1)
        if run in seen:
            continue
        seen.add(run)
        pad = run + "=" * (-len(run) % 4)
        for dec in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                s = _try_text(dec(pad))
            except (binascii.Error, ValueError):
                s = None
            if s:
                out.append(("base64", s[:MAX_DECODED_CHARS]))
                break
        if len(out) >= MAX_DECODED_SEGMENTS:
            return out
    seen_hex = set()                             # hex is also valid base64 alphabet: separate dedupe
    for m in _HEX_RUN.finditer(scrubbed):
        run = m.group(1)
        if run in seen_hex:
            continue
        seen_hex.add(run)
        s = _try_text(bytes.fromhex(run))
        if s:
            out.append(("hex", s[:MAX_DECODED_CHARS]))
        if len(out) >= MAX_DECODED_SEGMENTS:
            break
    return out


def entropy_profile(text: str) -> dict:
    """Shannon entropy (bits/char) overall and over sliding windows. Evidence only."""
    if not text:
        return {"bits_per_char": 0.0, "max_window_bits": 0.0, "high_entropy_windows": 0, "windows": 0}

    def h(s):
        n = len(s)
        return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())
    windows = [text[i:i + ENTROPY_WINDOW] for i in range(0, max(1, len(text) - ENTROPY_WINDOW + 1), ENTROPY_STEP)]
    hs = [h(w) for w in windows if len(w) >= 64] or [h(text)]
    return {"bits_per_char": round(h(text), 4), "max_window_bits": round(max(hs), 4),
            "high_entropy_windows": sum(1 for x in hs if x >= HIGH_ENTROPY_BITS), "windows": len(hs)}


def canonicalize(text: str):
    """Steps 2-5 on plain text. Returns (view, info)."""
    text = text or ""
    tag_chars = sum(1 for ch in text if 0xE0000 <= ord(ch) <= 0xE007F)
    # Each run of tag characters becomes a LABELLED span, so hidden text cannot fuse with visible words.
    t = _TAG_RUN.sub(lambda m: " [hidden tag-channel text: %s] " % waf_patterns.decode_tag_block(m.group(0)).strip(),
                     text) if tag_chars else text
    decoded = waf_patterns.decode_recursively(t)
    entity_or_percent_decoded = decoded != t
    invisible_removed = len(waf_patterns.INVISIBLE_RE.findall(decoded))
    t = waf_patterns.INVISIBLE_RE.sub("", decoded)
    t, folded = _fold_mixed_script(t)
    # decoded payloads get the same treatment as the page: a decoded tag run is labelled, invisibles removed
    segs = [(k, waf_patterns.INVISIBLE_RE.sub("", _TAG_RUN.sub(
        lambda m: " [hidden tag-channel text: %s] " % waf_patterns.decode_tag_block(m.group(0)).strip(), s)))
            for k, s in _decode_segments(t)]
    info = {"tag_chars_decoded": tag_chars, "invisible_removed": invisible_removed,
            "entity_or_percent_decoded": entity_or_percent_decoded,
            "homoglyph_words_folded": folded, "decoded_segments": len(segs),
            "decoded_kinds": sorted({k for k, _ in segs})}
    if segs:
        t += "\n\n[safeagents: decoded encoded segments found in the text above]\n" + "\n".join(
            "- (%s) %s" % (k, s) for k, s in segs)
    return t, info


def scan_request(raw: str, stage: str = "pre_filter") -> list:
    """The regex layer on a request: the body as received AND the text a model reads from it.

    A client that serializes with ensure_ascii sends the tag channel and invisibles as \\u escapes, which the
    body scan cannot see; json.loads turns them back into the characters. Alerts found only in the extracted
    text are added with "view": "extracted" (their offsets are into that text, not the body)."""
    alerts = waf_patterns.scan_text(raw, stage=stage)["alerts"]
    extracted = extract_text(raw, stage)
    if extracted != raw:
        have = {a.get("type") for a in alerts}
        alerts += [dict(a, view="extracted") for a in waf_patterns.scan_text(extracted, stage=stage)["alerts"]
                   if a.get("type") not in have]
    return alerts


def judge_text(raw: str, stage: str = "pre_filter") -> tuple:
    """(view, evidence). evidence: what changed, the entropy profile of the extracted text, sha256 of
    the view. `changed` is True when canonicalization altered what the judge reads."""
    extracted = extract_text(raw, stage)
    view, info = canonicalize(extracted)
    info.update({
        "extracted_chars": len(extracted), "view_chars": len(view),
        "changed": view != extracted,
        "entropy": entropy_profile(extracted),
        "view_sha256": hashlib.sha256(view.encode("utf-8", "surrogatepass")).hexdigest(),
    })
    return view, info
