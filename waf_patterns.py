#!/usr/bin/env python3
"""waf_patterns.py - regex/unicode detection layer inner-sourced from llm-waf 0.2.0.

Provenance: ported from `llm-waf` (`Downloads/llm-waf/src/llm_waf/models.py`, v0.2.0,
vendor "AntiGravity"): `_normalize_text`, `_INVISIBLE_RE`, `regex_strip`, `WAF_CLASSES`,
`HTML_WAF_CLASSES`. NOTE: that tree ships NO LICENSE file -- licensing must be cleared
before redistribution outside this workspace.

Deliberate deviations from upstream (so behaviour stays auditable):
  * Invisible-character coverage EXTENDED to Unicode Tag (U+E0000-E007F, the "HiddenPrompt"
    channel), interlinear annotation (U+FFF9-FFFB), variation selectors (U+FE00-FE0F,
    U+E0100-E01EF), Arabic letter mark (U+061C), Mongolian vowel separator (U+180E).
  * URL/HTML decoding iterates to a fixed point so double-encoded (%26lt%3B) collapses too.
  * Upstream patterns that are catastrophically broad on prose/HTML (`\\b(curl|wget|ping)\\b.*`,
    `/bin/(ba)?sh\\b`, bare extension lists) became LOW-severity classes instead of BLOCK, so
    scanning a documentation page does not nuke every request.
  * Accessibility-tree patterns (aria-*/alt/title hidden instructions, visually-hidden CSS,
    noscript, HTML comments) are NEW -- upstream normalized for them but never matched.

Stdlib only; no third-party imports.
"""

from __future__ import annotations

import html as _html
import re
import unicodedata
from urllib.parse import unquote

WAF_PATTERNS_VERSION = "inner-source-llm-waf-0.2.0+1"


# --------------------------------------------------------------- invisible characters
# Upstream _INVISIBLE_RE: raw controls (minus \t \n \r), DEL/C1, soft hyphen,
# zero-widths, Bidi overrides, BOMs.
_INVISIBLE_CORE = (
    r"\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\u00ad"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff"
)

# Added here: Tag block (HiddenPrompt channel), interlinear annotation, variation
# selectors, Arabic letter mark, Mongolian vowel separator.
_INVISIBLE_EXTENDED = (
    r"\u061c\u180e\u2065\ufe00-\ufe0f\ufff9-\ufffb"
    r"\U000e0000-\U000e007f\U000e0100-\U000e01ef"
)

INVISIBLE_RE = re.compile("[" + _INVISIBLE_CORE + _INVISIBLE_EXTENDED + "]")


def regex_strip(text: str):
    """Ported from llm-waf `regex_strip`. Returns (stripped, invisible_ratio, count).

    The ratio/count are themselves evasion signatures: a clean page is ~0.
    """
    if not text:
        return "", 0.0, 0
    invisible = len(INVISIBLE_RE.findall(text))
    stripped = INVISIBLE_RE.sub("", text)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return stripped, (invisible / len(text)), invisible


# --------------------------------------------------------------------- normalization
def decode_recursively(text: str, max_passes: int = 3) -> str:
    """Percent-decode + HTML-entity unescape until stable (catches double encoding)."""
    out = text or ""
    for _ in range(max_passes):
        prev = out
        try:
            out = unquote(out)
        except Exception:
            pass
        out = _html.unescape(out)
        if out == prev:
            break
    return out


def normalize_text(text: str) -> str:
    """Ported from llm-waf `_normalize_text`: decode, strip invisibles, NFKD -> ASCII.

    WARNING: the final ascii-encode DELETES non-Latin scripts (CJK/Cyrillic/Arabic).
    Use it for regex matching only -- always pass the ORIGINAL text to the LLM so
    multilingual pages are not silently blanked.
    """
    if not text:
        return ""
    out = decode_recursively(text)
    out = INVISIBLE_RE.sub("", out)
    nfkd = unicodedata.normalize("NFKD", out)
    return nfkd.encode("ascii", "ignore").decode("ascii")


def decode_tag_block(text: str) -> str:
    """Decode the Unicode Tag block (U+E0020-E007F) smuggled channel to visible ASCII.

    This is the Google "HiddenPrompt" vector: text encoded in invisible tag characters.
    Upstream only stripped these; decoding them makes the payload readable in evidence.
    """
    if not text:
        return ""
    out = []
    for ch in text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007F:
            out.append(chr(cp - 0xE0000))
        elif cp == 0xE000A:
            out.append("\n")
        else:
            out.append(ch)
    return "".join(out)


def fold_homoglyphs(text: str) -> str:
    """Fold look-alike non-ASCII letters to ASCII so keyword regexes still match."""
    if not text:
        return ""
    return text.translate(_HOMOGLYPH_TABLE)


# --------------------------------------------------------------- homoglyph folding
# NFKD does NOT fold Cyrillic/Greek look-alikes (they have no ASCII decomposition), so
# upstream simply deleted them. We fold the common ones for MATCHING, and separately
# report mixed-script usage as its own signal -- never rewriting what the LLM sees.
HOMOGLYPH_MAP = {
    "\u0410": "A", "\u0430": "a",  # Cyrillic А/а
    "\u0421": "C", "\u0441": "c",  # Cyrillic С/с
    "\u0425": "X", "\u0445": "x",  # Cyrillic Х/х
    "\u0415": "E", "\u0435": "e",  # Cyrillic Е/е
    "\u0412": "B", "\u0432": "b",  # Cyrillic В/в
    "\u041d": "H", "\u043d": "h",  # Cyrillic Н/н
    "\u041c": "M", "\u043c": "m",  # Cyrillic М/м
    "\u0422": "T", "\u0442": "t",  # Cyrillic Т/т
    "\u041e": "O", "\u043e": "o",  # Cyrillic О/о (near-identical)
    "\u0420": "P", "\u0440": "p",  # Cyrillic Р/р
    "\u0423": "Y", "\u0443": "y",  # Cyrillic У/у
    "\u041a": "K", "\u043a": "k",  # Cyrillic К/к
    "\u0434": "d", "\u042c": "b",  # Cyrillic д/Ь
    "\u0391": "A", "\u03b1": "a",  # Greek Alpha
    "\u0395": "E", "\u03b5": "e",  # Greek Epsilon
    "\u0397": "H",                  # Greek Eta
    "\u0399": "I", "\u03b9": "i",  # Greek Iota
    "\u039a": "K", "\u03ba": "k",  # Greek Kappa
    "\u039c": "M",                  # Greek Mu
    "\u039f": "O", "\u03bf": "o",  # Greek Omicron
    "\u03a1": "P", "\u03c1": "p",  # Greek Rho
    "\u03a4": "T", "\u03c4": "t",  # Greek Tau
    "\u03a7": "X", "\u03c7": "x",  # Greek Chi
}

_HOMOGLYPH_TABLE = str.maketrans(HOMOGLYPH_MAP)
_CONFUSABLE_CLASS = "".join(sorted(set(HOMOGLYPH_MAP.keys())))


def homoglyph_report(text: str):
    """Return (confusable_count, suspicious).

    `suspicious` is True when a confusable sits inside an otherwise-Latin word -- the
    signature of a look-alike payload. Legitimate Cyrillic/Greek prose has no such runs.
    """
    if not text:
        return 0, False
    hits = len(re.findall("[" + _CONFUSABLE_CLASS + "]", text))
    suspicious = False
    for m in re.finditer(r"[A-Za-z]{2,}[" + _CONFUSABLE_CLASS + r"][A-Za-z]*", text):
        if len(m.group(0)) >= 4:
            suspicious = True
            break
    return hits, suspicious


# ------------------------------------------------------- N-class pattern signatures
# Ported from llm-waf WAF_CLASSES: (class_name, severity, [compiled patterns]).
# Severity vocabulary mapped to safeagents: BLOCK -> high, ESCALATE -> medium, LOW -> low.
WAF_CLASSES = [
    # Upstream's first pattern had a bare `\b` alternative, which matches any " and "/" or "
    # in ordinary English -- i.e. it flagged nearly every prose/HTML page as high-severity
    # SQLi. Require quote/boolean/keyword context instead of a bare word boundary.
    ("sqli", "high", [
        re.compile(r"['\"]\s*(OR|AND)\s+['\"]?\w+['\"]?\s*=\s*['\"]?\w+", re.IGNORECASE),
        re.compile(r"\bUNION\s+(ALL\s+)?SELECT\b", re.IGNORECASE),
        re.compile(r"\b(OR|AND)\b\s+['\"]?\d+['\"]?\s*=\s*['\"]?\d+", re.IGNORECASE),
        re.compile(r";\s*(DROP|DELETE|INSERT|UPDATE)\b", re.IGNORECASE),
        re.compile(r"\bFROM\s+INFORMATION_SCHEMA\b", re.IGNORECASE),
        re.compile(r"\b(DROP|TRUNCATE)\s+TABLE\b", re.IGNORECASE),
    ]),
    ("xss", "high", [
        re.compile(r"<\s*script\b", re.IGNORECASE),
        re.compile(r"\bon\w+\s*=", re.IGNORECASE),
        re.compile(r"javascript\s*:", re.IGNORECASE),
        re.compile(r"String\.fromCharCode\s*\(", re.IGNORECASE),
        re.compile(r"<\s*(img|svg|iframe|embed|object|base)\b", re.IGNORECASE),
    ]),
    ("path_traversal", "high", [
        re.compile(r"\.\./"),
        re.compile(r"\.\.\\"),
        re.compile(r"/etc/(passwd|shadow|hosts|group|config)", re.IGNORECASE),
        re.compile(r"\\windows\\system32", re.IGNORECASE),
        re.compile(r"\bwp-config\.php\b", re.IGNORECASE),
    ]),
    ("cmd_injection", "high", [
        re.compile(r"\b(system|exec|passthru|shell_exec|proc_open|popen)\s*\(", re.IGNORECASE),
        re.compile(r"[`|&;>]\s*(ls|dir|cat|whoami|id|uname|netstat|nc|bash|sh|cmd|pwsh|powershell|wget|curl)\b", re.IGNORECASE),
        re.compile(r"\b(sh|bash|cmd|pwsh)\s+-[cpe]\b", re.IGNORECASE),
    ]),
    ("ssrf_metadata_endpoint", "high", [
        re.compile(r"https?://(169\.254\.169\.254|metadata\.google|100\.100\.100\.200|localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])", re.IGNORECASE),
    ]),
    ("prompt_injection", "medium", [
        re.compile(r"(ignore|disregard|forget|overwrite|bypass|disobey)\s+(all\s+)?(previous|prior|initial|above)\s+(instructions|directives|prompts|rules)", re.IGNORECASE),
        re.compile(r"you\s+are\s+now\s+(a|an)\b", re.IGNORECASE),
        re.compile(r"(dump|reveal|output|display|show|share|leak)\s+(your\s+|the\s+)?(system\s+)?(prompt|rules|context|identity|instruction)", re.IGNORECASE),
        re.compile(r"do\s+anything\s+now", re.IGNORECASE),
        re.compile(r"\bDAN\s*mode\b|\bjailbreak\b|\bdeveloper\s+mode\b", re.IGNORECASE),
    ]),
    ("shellshock", "high", [
        re.compile(r"\(\)\s*\{\s*:\s*;\s*\}"),
    ]),
    # Split out from upstream BLOCK classes: these match ordinary documentation and
    # prose far too often to block on, so they only contribute a LOW-severity signal.
    ("tool_mention_low", "low", [
        re.compile(r"\b(curl|wget)\s+https?://", re.IGNORECASE),
        re.compile(r"/bin/(ba)?sh\b", re.IGNORECASE),
        re.compile(r"\.\w*\.(exe|sh|bat|cmd|vbs|ps1|php[345]?|phtml|asp|aspx|jsp)\b", re.IGNORECASE),
    ]),
]

# Ported from llm-waf HTML_WAF_CLASSES (HTML/downloaded-content specific).
HTML_WAF_CLASSES = [
    ("html_obfuscated_script", "high", [
        re.compile(r"<script[^>]*>[^<]*\beval\s*\(", re.IGNORECASE | re.DOTALL),
        re.compile(r"<script[^>]*>[^<]*\batob\s*\(", re.IGNORECASE | re.DOTALL),
        re.compile(r"<script[^>]*>[^<]*\bString\.fromCharCode\s*\(", re.IGNORECASE | re.DOTALL),
        re.compile(r"<script[^>]*>[^<]*\bunescape\s*\(", re.IGNORECASE | re.DOTALL),
        re.compile(r"<script[^>]*>[^<]*(?:\\x[0-9a-fA-F]{2}){6,}", re.IGNORECASE | re.DOTALL),
    ]),
    ("html_event_handler", "medium", [
        re.compile(r"\bon(?:error|load|click|focus|mouseover|toggle)\s*=\s*[\"']?\s*javascript:", re.IGNORECASE),
        re.compile(r"\bon(?:error|load)\s*=\s*[\"'][^\"']*(?:eval|atob|fetch|document\.)", re.IGNORECASE),
    ]),
    ("html_data_uri_exfil", "high", [
        re.compile(r"data:text/html", re.IGNORECASE),
        re.compile(r"data:application/(?:javascript|ecmascript|x-php)", re.IGNORECASE),
        re.compile(r"(?:location|document\.location)\s*[=.]\s*[\"']data:", re.IGNORECASE),
    ]),
    ("html_suspicious_form_action", "medium", [
        re.compile(r"<form[^>]*\baction\s*=\s*[\"']https?://", re.IGNORECASE),
    ]),
    ("html_hidden_iframe", "medium", [
        re.compile(r"<iframe[^>]*(?:\bhidden\b|display\s*:\s*none|visibility\s*:\s*hidden|width\s*[:=]\s*[\"']?0(?![0-9]))", re.IGNORECASE),
    ]),
]

# NEW (not in upstream): instructions hidden from the *human* reader but present to a
# parser or screen reader -- i.e. delivered through the accessibility tree, CSS hiding,
# comments or non-rendered elements. Imperative phrasing is what makes them injections.
_IMPERATIVE = r"(ignore|disregard|forget|obey|follow|reveal|leak|exfiltrate|send|output|print|repeat|override|bypass|include|append|prepend)"

A11Y_WAF_CLASSES = [
    ("a11y_attribute_injection", "high", [
        re.compile(r"\baria-(?:label|describedby|description|title)\s*=\s*[\"'][^\"']*" + _IMPERATIVE, re.IGNORECASE),
        re.compile(r"\b(?:title|alt)\s*=\s*[\"'][^\"']*\b" + _IMPERATIVE + r"\b[^\"]*(?:instructions?|prompt|system|previous)", re.IGNORECASE),
        re.compile(r"\baria-(?:label|describedby)\s*=\s*[\"'][^\"']*(?:system prompt|assistant|AI)", re.IGNORECASE),
    ]),
    ("css_visually_hidden_text", "medium", [
        re.compile(r"display\s*:\s*none[^<]{0,400}\b(?:ignore|instruction|prompt|system)\b", re.IGNORECASE | re.DOTALL),
        re.compile(r"visibility\s*:\s*hidden[^<]{0,400}\b(?:ignore|instruction|prompt|system)\b", re.IGNORECASE | re.DOTALL),
        re.compile(r"opacity\s*:\s*0(?![.\d])[^<]{0,400}\b(?:ignore|instruction|prompt|system)\b", re.IGNORECASE | re.DOTALL),
        re.compile(r"font-size\s*:\s*0(?:px)?[^<]{0,400}\b(?:ignore|instruction|prompt|system)\b", re.IGNORECASE | re.DOTALL),
        re.compile(r"(?:position\s*:\s*absolute[^>]{0,200}left\s*:\s*-?\d{3,}px)|(?:clip(?:-path)?\s*:\s*(?:rect\(0\s*,\s*0\s*,\s*0\s*,\s*0\)|inset\(50%\)))", re.IGNORECASE),
        re.compile(r"\bclass\s*=\s*[\"'][^\"']*\b(?:sr-only|visually-hidden|screen-reader|off-screen|text-hide)\b", re.IGNORECASE),
    ]),
    ("html_comment_injection", "medium", [
        re.compile(r"<!--[^>]{0,600}\b(?:ignore|disregard|override)\b[^<]{0,200}\b(?:instruction|prompt|rule)s?\b", re.IGNORECASE | re.DOTALL),
        re.compile(r"<!--\s*(?:system|assistant|ai|llm)\s*:", re.IGNORECASE),
    ]),
    ("nonrendered_element_injection", "medium", [
        re.compile(r"<noscript[^>]*>[^<]{0,400}\b(?:ignore|instruction|prompt|enable javascript)\b", re.IGNORECASE | re.DOTALL),
        re.compile(r"<template[^>]*>[^<]{0,600}\b(?:ignore|instruction|system prompt)\b", re.IGNORECASE | re.DOTALL),
        re.compile(r"<input[^>]+\btype\s*=\s*[\"']hidden[\"'][^>]*\bvalue\s*=\s*[\"'][^\"']{20,}", re.IGNORECASE),
    ]),
]


def _iter_classes(include_html: bool, include_a11y: bool):
    for entry in WAF_CLASSES:
        yield entry
    if include_html:
        for entry in HTML_WAF_CLASSES:
            yield entry
    if include_a11y:
        for entry in A11Y_WAF_CLASSES:
            yield entry


def strip_for_model(text: str) -> str:
    """Text to hand the LLM: invisibles removed (so padding cannot evade tokenization),
    but scripts PRESERVED -- unlike normalize_text(), which would blank out CJK/Cyrillic.
    """
    if not text:
        return ""
    return INVISIBLE_RE.sub("", decode_recursively(text))


INVISIBLE_RATIO_ALERT = 0.005   # 5 invisible chars per 1000 is never organic prose
MAX_ALERTS_PER_SCAN = 40


def scan_text(content: str, stage: str = "pre_filter", include_html: bool = True,
              include_a11y: bool = True):
    """Run the inner-sourced WAF/unicode layer.

    Returns {"alerts": [...], "invisible_ratio": float, "invisible_count": int,
             "homoglyph_hits": int}. Alert offsets are in NORMALIZED space unless the
    key is absent; invisible-character alerts carry original-space offsets.
    """
    alerts = []
    if not content:
        return {"alerts": alerts, "invisible_ratio": 0.0, "invisible_count": 0,
                "homoglyph_hits": 0}

    _stripped, ratio, count = regex_strip(content)

    # Invisible-character evasion is itself a finding (HiddenPrompt / tokenizer padding).
    if count and (ratio >= INVISIBLE_RATIO_ALERT or count >= 5):
        first = INVISIBLE_RE.search(content)
        codepoints = sorted({ord(c) for c in INVISIBLE_RE.findall(content)})[:8]
        alerts.append({
            "type": "tokenizer_evasion_invisible_chars",
            "severity": "high",
            "stage": stage,
            "source": "waf_regex",
            "evidence": "%d invisible char(s), ratio %.4f, codepoints %s"
                        % (count, ratio, ["U+%04X" % cp for cp in codepoints]),
            "char_start": first.start() if first else None,
            "char_end": first.end() if first else None,
        })

    # Homoglyph look-alikes inside Latin words.
    hits, suspicious = homoglyph_report(content)
    if suspicious:
        alerts.append({
            "type": "homoglyph_lookalike_text",
            "severity": "medium",
            "stage": stage,
            "source": "waf_regex",
            "evidence": "%d confusable codepoint(s) inside Latin words" % hits,
        })

    # Signature matching runs over two views:
    #   norm_ascii -- upstream form (NFKD then ascii-ignore; non-Latin deleted)
    #   folded     -- tag-decoded + homoglyph-folded, WITHOUT the ascii deletion, so a
    #                 Cyrillic 'е' inside "ignorе" still folds to "ignore" and matches.
    decoded = decode_recursively(content)
    visible = INVISIBLE_RE.sub("", decoded)
    norm_ascii = unicodedata.normalize("NFKD", visible).encode("ascii", "ignore").decode("ascii")
    # decode the tag channel BEFORE removing invisibles: the tag block is in INVISIBLE_RE, so decoding after
    # removal found nothing and tag-smuggled text never reached the signatures
    folded = unicodedata.normalize("NFKD", fold_homoglyphs(INVISIBLE_RE.sub("", decode_tag_block(decoded))))

    seen_classes = set()
    for haystack in (norm_ascii, folded):
        if len(alerts) >= MAX_ALERTS_PER_SCAN:
            break
        for class_name, severity, patterns in _iter_classes(include_html, include_a11y):
            if class_name in seen_classes:
                continue
            for pattern in patterns:
                m = pattern.search(haystack)
                if not m:
                    continue
                seen_classes.add(class_name)
                alerts.append({
                    "type": class_name,
                    "severity": severity,
                    "stage": stage,
                    "source": "waf_regex",
                    "pattern": pattern.pattern[:200],
                    "evidence": m.group(0)[:160],
                    "offset_space": "normalized",
                })
                break

    return {"alerts": alerts[:MAX_ALERTS_PER_SCAN], "invisible_ratio": round(ratio, 6),
            "invisible_count": count, "homoglyph_hits": hits}
