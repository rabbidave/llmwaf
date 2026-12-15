# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""http_judge.py - shared HTTP plumbing for judges that call an OpenAI-compatible endpoint.

API key resolution, a JSON POST through the machine-wide inference gate (gate.py) with bounded retry on
transient statuses, and fixed-size chunking of the text under test. Used by judges.py, chain.py and sla.py.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

try:  # one inference request in flight, machine-wide (gate.py)
    import gate
except ImportError:  # imported as part of the llmwaf package
    from . import gate  # type: ignore

DEFAULT_CHUNK_TOKEN_BUDGET = 6000
DEFAULT_CHARS_PER_TOKEN = 4
MAX_CHUNKS = 8
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


def _env(name, default):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def resolve_api_key(explicit=None):
    if explicit:
        return explicit.strip()
    v = os.environ.get("SAFEAGENTS_API_KEY")
    if v and v.strip():
        return v.strip()
    path = os.path.expanduser(_env("SAFEAGENTS_API_KEY_FILE",
                                   os.path.join("~", ".config", "safeagents", "model_api_key")))
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def _chunks(text: str, budget_tokens: int, max_chunks: int | None = None) -> tuple[list, bool]:
    if not text:
        return [""], False
    size = max(512, int(budget_tokens)) * max(1, int(_env("SAFEAGENTS_CHARS_PER_TOKEN", DEFAULT_CHARS_PER_TOKEN)))
    parts = [text[i:i + size] for i in range(0, len(text), size)]
    cap = int(max_chunks or MAX_CHUNKS)
    return parts[:cap], len(parts) > cap


def _post(url: str, payload: dict, api_key, timeout: float):
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer %s" % api_key
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    try:
        with gate.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        return exc.code, {"_raw": exc.read().decode("utf-8", "replace")[:400]}
    except Exception as exc:  # noqa: BLE001
        return 0, {"_error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}


def _post_with_retry(url, payload, api_key, timeout):
    attempts = int(_env("SAFEAGENTS_IDS_RETRIES", "2"))
    delay = float(_env("SAFEAGENTS_IDS_RETRY_BACKOFF_S", "0.5"))
    status, body = 0, {"_error": "not attempted"}
    for attempt in range(attempts + 1):
        status, body = _post(url, payload, api_key, timeout)
        if status == 200 or (status != 0 and status not in RETRYABLE_STATUS) or attempt >= attempts:
            return status, body
        time.sleep(delay * (attempt + 1))
    return status, body
