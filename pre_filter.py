#!/usr/bin/env python3
"""pre_filter.py - scan raw input BEFORE safeagents processing/normalization.

Backed by scanner_client (local Qwen chat-completions via the LM Studio proxy). Long
content is split into token-budgeted chunks and verdicts are aggregated; if the model
is unreachable or replies unparseably, regex fallback runs and the result is marked
degraded so callers can tell a real clean verdict from a degraded one.

Usage:
  python pre_filter.py --input page.html          # file
  cat page.html | python pre_filter.py --input -  # stdin
  python pre_filter.py --input "some text"        # literal, if not a path
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scanner_client import (  # noqa: E402
    DEFAULT_CHUNK_TOKEN_BUDGET,
    DEFAULT_MAX_OUTPUT_TOKENS,
    read_input,
    resolve_base_url,
    resolve_model,
    scan_content,
)


def pre_filter(content: str, base_url=None, model=None, api_key=None,
               chunk_budget_tokens=DEFAULT_CHUNK_TOKEN_BUDGET,
               max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS, timeout=None) -> dict:
    """Pre-filter raw content. Returns alerts plus chunk/coverage metadata."""
    result = scan_content(
        content, stage="pre_filter", base_url=base_url, model=model, api_key=api_key,
        chunk_budget_tokens=chunk_budget_tokens, max_output_tokens=max_output_tokens,
        timeout=timeout,
    )
    # Backwards-compatible aliases for existing consumers (askmdb-9b logger).
    result["pre_filter_alerts"] = result["alerts"]
    return result


def main():
    parser = argparse.ArgumentParser(description="Pre-filter scan of raw input")
    parser.add_argument("--input", required=True,
                        help="path to a file, '-' for stdin, or literal text")
    parser.add_argument("--endpoint", default=None, help="override scanner base URL")
    parser.add_argument("--model", default=None, help="override model id")
    parser.add_argument("--api-key-file", dest="api_key_file", default=None)
    parser.add_argument("--chunk-tokens", dest="chunk_tokens", type=int,
                        default=DEFAULT_CHUNK_TOKEN_BUDGET)
    parser.add_argument("--max-output-tokens", dest="max_output_tokens", type=int,
                        default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--timeout", type=float, default=None)
    args = parser.parse_args()

    api_key = None
    if args.api_key_file:
        with open(os.path.expanduser(args.api_key_file), "r", encoding="utf-8") as fh:
            api_key = fh.read().strip()

    content = read_input(args.input)
    result = pre_filter(content, base_url=args.endpoint, model=args.model, api_key=api_key,
                        chunk_budget_tokens=args.chunk_tokens,
                        max_output_tokens=args.max_output_tokens, timeout=args.timeout)
    print(json.dumps(result, indent=2))
    # Non-zero exit when blocked so shell pipelines can gate on it.
    return 2 if result.get("decision") == "block" else 0


if __name__ == "__main__":
    sys.exit(main())
