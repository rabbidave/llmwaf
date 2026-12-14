#!/usr/bin/env python3
"""post_filter.py - scan normalized/logged content AFTER askmdb-9b logging.

Same transport, chunking and auth handling as pre_filter (see scanner_client), but with
a post-normalization prompt: it looks for injections that survived stripping or were
reconstituted during normalization/logging.

Usage mirrors pre_filter.py:
  python post_filter.py --input record.json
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
    scan_content,
)


def post_filter(content: str, base_url=None, model=None, api_key=None,
                chunk_budget_tokens=DEFAULT_CHUNK_TOKEN_BUDGET,
                max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS, timeout=None) -> dict:
    """Post-filter normalized content. Returns alerts plus chunk/coverage metadata."""
    result = scan_content(
        content, stage="post_filter", base_url=base_url, model=model, api_key=api_key,
        chunk_budget_tokens=chunk_budget_tokens, max_output_tokens=max_output_tokens,
        timeout=timeout,
    )
    result["post_filter_alerts"] = result["alerts"]
    return result


def main():
    parser = argparse.ArgumentParser(description="Post-filter scan of normalized content")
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
    result = post_filter(content, base_url=args.endpoint, model=args.model, api_key=api_key,
                         chunk_budget_tokens=args.chunk_tokens,
                         max_output_tokens=args.max_output_tokens, timeout=args.timeout)
    print(json.dumps(result, indent=2))
    return 2 if result.get("decision") == "block" else 0


if __name__ == "__main__":
    sys.exit(main())
