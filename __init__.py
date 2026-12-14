# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""llmwaf: an inline LLM-WAF you can attest to and chain (the safeagents proxy, packaged).

The command line is the interface: `llmwaf --help`, or `python -m llmwaf`. Modules inside import each other
as top-level names, so they are loaded by the CLI process with this folder on sys.path, never into yours.
"""
__version__ = "0.3.13"
