# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""Output for the llmwaf CLI (CLI.md): quiet human text, --json documents, errors with hints, exit codes.

Human output is a list of spans: plain strings, or (text, kind) where kind is one of dim, bad, warn, bold. Colour
is spent only on bad and warn. rich renders it when installed; otherwise ANSI, or plain text off a terminal.
"""

from __future__ import annotations

import json
import os
import sys

OK, FAIL, BLOCK, USAGE, UNAVAILABLE, CONFIG, INTERRUPTED = 0, 1, 2, 64, 69, 78, 130
EXIT_CODES = {
    OK: "ok, allow",
    FAIL: "a check, test or action failed",
    BLOCK: "block (judge --enforce triggered)",
    USAGE: "usage error",
    UNAVAILABLE: "unavailable: proxy not answering, or nothing scored yet",
    CONFIG: "configuration error",
    INTERRUPTED: "interrupted",
}
SCHEMA_VERSION = 1

_ANSI = {"dim": "90", "bad": "31;1", "warn": "33", "bold": "1"}
_RICH = {"dim": "bright_black", "bad": "bold red", "warn": "yellow", "bold": "bold"}


class CliError(Exception):
    """An error the user (or agent) can act on: what happened, and the exact fix."""

    def __init__(self, code: str, message: str, hint: str | None = None, exit: int = USAGE):
        super().__init__(message)
        self.code, self.message, self.hint, self.exit = code, message, hint, exit


class UI:
    def __init__(self, json_mode: bool = False, color: bool | None = None, prog: str = "llmwaf"):
        self.prog = prog
        self.json = json_mode or os.environ.get("LLMWAF_OUTPUT", "").lower() == "json"
        if color is None:
            color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        self.color = color
        self._console = None
        if self.color:
            try:
                from rich.console import Console

                self._console = Console(highlight=False, soft_wrap=True)
            except ImportError:
                if os.name == "nt":
                    os.system("")  # turn on ANSI handling in a classic Windows console

    # ---------------------------------------------------------------------------------------- human output
    def line(self, *spans) -> None:
        if self._console is not None:
            from rich.text import Text

            t = Text()
            for s in spans:
                text, kind = (s, None) if isinstance(s, str) else s
                t.append(text, style=_RICH.get(kind) if kind else None)
            self._console.print(t)
            return
        out = []
        for s in spans:
            text, kind = (s, None) if isinstance(s, str) else s
            out.append("\033[%sm%s\033[0m" % (_ANSI[kind], text) if (kind and self.color) else text)
        print("".join(out))

    def table(self, rows: list[list], gap: str = "  ") -> None:
        """rows of cells; a cell is a str or (str, kind). Columns align on the widest cell; no rules, no header bar."""
        if not rows:
            return
        n = max(len(r) for r in rows)
        width = [0] * n
        for r in rows:
            for i, c in enumerate(r):
                width[i] = max(width[i], len(c if isinstance(c, str) else c[0]))
        for r in rows:
            spans = []
            for i, c in enumerate(r):
                text, kind = (c, None) if isinstance(c, str) else c
                pad = "" if i == len(r) - 1 else " " * (width[i] - len(text)) + gap
                spans.append((text, kind) if kind else text)
                if pad:
                    spans.append(pad)
            self.line(*spans)

    # ---------------------------------------------------------------------------------------- json
    def emit(self, command: str, doc: dict) -> None:
        print(json.dumps({"schema": "%s.%s/%d" % (self.prog, command, SCHEMA_VERSION), **doc}, indent=2, default=str))

    # ---------------------------------------------------------------------------------------- errors
    def error(self, e: CliError) -> int:
        sys.stderr.write("%s: %s\n" % (self.prog, e.message))
        if e.hint:
            sys.stderr.write("  hint: %s\n" % e.hint)
        if self.json:
            doc = {"code": e.code, "message": e.message, "hint": e.hint, "exit": e.exit}
            sys.stderr.write(json.dumps({"schema": "%s.error/%d" % (self.prog, SCHEMA_VERSION), "error": doc}) + "\n")
        return e.exit

    def warn(self, message: str) -> None:
        sys.stderr.write("%s: %s\n" % (self.prog, message))


def mark(ok: bool | None, soft: bool = False):
    """A state cell: quiet when fine, coloured when not."""
    if ok is None:
        return ("--", "dim")
    if ok:
        return "ok"
    return ("warn", "warn") if soft else ("FAIL", "bad")


def ms(seconds: float) -> str:
    return "%.1fs" % seconds if seconds >= 1 else "%dms" % round(seconds * 1000)
