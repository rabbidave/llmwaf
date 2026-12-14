# CLI contract

How `llmwaf` (and `safeagents waf`, once merged) behaves for the people and the agents that run it. The machine
CLI `us` (user-scripts) follows the same rules. A change that breaks one of these is a breaking change.

## 1. Grammar

```
llmwaf [global flags] <command> [arguments] [flags]
```

- Global flags (`--home DIR`, `--config FILE`, `--json`, `--no-color`) are accepted anywhere on the line.
- Every command has `-h/--help`; `llmwaf help <command>` is the same. `llmwaf` alone prints the overview.
- `llmwaf commands --json` lists every command, argument, flag, exit code and JSON schema id, for agents.

## 2. Help never fails

`--help` works with no config, no home, no scores and no network, prints to stdout, and exits 0. It reads no
state. Every command's help has: one-line purpose, usage, flags, 2-4 examples, the exit codes it can return,
and related commands. Commands that wrap a bench script show their own help first, then the script's options.

## 3. Output

- **Human by default**, the same whether stdout is a terminal or a pipe. Results go to stdout; progress,
  warnings and errors go to stderr.
- **Quiet layout**: aligned columns, no boxes or rules, secondary text dim. Colour marks only what needs
  attention (block, fail, warn); a healthy result is plain. No ANSI when stdout is not a terminal, with
  `--no-color`, or with `NO_COLOR` set.
- **`--json`** (or `LLMWAF_OUTPUT=json`): exactly one JSON document on stdout, with `"schema": "llmwaf.<command>/<n>"`.
  Fields are only added within a schema version; renaming or removing one bumps `<n>`.
- `rich` renders the human output when installed (always, under `safeagents[waf]`); without it the same layout
  is printed plainly. Output never depends on which one ran.

## 4. Exit codes

| code | meaning | examples |
|---|---|---|
| 0 | ok, allow | `judge` allowed or flagged in observe; `status` up; `test` passed |
| 1 | a check, test or action failed | `test` case failed; `status` up but degraded |
| 2 | block | `judge --enforce` triggered (the Claude Code hook convention) |
| 64 | usage error | unknown command or flag, bad value |
| 69 | unavailable | proxy not answering; nothing scored yet |
| 78 | configuration error | `--config` names a missing or invalid file |
| 130 | interrupted | Ctrl+C |

2 is reserved for block, so an agent can always tell a block from a mistake.

## 5. Errors

One line on stderr, `llmwaf: <what happened>`, then `  hint: <the exact command or setting that fixes it>`.
Hints are portable (no shell-specific syntax). With `--json`, the error is also a JSON document on stderr:
`{"schema": "llmwaf.error/1", "error": {"code": "config_missing", "message": "...", "hint": "...", "exit": 78}}`.

## 6. Explicit beats fallback

A path, URL or name given explicitly (flag or environment variable) that does not exist is an error (78 or 69),
never a silent fallback to a default. Defaults apply only when nothing was given, and `status`/`--json` say
which source was used.

## 7. Never blocks on a person

Nothing prompts unless stdin and stdout are terminals. Commands that stop, remove or overwrite something take
`--yes`; without a terminal they refuse (64) rather than wait. Commands that only start or add what is missing
are safe to repeat and never ask. `--dry-run` shows what would change.

## 8. Fast and side-effect free to explore

`--help`, `commands`, `status` and `--version` load no judges and touch no models. `--help` returns in under
300 ms.
