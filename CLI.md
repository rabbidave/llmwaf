# CLI contract

How `llmwaf` behaves for the people and agents that run it. Breaking any of these is a breaking change.

- **Grammar:** `llmwaf [--home DIR] [--config FILE] [--json] [--no-color] <command> [args]`; global flags go
  anywhere. Every command has `--help` (also `llmwaf help <command>`); `llmwaf commands --json` lists every
  command, flag, exit code and output schema.
- **Help never fails:** it needs no config, state or network, prints to stdout, exits 0, and returns in under
  300 ms (commands that pass options to a script show that script's help too, which takes longer). It gives the purpose, usage, flags, examples, exit codes and related commands.
- **Output:** human by default, results on stdout, progress and errors on stderr; colour only for what needs
  attention, none when piped or with `NO_COLOR`. `--json` (or `LLMWAF_OUTPUT=json`) prints exactly one document
  with `"schema": "llmwaf.<command>/<n>"`; fields are only added within a version.
- **Errors:** one line, `llmwaf: <what happened>`, then `hint: <the command or setting that fixes it>`; with
  `--json`, also `{"schema": "llmwaf.error/1", "error": {"code", "message", "hint", "exit"}}` on stderr.
- **Explicit beats fallback:** a path, URL or name you give that does not exist is an error, never a silent
  default. `status` and `--json` say which source each setting came from.
- **Never waits on a person:** nothing prompts; every command runs unattended. `bans --dry-run` shows what would
  change. Starting what is missing is safe to repeat.
- **Cheap to explore:** `--help`, `commands`, `status` and `--version` load no judges and touch no models.

| exit | meaning |
|---|---|
| 0 | ok, allow (`judge` allowed or flagged in observe, `status` up, `test` passed) |
| 1 | a check, test or action failed (`status` up but degraded) |
| 2 | block (`judge --enforce`, the Claude Code hook convention); never used for anything else |
| 64 | usage error |
| 69 | unavailable (proxy not answering, nothing scored yet, a port held by another program) |
| 78 | configuration error |
| 130 | interrupted |
