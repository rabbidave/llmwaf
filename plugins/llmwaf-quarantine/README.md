---
license: apache-2.0
tags:
- safeagents
- safeagents-plugin
- atif-scan
- agent-safety
- llmwaf
---

# llmwaf-quarantine

A [safeagents](https://github.com/huggingface/safeagents) / [atif-scan](https://github.com/huggingface/atif-scan)
plugin: once llmwaf's sink validates an injection, every later tool call from that session is blocked.

| Check | Severity | Flags |
|---|---|---|
| `llmwaf.quarantined_session` | critical | a tool call from a quarantined conversation (same first system + user turn), or while every connected client is a quarantined process |

A session is quarantined by `llmwaf.sink` when
- a call safeagents let run (`suspicious`) is judged by Clef 2 as one it should have blocked, or
- a blocked exfiltration attempt (`dotenv_guard.*` from
  [safeagents-dotenv-plugin](https://huggingface.co/harness-hub/safeagents-dotenv-plugin)) is confirmed.

The attributed process is stopped too: gracefully, then forcibly after 5 s, only when exactly one client was
connected, never safeagents itself or another account's process (`LLMWAF_SINK_KILL=0` to turn off).

## Usage

```
uv tool install "safeagents @ git+https://github.com/huggingface/safeagents" --with "llmwaf @ git+https://github.com/rabbidave/llmwaf"
safeagents start http://127.0.0.1:8080 \
    --plugin hf://harness-hub/safeagents-dotenv-plugin@31a86996772102bb29cf52611aa27963a81094c7 \
    --plugin llmwaf_quarantine.py:checks \
    --sink llmwaf.sink:sink
llmwaf sink                      # queue, validations, quarantined sessions
llmwaf sink --release 1a2b3c4d   # lift one
```

The plugin runs as code in the proxy's process; read [`llmwaf_quarantine.py`](llmwaf_quarantine.py) first.

## Harness notes

Session keys survive any harness that resends history each turn (all of them). Context compaction that rewrites
the first turns (Hermes' auxiliary compression) is covered by the process quarantine when attribution was
unambiguous. Subagents and auxiliary tasks are only covered if they go through safeagents: for Hermes, pin
`auxiliary.*` and `delegation.provider` to the safeagents provider (see safeagents' docs/hermes-agent.md).
