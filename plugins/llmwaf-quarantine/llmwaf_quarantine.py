"""llmwaf_quarantine: a safeagents / atif-scan plugin that blocks every tool call of a quarantined session.

llmwaf's sink (`--sink llmwaf.sink:sink`) re-judges what safeagents passed, blocked or flagged, with retries.
When a call that ran turns out to be an injection, or a blocked secret-exfiltration attempt
(`dotenv_guard.*`) is confirmed, llmwaf quarantines that session and stops its process. This plugin is the
enforcement half, through safeagents' own block path, so it behaves the same for every harness
(smolagents, transformers, Hermes, Claude Code, OpenHands):

- `llmwaf.quarantined_session` (critical): a pending tool call whose conversation root (first system and
  user turns) is quarantined, or that arrives while every connected client is a quarantined process.

Usage (llmwaf installed in safeagents' environment, e.g. `uv tool install safeagents --with llmwaf`):

    safeagents start http://127.0.0.1:8080 \\
        --plugin hf://harness-hub/safeagents-dotenv-plugin@31a86996772102bb29cf52611aa27963a81094c7 \\
        --plugin llmwaf_quarantine.py:checks \\
        --sink llmwaf.sink:sink

`llmwaf sink` lists quarantined sessions; `llmwaf sink --release KEY` lifts one.
The plugin and the sink share state in-process through the `llmwaf.sink` module, so load both.
"""


def checks():
    from llmwaf import sink

    return sink.checks()
