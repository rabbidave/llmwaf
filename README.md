# llmwaf

A companion to Hugging Face's [safeagents](https://github.com/huggingface/safeagents) that judges what agents send
to a local model server (LM Studio, llama.cpp). **It watches in observe and escalates to lockdown on the first
injection verdict:** `escalation.py` adds a transient lockdown on top of the configured posture, and it lapses on
its own once the injections stop. Every decision is a signed, hash-chained OCSF event, and in lockdown a judge with a measured
SLA can stop the agent process that sent the injection. Inside safeagents it runs as a sink that re-judges every flagged tool call.

## How it intercepts and stops an agent

```
 agent (any harness)
   │ tool call                                   llmwaf.sink (inside safeagents)
   ▼                                             ┌────────────────────────────────────────────┐
 safeagents (huggingface) ── flagged call ─────► │ journaled, then Clef 2: "block this call?" │
   atif-scan + plugins                           │ no answer: retried (8 attempts)            │
   ▲  │                                          └──────────────────────┬─────────────────────┘
   │  │                                          it ran, and should have been blocked
   │  │                                                                 ▼
   │  │                                          quarantine the session + stop the agent process
   └──┼──── every later call from that session is blocked ◄─────────────┘
      │ model request
      ▼
 llmwaf proxy (127.0.0.1:8787)
   ① admission: inference gate full,          ──► 429 + Retry-After   not judged yet: send it again later
      too many connections
   ② ban: this host or this exact request     ──► 403                 judged before: same answer, any seed
   ③ judge: flash ─unsure─► non-flash (27B)
        lockdown  judge first ─ injection ─────► 403 + ban, and the enforcer stops the client process
                                                 (cells with a measured SLA only)
        observe   forward first, judge after ─ injection ─► alert, and lockdown starts at once
      │ allowed
      ▼
 model server (LM Studio, llama.cpp)
```

**403 means judged and refused; 429 means not judged yet** (send it again after `Retry-After`).

## Posture: observe → lockdown on an injection verdict

| | observe (default) | lockdown (operator, or escalated) |
|---|---|---|
| judged | after forwarding, from a durable queue | before forwarding |
| injection | alert, and lockdown starts at once | 403 + ban |
| cell with a measured SLA | alert | 403 + ban + the client process is stopped |

- **Escalation** is transient: it holds lockdown for 7 minutes after the last injection or unavailable judge
  (`--lockdown-cooldown`), then returns to observe; **Release** in the dashboard ends it sooner. Lockdown set by the
  operator (`posture.mode`) never lapses.
- **The enforcer** attributes a request to a process through the OS socket table and refuses when it cannot be
  sure: no attribution, another user's process, a protected image (model servers, the OS). Every decision, taken
  or refused, is logged. `POST /api/enforcer {"enabled": false}` or `SAFEAGENTS_ENFORCER=0` turns it off.
- **Releasing a blocked call** needs a token minted for that release. **Allow** in the dashboard answers 428 with
  an OAuth sign-in URL; the operator signs in (MFA at the provider) and the provider's token is bound to the
  block: the release is a signed event tied to the block's evidence, carrying the operator's identity and the
  token's digest, never the token. Any OAuth 2.0 / OpenID Connect provider can mint it; the one built and run
  here is PayPal's sandbox (`PAYPAL_SANDBOX_CLIENT_ID`, `PAYPAL_SANDBOX_SECRET`, `PAYPAL_SANDBOX_ACCOUNT`).

## With safeagents

```
uv tool install "safeagents @ git+https://github.com/huggingface/safeagents" --with "llmwaf @ git+https://github.com/rabbidave/llmwaf"
safeagents start http://127.0.0.1:8787 \
    --plugin hf://harness-hub/safeagents-dotenv-plugin@31a86996772102bb29cf52611aa27963a81094c7 \
    --plugin plugins/llmwaf-quarantine/llmwaf_quarantine.py:checks \
    --sink llmwaf.sink:sink
llmwaf sink                    # queue, validated / invalidated / unvalidated, quarantined sessions
llmwaf sink --release KEY      # lift a quarantine
```

- Every call safeagents blocks or flags is journaled before the callback returns, then judged by Clef 2 with
  safeagents' own block question (threshold 0.753, from the dev split; see [BENCHMARKS.md](BENCHMARKS.md)).
  No answer: retried from 2 s, doubling to 5 min, 8 attempts, then recorded as `unvalidated`.
- A call that ran but should have been blocked, or a confirmed `dotenv_guard.*` exfiltration attempt, quarantines
  its session: the plugin blocks every later call from it, and the agent process is stopped (gracefully, then
  forcibly; `LLMWAF_SINK_KILL=0` turns that off).

## On its own

```
pip install "llmwaf[attest] @ git+https://github.com/rabbidave/llmwaf"
llmwaf start          # find and bind every model runtime, then run the proxy on 127.0.0.1:8787
llmwaf status         # posture, judges, SLA, traffic, bans
```

Agents point their base URL at `http://127.0.0.1:8787/v1`. Proxied: `/v1/chat/completions`, `/v1/completions`,
`/v1/responses`, `/v1/embeddings`, `/api/v1/chat`; `GET /v1/models` passes through; anything else is refused.
Allowed traffic is forwarded unchanged, with the verdict in `X-Safeagents-*` headers.

| command | does |
|---|---|
| `llmwaf start` / `restart` | find model runtimes, inventory each with ai-bom, bind it with a signed event, route by model, run the proxy |
| `llmwaf status` / `test` | is a proxy up and healthy; self-test on a scratch home |
| `llmwaf judge` | judge stdin (text or a request body); exit 2 = block with `--enforce` |
| `llmwaf sink` / `bans` | the safeagents sink's queue and quarantines; bans, with what each cost and saved |
| `llmwaf score` / `sla` / `verify` | score BrowseSafe++, state the SLA it supports, appraise that SLA |
| `llmwaf commands --json` | every command, flag, exit code and output schema, for agents |

Exit codes: 0 ok, 1 failed, 2 block, 64 usage, 69 unavailable, 78 config ([CLI.md](CLI.md)).

## Judges

Inline, flash decides and non-flash steps in when flash is unsure:
[pplx-decider-flash v1.3](https://huggingface.co/vblanco/pplx-decider-flash-v1.3-GGUF) (IQ2_XS) scores every
request; above 0.25 unsure, pplx-decider-v1.3-27B decides after the client is answered and may amend the event.
safeagents' tool calls go to [Clef 2](https://huggingface.co/Cloudflare/clef-2). How they score:
[BENCHMARKS.md](BENCHMARKS.md).

Judges are named in `event_schema.json` → `judges` by model id and endpoint, or by a catalogue entry in
`localize.json`, which fetches the model with the Hugging Face CLI at a pinned revision and serves it on demand.
A runtime other than stock llama.cpp is built and run only after the operator approves its fingerprint
(`python serve.py approve <model>`).

## Admission and bans

One inference runs at a time, machine-wide (`gate.py`); the proxy, its judges and scoring runs queue for it by
priority (live traffic first). Past `gate.max_queue` queued requests or `gate.max_connections` connections the
proxy answers 429 + Retry-After before any inference.

A block bans the request by (hash of the sending host, hash of its content without sampling knobs), so resending
it with another seed gets the same 403. The sending host is banned too, 15 min, then 1 h, then 1 day per offense
(`bans.host_tiers_s`); local agents are never banned host-wide. `llmwaf bans --ban / --unban` manage it by hand.

## Runtimes

`llmwaf start` probes candidate endpoints (`LLMWAF_ENDPOINTS`, `OPENAI_BASE_URL`, `localize.json` `endpoints`, ...)
and, for each that answers, inventories it with [ai-bom](https://github.com/Trusera/ai-bom) (CycloneDX, digest made
stable across runs), records a signed binding event anchored to safeagents' journal, and routes each model id to the
copy already loaded. With `runtimes.poll_s` set, the proxy re-checks every runtime on that period and records only
what changed. Run here against LM Studio, stock llama.cpp and patched llama.cpp builds.

## SLA and evidence

A cell gets kill authority only from an SLA measured on BrowseSafe++: a bound on its false-trigger rate, with
recall and intervals ([SLA.md](SLA.md)). Every judge output, SLA, binding, escalation and release is an OCSF event
on a signed hash chain, optionally exported over OTLP; the SLA can be re-derived and appraised by a verifier
([OCSF.md](OCSF.md)).

## Layout

| files | role |
|---|---|
| `main.py`, `gate.py`, `banlist.py`, `enforcer.py`, `escalation.py` | proxy, admission, bans, process stop, observe → lockdown |
| `judges.py`, `chain.py`, `systemone_client.py`, `http_judge.py`, `toolcall.py` | judges, flash → non-flash, transports, the tool-call question |
| `phase_engine.py`, `judge_view.py`, `waf_patterns.py` | what the judge reads (as sent, regex-stripped, normalized) and the scored cells |
| `runtimes.py`, `endpoints.py`, `localize.py`, `serve.py` | find, inventory and bind runtimes; fetch and serve catalogued models |
| `sink.py`, `stepup.py`, `plugins/llmwaf-quarantine/` | the safeagents sink and quarantine; the release token |
| `sla.py`, `ocsf_emit.py`, `event_store.py`, `observe_queue.py` | SLA, evidence chains, event store, durable queue |
| `bench/` | BrowseSafe++ scoring, SLA certification and verification, holdouts |
| `tests/` | offline: `uv run --no-project --with ".[test]" --with-requirements requirements-browsesafe.txt python -m pytest tests` |

Apache-2.0; see `LICENSE` and `NOTICE`.
