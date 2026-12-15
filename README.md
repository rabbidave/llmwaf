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
   scanner + plugins                             │ no answer: retried (8 attempts)            │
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
   ② ban (lockdown): this exact request,      ──► 403                 judged before: same answer, any seed
      or a host banned for flooding
   ③ judge: flash ─unsure─► non-flash (27B)
        lockdown  judge first ─ injection ─────► 403 + ban, and the enforcer stops the agent process
                                                 (judges with a measured SLA only)
                  flash unsure ────────────────► 202 + Retry-After: held until the 27B decides
        observe   forward first, judge after ─ injection ─► alert, and lockdown starts at once
      │ allowed
      ▼
 model server (LM Studio, llama.cpp)
```

**403 means judged and blocked; 429 means not judged yet; 202 means held for a second opinion.** Retry 429 and
202 after `Retry-After`.

*flash* is a small, fast judge ([pplx-decider-flash v1.3](https://huggingface.co/vblanco/pplx-decider-flash-v1.3-GGUF),
IQ2_XS) that scores every request; *non-flash* is pplx-decider-v1.3-27B, which re-judges the requests flash scores
above 0.25. [Clef 2](https://huggingface.co/Cloudflare/clef-2) is Cloudflare's open decision model; it judges
safeagents' tool calls. How each scores: [BENCHMARKS.md](BENCHMARKS.md).

## Posture: observe → lockdown on an injection verdict

| | observe (default) | lockdown (set by the operator, or escalated) |
|---|---|---|
| judged | after forwarding, from a durable queue | before forwarding |
| injection | alert, and lockdown starts at once | 403 + ban |
| judge with a measured SLA | alert | 403 + ban + the agent process is stopped |

- **Escalation** is temporary: lockdown holds for 7 minutes after the last injection or unavailable judge
  (`--lockdown-cooldown`), then returns to observe; **End lockdown** in the dashboard ends it sooner. Lockdown set by
  the operator (`posture.mode`) never lapses.
- **Thresholds can follow the posture.** Each chain stage (model) can be a band: below `allow_below` it allows,
  above `trigger_above` it blocks, in between the next model decides. A stage's, or the chain's, `lockdown` block
  and `phases.lockdown_thresholds` (per cell) apply only while the proxy is in lockdown, so it can escalate sooner
  and block at a lower score; a deferred stage that finishes after an escalation uses them.
  Each verdict records which set decided. Scoring runs and cached scores are unaffected. None are set by default.
- **The enforcer** finds the sending process through the OS socket table and does nothing when it cannot be sure:
  no match, another user's process, a protected program (model servers, the OS). Every decision, taken or not, is
  logged. `POST /api/enforcer {"enabled": false}` or `SAFEAGENTS_ENFORCER=0` turns it off.
- **Releasing a blocked call** takes a release token: **Allow** in the dashboard answers 428 with an OAuth sign-in
  URL, the operator signs in (MFA at the provider), and the token the provider mints is bound to that block. The
  release is a signed event tied to the block's evidence, with the operator's identity and the token's digest, never
  the token. Any OAuth 2.0 / OpenID Connect provider can mint such a token; `stepup.py` implements PayPal's sandbox
  (`PAYPAL_SANDBOX_CLIENT_ID`, `PAYPAL_SANDBOX_SECRET`, `PAYPAL_SANDBOX_ACCOUNT`), the one built and run here.

## With safeagents

```
uv tool install "safeagents @ git+https://github.com/huggingface/safeagents" --with "llmwaf[attest] @ git+https://github.com/rabbidave/llmwaf"
safeagents start http://127.0.0.1:8787 \
    --plugin hf://harness-hub/safeagents-dotenv-plugin@31a86996772102bb29cf52611aa27963a81094c7 \
    --plugin llmwaf.sink:checks \
    --sink llmwaf.sink:sink
llmwaf sink                    # sink journal: validated / invalidated / unvalidated calls, quarantined sessions
llmwaf sink --release KEY      # lift a quarantine
```

safeagents forwards model traffic to the llmwaf proxy (the URL above) and hands every call it blocks or flags to the
sink, which journals it before the callback returns (durable with the `attest` extra's sealing key, else in memory).
The sink's judge, question and threshold are `sink` in `event_schema.json`; run here: Clef 2, asked safeagents'
block question, threshold 0.753 (tuned on the 30% dev split in [BENCHMARKS.md](BENCHMARKS.md)). With no answer the
call is retried from 2 s, doubling to 5 min, 8 attempts, then recorded as `unvalidated`. A call that ran but should
have been blocked, or a confirmed `dotenv_guard.*` exfiltration attempt, quarantines its session: every later call
from it is blocked and the agent process is stopped (gracefully, then forcibly; `LLMWAF_SINK_KILL=0` turns that off).

## On its own

```
pip install "llmwaf[attest] @ git+https://github.com/rabbidave/llmwaf"
llmwaf start          # find and bind every model runtime, then run the proxy on 127.0.0.1:8787
llmwaf status         # posture, judges, SLA, traffic, bans
```

Agents point their base URL at `http://127.0.0.1:8787/v1`. Proxied: `/v1/chat/completions`, `/v1/completions`,
`/v1/responses`, `/v1/embeddings`, `/v1/messages` (Anthropic), `/api/v1/chat`; `GET /v1/models` passes through;
anything else gets 404. Streams are judged whole, then re-emitted in the client's format (OpenAI or Anthropic).
Allowed traffic is forwarded unchanged, with the verdict in `X-Safeagents-*` headers.

| command | does |
|---|---|
| `llmwaf start` / `restart` | find model runtimes, inventory each with ai-bom, bind it with a signed event, run the proxy |
| `llmwaf status` / `test` | is a proxy up and healthy; self-test on a scratch home |
| `llmwaf judge` | judge stdin (text or a request body); exit 2 = block with `--enforce` |
| `llmwaf sink` / `bans` | the sink journal and quarantines; bans, with what each cost and saved |
| `llmwaf drift` | per judge stage: payload sizes, truncation, fire and unsure rates, p95 latency, PSI against a baseline |
| `llmwaf score` / `sla` / `verify` | score BrowseSafe++, state the SLA it supports, appraise that SLA |
| `llmwaf commands --json` | every command, flag, exit code and output schema, for agents |

Exit codes: 0 ok, 1 failed, 2 block, 64 usage, 69 unavailable, 78 config ([CLI.md](CLI.md)). Settings named
below (`gate.*`, `bans.*`, `sla.*`, `runtimes.*`, `drift.*`) live in `event_schema.json`.

Judges are named in `event_schema.json` → `judges` by model id and endpoint, or by a catalogue entry in
`localize.json`, which fetches the model with the Hugging Face CLI at a pinned revision and serves it on demand.
A judge reads a payload in pieces of `chunk_tokens` (default 3000), at most `max_chunks` of them (default 8, so about
24k tokens); the rest is not read and the verdict says `truncated`. Keep `chunk_tokens` under the judge runtime's
per-slot context, and raise either to cover longer payloads (each piece is one more judge call).
A runtime other than stock llama.cpp runs only after the operator approves its fingerprint
(`python serve.py approve <model>`).

## Admission and bans

One inference runs at a time, machine-wide (`gate.py`); the proxy, its judges and scoring runs wait in the gate
queue by priority (live traffic first). Past `gate.max_queue` waiting requests or `gate.max_connections`
connections the proxy answers 429 + Retry-After before any inference.

In lockdown a block bans the request by a hash of its content that ignores sampling settings (seed, temperature),
so resending it gets the same 403 without another inference. A host that floods is banned for 15 min, then 1 h,
then 1 day per offense (`bans.host_tiers_s`); local agents are never banned host-wide. `llmwaf bans --ban / --unban`
manage bans by hand.

## Runtimes

`llmwaf start` probes candidate endpoints (`LLMWAF_ENDPOINTS`, `OPENAI_BASE_URL`, `localize.json` `endpoints`, ...)
and, for each that answers, inventories it with [ai-bom](https://github.com/Trusera/ai-bom) (CycloneDX; the digest
is stable across runs), records a signed binding event anchored to safeagents' journal, and routes each model id to
the copy already loaded that answers the request's API (404 `no_runtime` when the model is bound but none does). A
JIT load or unload, and a runtime `serve.py` launches, update the routes at once; the poll is the backstop. The
binding also records how each loaded model was loaded (context length, parallel
slots, quant, flash attention, KV cache placement). With `runtimes.poll_s` set, the proxy re-checks every runtime
on that period and records only what changed, a reload with new settings included. Run here against LM Studio,
stock llama.cpp and patched llama.cpp builds.

The judges drift too: the proxy keeps the last `drift.window` calls of each judge stage, captures a baseline from the
first full window, and reports payload size, truncation, fire, unsure and error rates, p95 latency and the PSI of
P(injection) and payload size against that baseline (`llmwaf drift`, `/health` → `drift`, and a line in
`<home>/drift/drift.jsonl` each poll). The sink's judges are recorded too, as `sink/<judge>`, in safeagents'
process (`drift-sink.jsonl`). A changed judge (model, settings or binary) starts a new baseline.

Binding also checks that each live judge fits what its runtime loaded: a decision model's chunk plus question
against the runtime's batch (a smaller batch works, with chunks cut to it and more calls), an LM judge's chunk,
prompt and answer against its context per slot. `llmwaf start` exits 78 when a judge cannot fit; `llmwaf status`
and `llmwaf drift` show the check, and a runtime that does not report the number is left unchecked.

## SLA and evidence

A judge gets stop authority only from a measured SLA (a bound on how often it fires on harmless input, measured on
BrowseSafe++, a benchmark of web pages with and without injected instructions) or from thresholds the operator sets
([SLA.md](SLA.md)). Proxy verdicts, SLAs, runtime bindings, queue incidents, blocks and releases are OCSF events on
a signed hash chain, optionally exported over OTLP, and an SLA can be re-derived and appraised by a verifier
([OCSF.md](OCSF.md)). Escalations and the sink's verdicts are logged, not yet OCSF.

## Layout

| files | role |
|---|---|
| `main.py`, `gate.py`, `banlist.py`, `enforcer.py`, `escalation.py` | proxy, admission, bans, process stop, observe → lockdown |
| `judges.py`, `chain.py`, `systemone_client.py`, `http_judge.py`, `toolcall.py` | judges, flash → non-flash, transports, the tool-call question |
| `phase_engine.py`, `judge_view.py`, `waf_patterns.py` | what the judge reads (as sent, regex-stripped, normalized) and the scored cells; [CAPABILITIES.md](CAPABILITIES.md) states each as invariants |
| `runtimes.py`, `endpoints.py`, `localize.py`, `serve.py` | find, inventory and bind runtimes; fetch and serve catalogued models |
| `sink.py`, `stepup.py`, `plugins/llmwaf-quarantine/` | the safeagents sink and quarantine; the release token |
| `sla.py`, `ocsf_emit.py`, `event_store.py`, `observe_queue.py` | SLA, evidence chains, event store, durable queue |
| `bench/` | BrowseSafe++ scoring, SLA certification and verification, holdouts |
| `tests/` | offline: `uv run --no-project --with ".[test]" --with-requirements requirements-browsesafe.txt python -m pytest tests` |

Apache-2.0; see `LICENSE` and `NOTICE`.
