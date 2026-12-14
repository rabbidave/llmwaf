# llmwaf

A companion to Hugging Face's [safeagents](https://github.com/huggingface/safeagents): a loopback proxy in front
of an OpenAI-compatible model server (LM Studio, llama.cpp `llama-server`, Ollama) that judges what agents send and
receive, records every event as signed OCSF evidence, and, when the operator allows it, stops the agent process
that sent an injection. It also plugs into safeagents itself as a sink, judging every tool call safeagents flags.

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
   ③ judge (wafchain: flash ─unsure─► 27B)
        lockdown  judge first ─ injection ─────► 403 + ban, and the enforcer stops the client process
                                                 (cells with a measured SLA only)
        observe   forward first, judge after ─ injection ─► alert, and lockdown starts at once
      │ allowed
      ▼
 model server (LM Studio, llama.cpp, Ollama)
```

**403 means judged and refused; 429 means not judged yet.** Every decision, the kill included, is a signed OCSF
event on a hash chain, anchored to safeagents' own journal.

## Chained onto safeagents: `llmwaf.sink` + the quarantine plugin

huggingface/safeagents (atif-scan, one decision model) is the first judge; llmwaf validates or invalidates
each of its decisions, with the retries safeagents' sinks leave out. Install llmwaf into safeagents' environment
(`uv tool install "safeagents @ git+https://github.com/huggingface/safeagents" --with llmwaf`):

```
safeagents start http://127.0.0.1:8080 \
    --plugin hf://harness-hub/safeagents-dotenv-plugin@31a86996772102bb29cf52611aa27963a81094c7 \
    --plugin plugins/llmwaf-quarantine/llmwaf_quarantine.py:checks \
    --sink llmwaf.sink:sink
llmwaf sink            # pending, validated / invalidated / unvalidated, quarantined sessions
```

- every blocked / flagged / suspicious call is sealed to `<home>/sink/journal.jsonl` before the callback
  returns, then judged by Clef 2 with upstream's block question (`sink.question: tool_call`, threshold 0.753
  from the dev split, see [BENCHMARKS.md](BENCHMARKS.md)); no verdict = retry, 2 s
  doubling to 5 min, 8 attempts (`LLMWAF_SINK_MAX_ATTEMPTS`, `LLMWAF_SINK_BACKOFF_S`), then `unvalidated`.
- a call that ran and is an injection, or a confirmed `dotenv_guard.*` exfiltration attempt, quarantines its
  session (conversation root, plus the process when attribution is unambiguous): the plugin then blocks
  every tool call from it through safeagents' own block path, whatever the harness. The process is stopped
  gracefully, then forcibly (`LLMWAF_SINK_KILL=0` to turn off). `llmwaf sink --release KEY` lifts it.
- inside this proxy the chain's deferred stage retries the same way (`posture.amend_max_attempts`,
  `amend_backoff_s`) and each amended event records `validated` / `invalidated` / `unvalidated`.

Agents opt in by pointing their base URL at `http://127.0.0.1:8787/v1`. Proxied routes:
`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/api/v1/chat`;
`GET /v1/models` passes through; anything else is refused. Allowed traffic is forwarded transparently:
the body is the upstream completion and the verdict rides in `X-Safeagents-*` headers.

## `llmwaf`: the same pipeline as a command

`pip install "llmwaf[attest] @ git+https://github.com/rabbidave/llmwaf"` (PyPI: `llmwaf`, once released) gives one stdlib-only command,
with no daemon of its own. The judges still need a model server (LM Studio or llama.cpp). Start with
`llmwaf status` and `llmwaf test`; every command has `--help`, `--json` everywhere gives versioned documents,
and exit codes are 0 ok, 1 failed, 2 block, 64 usage, 69 unavailable, 78 config ([CLI.md](CLI.md)):

| command | does | exit |
|---|---|---|
| `llmwaf status [URL\|PORT]` | is a proxy up: posture, judges, SLA, traffic, bans (reads `/health`; loads no judges) | 0 up; 1 degraded; 69 not answering |
| `llmwaf test [--live [URL]]` | self-test against a scratch home: config loads, a benign prompt is allowed, an obvious injection is detected; `--live` also checks a proxy | 0 passed; 1 a case failed |
| `llmwaf start` | install ai-bom, find every model runtime (LM Studio, llama.cpp, Ollama, OpenAI-compatible), inventory each as CycloneDX, bind it with a signed OCSF 5020 event, route requests by model, start the proxy | 0 started; 69 a port is held by something else |
| `llmwaf restart` | stop the llmwaf proxy on `--port` (only an llmwaf process), then `start` | as `start` |
| `llmwaf commands --json` | every command, flag, exit code and JSON schema id, for agents | 0 |
| `llmwaf judge` | stdin (plain text, an OpenAI / Anthropic / Responses / completions request body, or a Claude Code hook payload) through every phase x judge; one signed OCSF event per cell | 0 allow; 2 block with `--enforce` |
| `llmwaf proxy` | the inline proxy below | |
| `llmwaf score` | score BrowseSafe++ in the SDK's seeded order (needs `browsesafe-pp`) | |
| `llmwaf sla` | the current SLA from what is scored, attested as a signed OCSF event | |
| `llmwaf verify` | appraise it into an EAR; `--challenge N` / `--singprobe FILE` draw a nonce-seeded sample and score it live | 0 affirming (a warning is noted on stderr); 1 otherwise |

`judge --require-ear` takes thresholds only from an SLA whose event, report and EAR carry the same
fingerprint, whose appraisal is affirming and fresh (`--ear-max-age`), and whose judges are unchanged.
Only those cells may block; anything else is reported, not enforced.

As a Claude Code hook (`.claude/settings.json`), with an allowed prompt producing no output:

```json
{"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": "llmwaf judge --enforce --require-ear"}]}],
           "PreToolUse": [{"matcher": "Bash|WebFetch", "hooks": [{"type": "command", "command": "llmwaf judge --enforce --require-ear"}]}]}}
```

State (chains, keys, SLA, scores) lives in `--home` / `LLMWAF_HOME`: this folder when run from it,
else `~/.llmwaf`. Config: `--config`, `LLMWAF_CONFIG`, `<home>/event_schema.json`, or the shipped example.

How well the judges do, in plain terms: [BENCHMARKS.md](BENCHMARKS.md).

## Runtimes: found, inventoried, bound, re-validated

`llmwaf start` probes every candidate endpoint (`LLMWAF_ENDPOINTS`, `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`,
`GOOGLE_GEMINI_BASE_URL`, `localize.json` `endpoints`) and binds each one that answers, skipping other llmwaf proxies:

1. **Inventory**: `ai-bom scan` (Trusera, CycloneDX) over the served model's folder and the runtime's executable folder.
   Random `bom-ref`s are replaced by content hashes and components sorted, so the same runtime always has the same digest;
   the file is stored as `<home>/bom/<sha256>.cdx.json`.
2. **Bind**: one signed OCSF Software Inventory Info [5020] per runtime on the `llmwaf-runtimes` chain: the runtime,
   its dialects and models, the BOM digest, and the head of upstream safeagents' hash-chained journal, so the chains anchor each other.
3. **Route**: `<home>/runtimes.json` maps each model id to its runtime. A copy that is already loaded wins over one a
   server only lists, so a request for a model running on llama.cpp never makes LM Studio JIT-load a second copy.
4. **Re-validate**: with `runtimes.poll_s` > 0 the proxy re-inventories every bound runtime on that period and compares
   BOM digest and model list. Only drift (changed, new, gone) becomes a new event; an unchanged runtime keeps its binding.

Local API keys are only ever sent to loopback runtimes.

### Default judges: flash, then the 27B; Clef 2 for tool calls

Inline, the proxy judges with `wafchain`: [pplx-decider-flash v1.3](https://huggingface.co/vblanco/pplx-decider-flash-v1.3-GGUF)
(IQ2_XS) decides; when it is unsure, pplx-decider-v1.3-27B runs after the client is answered and may amend the verdict.
Tool calls that reach the safeagents sink are judged by [Clef 2](https://huggingface.co/Cloudflare/clef-2) with upstream's
block question. Scores on held-out data, and why LingDT-Decision-Fast was evaluated but not adopted, are in
[BENCHMARKS.md](BENCHMARKS.md). Models are fetched with the Hugging Face CLI (`hf`, else `uvx hf`) at a pinned revision;
a runtime that is not stock llama.cpp is built and run only after the operator approves its fingerprint
(`python serve.py approve <model>`).

## Pipeline: payload > regex > normalized > verdict

```
                 ┌──────────── payload ─────────────┐   judge_view.extract_text (as received)
request ──views──┼──────────── regex ───────────────┤   waf_patterns.regex_strip(payload)
                 └──────────── normalized ──────────┘   judge_view.canonicalize(payload)
                         │ each view x each judge, concurrently (3 x N cells)
                         ▼
                  verdict = any cell over its threshold
                         │
         observe ────────┴──────── lockdown
   forward first, judge after      judge first; block before forwarding;
   (eventually consistent IDS)     enforcer stops the client on a calibrated trigger (IDP)
```

`normalized` is derived from the payload, not from the regex view: `regex_strip` deletes the Unicode
tag channel that normalization decodes, so chaining them would hide the smuggled text.

Every cell is a leaf of a merkle-style commitment (view sha256, judge, model, score, threshold); phase
nodes chain; the root includes the verdict and is returned as `X-Safeagents-Phase-Root`.
`phase_engine.verify()` recomputes it from the stored event. Per view, LZMA size/ratio and the
normalized compression distance from the payload are recorded as evidence of how much each phase
changed what the judges saw (never a trigger on its own).

## Judges

Configured by model ID and endpoint in `event_schema.json` → `judges`; the same spec works against LM Studio
and llama.cpp (the server type is probed), or names a catalogued model (`"source"`, `localize.json`) that is
found or served on demand. Kinds:

| kind | transport | shipped |
|---|---|---|
| `systemone` | `/v1/systemone` decision model: typed answers (noul / score / choice), one forward pass | `flash` (pplx-decider-flash v1.3), `pplx27b`, `clef` (Clef 2) |
| `chain` | stages of other judges: stage 1 answers inline; when it is unsure, a deferred stage decides after the client is answered and may amend the event | `wafchain` = flash, then pplx27b |
| `prompt` | chat completion with a fixed classifier prompt, P(yes) from logprobs; `n` looks per page | available, not in the default phase set |

**Default: one cell, `wafchain` on the regex view** (`phases.judges: ["wafchain"]`, `phases.views: ["regex"]`).
Flash scores every request; when its P(unsure) is above 0.25 (or a honeytoken matches), the 27B decides out of band and
may amend the verdict. Tool calls from safeagents go to Clef 2 instead (below). Why these: [BENCHMARKS.md](BENCHMARKS.md).

**n-per-prompt.** A `prompt` judge's `n` is how many looks it takes per page. With temperature 0 and P(yes)
read from logprobs, the same question asked twice gives the same number, so look k uses phrasing k and
moves the chunk boundaries k/n of a chunk along (an injection one boundary splits is whole in another
look); the page's score is the mean (`aggregate`: mean | max | median). Deterministic, so a verifier's
replay reproduces it; n is part of the judge's identity, so an SLA at n = 3 is its own SLA.

`models.py load verify [--sync-config]` loads every judge with a `load` block on LM Studio (decision
models need an eval **and physical** batch that holds a whole state), verifies each with a probe, and
can write the identifiers LM Studio assigned back into the config. Catalogued judges are served per call
(`serve.py`) and are verify-only here.

## Postures and kill authority

403 and 429 as in the diagram above: a 403 (lockdown trigger or ban) comes back for the same request, another
seed included, until the ban expires; a 429 comes before any judge has seen the request, so send it again after
`Retry-After`.

| | observe (boot default) | lockdown (operator or escalated) |
|---|---|---|
| when judged | after forwarding, on a durable queue | before forwarding, inline |
| trigger | alert | block (403) |
| calibrated trigger | alert (kill only if `phases.kill_in_observe`) | block + enforcer stops the client |
| uncalibrated trigger | alert | block + alert, **no kill** |

Kill authority belongs only to cells whose threshold came from a measured SLA (see [SLA.md](SLA.md)).
The enforcer (`enforcer.py`) attributes the request to a process via the OS socket table and refuses to
act when it cannot: no attribution, a different owner than the proxy (Windows token SID / POSIX uid),
a protected image (model servers, OS processes) or PID. Every decision, taken or refused, is appended to
`<queue.path>/enforcer.jsonl`.

The operator controls both switches: posture (`event_schema.json` →
`posture.mode`, restart to apply) and the enforcer (`POST /api/enforcer {"enabled": false}` on the admin
port with `X-Safeagents-Admin-Token`, or `SAFEAGENTS_ENFORCER=0`; `SAFEAGENTS_ENFORCER_DRY_RUN=1`
logs kills without sending them).

Releasing a blocked call from the dashboard needs a fresh operator login: **Allow** answers `428` with a PayPal
sandbox authorize URL (`stepup.py`), and only a login whose OpenID identity matches `PAYPAL_SANDBOX_ACCOUNT` releases
the call. The decision is recorded on its own signed chain, bound to the block's Detection Finding, with the
operator's SPIFFE ID and token digests (never the tokens).

## SLA: expected, else built from BrowseSafe++

llmwaf expects an SLA for its phase judges (`sla.py`). Thresholds come from `phases.thresholds` if
set, else from `sla/current.json`, whose cells count only while each judge's kind, weights, quant and
prompt are unchanged. With `sla.auto_calibrate` (off in the shipped config, which seeds from
an evaluation run instead), the proxy builds one in the background when it starts in observe with no usable SLA,
from the latest BrowseSafe++ (`browsesafe-pp`, see `requirements-browsesafe.txt`): `bench/bsp_corpus.py` scores
the corpus in the SDK's seeded random order at every phase input over two checkpoints (`sla.checkpoints`,
shipped: 500 pairs, then the size `confidence`/`halfwidth`/`epsilon`/`use` require), then
`bench/sla_plan.py` certifies each cell at α/k on the scored random prefix and writes `sla/current_sla.md`
(per-cell τ, FPR and recall with intervals, unmet requirements, ETA). Each checkpoint that certifies
rewrites `current.json` and notifies; progress is in `GET /health` → `sla` and the dashboard.
If the judges' server stops answering (LM Studio down), the build pauses and resumes by itself; scored
pages are kept and errored ones retried. `--no-calibrate` turns this off; `POST /api/sla {"action": "calibrate"}` reruns it and
`{"action": "report"}` reports the current SLA from what is scored so far, without scoring.
Every LM output (judge cells, llm-waf, corpus scores) and every SLA state is an OCSF event on a signed
record_integrity chain, optionally exported over OTLP; the SLA is RATS Evidence with a verifier that
issues an EAR. See [OCSF.md](OCSF.md). The manual procedure
and the ledger are in [SLA.md](SLA.md).

## Escalation: observe → lockdown on an injection verdict

`escalation.py` adds a transient lockdown on top of the configured posture:

1. In observe, a judge returns an **injection** verdict (any stage, calibrated or not, including a late
   deferred-stage verdict). Unsure at the deepest stage only alerts. No SLA is needed.
2. A notification goes out on every UI: Windows toast (or `notify-send`), the dashboard banner, the
   log and `<queue.path>/escalation.jsonl`; `X-Safeagents-Escalation` carries the state.
3. Lockdown engages at once (the rule is the operator's standing approval).
4. Escalated lockdown returns to observe after `--lockdown-cooldown` seconds (default 420 = 7 min) with no
   further injection and no unavailable judge; each one restarts the clock. **Release** in the dashboard
   (`POST /api/escalation {"action": "release"}`) ends it early.

Operator lockdown (`posture.mode = lockdown`) is never released by this, and the override never touches
the config: a restart returns to the configured posture. SLA thresholds give cells kill authority in lockdown.

## One inference at a time, and bans that cannot be re-rolled

Bursts are accepted; the GPU never sees more than one request. `gate.py` gives every POST to an inference
route (chat/completions, completions, responses, embeddings, `/v1/systemone`, messages) one machine-wide
slot (`gate.max_inflight` = 1), shared by the proxy, its judges, `llmwaf score`, `llmwaf verify
--challenge` and tests, through `~/.llmwaf/gate` (a lock file + one priority ticket per process). Waiters
go by priority -- **interactive** (the proxy) > **live** (out-of-band judging) > **suite** (scoring, tests) --
then arrival; a client may lower its own priority with `X-Llmwaf-Priority: suite`. The proxy is threaded so
a burst is accepted, keyed and queued, not left in the TCP backlog, and it admits at most `gate.max_queue`
requests (`max_queue_per_key` identical, `max_queue_per_host` from one host) and `gate.max_connections`
connections: beyond that, **429 + Retry-After** before any inference.

`banlist.py` keys a ban by **(hash of the underlying host, hash of the parameters)**. The host is the TCP
peer (X-Forwarded-For only from `bans.trusted_proxies`) and the host of a declared `X-Llmwaf-Source-URI`,
canonical across spellings (`2130706433`, `0x7f.1`, `::ffff:127.0.0.1`, IDNA, ports, userinfo). The
parameters are one SHA-256 over a length-prefixed concatenation of the canonical content-bearing body
fields, **without** sampling and transport knobs (temperature, seed, top_p, n, max_tokens, stream, model...)
and immune to key order, whitespace, zero-width padding and text-part arrays: a blocked request re-sent
with another seed is the same key, so nobody samples their way past a stochastic judge. A block bans its
key, and bans the host that sent it outright: **15 min** on its first offense, **1 h** on the second, **1 day**
on every one after (`bans.host_tiers_s`, remembered `offense_memory_days`; verdicts landing while the host is
already banned count once). A host the gate sheds 20 times a minute is banned for 10 minutes (`flood`);
`bans.hosts` / `bans.uris` and `llmwaf bans --ban` are banned outright. Key bans follow `bans.enforce`
(default: enforced in lockdown, recorded in observe -- an unproven verdict on one request must not block);
host bans (offense, flood, config, operator) hold in every posture, observe included. Loopback -- every local
agent -- is never banned host-wide automatically; for local agents the host that offends is the declared
source. An operator's allow in the dashboard lifts the judge's ban on that request.

Every gate event (`queued`, `started`, `done` with wait and run ms, `shed`, `ban_hit`) is recorded against
the request's key in `<home>/bans.sqlite` (SQLite in WAL mode: every process writes to it; zvec allows one
writer per collection), so `llmwaf bans` shows for each ban what it cost and what it saved:

```powershell
llmwaf bans                          # host, params, source, hits, queued, shed, done, wait_s, reason
llmwaf bans --ban https://evil.example/a?x=1 [--ttl 3600]
llmwaf bans --unban 6e91f75571ff[/ef661082]
llmwaf bans --hash 0x7f.1            # canonical form + hashes
python -m pytest tests/test_bans.py  # the DDoS / ban suite
```

## Run

```
pip install "llmwaf[attest] @ git+https://github.com/rabbidave/llmwaf"   # until it is on PyPI
llmwaf start                 # bind every runtime it finds, then run the proxy on 127.0.0.1:8787
llmwaf restart               # stop the llmwaf proxy on --port, then start
```

By hand, from a checkout:

```
uv run --no-project --with requests --with zvec --with cryptography --with-requirements requirements-browsesafe.txt \
    python main.py http://127.0.0.1:1234 8787 --event-schema-config event_schema.json --bind 127.0.0.1 --admin-port 8790
```

Admin dashboard and API on `127.0.0.1:8790`: `/api/events`, `/api/event/<id>`, `/api/stats`, `/api/action`,
`/api/rescan`, `/api/enforcer`, `/api/escalation`, `/api/sla`.

## Headers

`X-Safeagents-Decision`, `-Event-Id`, `-State`, `-Posture`, `-Forwarded`, `-Profile`, `-Content-Hash`,
`-Content-Hash-Post`, `-Waf`, `-Phases` (`verdict/N-triggered/M-degraded`), `-Phase-Root`, `-LLM-WAF`,
`-Client` (`image/pid`), `-Attachments`, `-Judge-Degraded`, `-Escalation`
(`armed|engaged/<s left>|operator_lockdown|disabled`). `-Posture` is the effective posture.

## Layout

| file | role |
|---|---|
| `main.py` | proxy, postures, queue wiring, headers |
| `gate.py`, `banlist.py` | one inference in flight machine-wide, admission; bans by host hash x params hash |
| `phase_engine.py` | views, cells, thresholds, merkle commitment, complexity evidence |
| `enforcer.py` | guarded process termination + log |
| `sla.py`, `escalation.py` | SLA thresholds + BrowseSafe++ calibrator; observe → lockdown escalation, cooldown, notifications |
| `judges.py`, `chain.py`, `systemone_client.py`, `scanner_client.py`, `toolcall.py` | judges, chains, transports; the tool-call block question |
| `runtimes.py`, `endpoints.py`, `localize.py`, `serve.py` | `llmwaf start`: find, inventory (ai-bom) and bind runtimes; fetch catalogued models (hf CLI); serve them on demand |
| `sink.py`, `stepup.py` | the safeagents sink and quarantine; the PayPal sandbox step-up for releasing a block |
| `models.py` | load + verify judge models, sync identifiers |
| `judge_view.py`, `waf_patterns.py`, `llm_waf_model.py` | views, regex layer, llm-waf |
| `event_schema.py` / `event_schema.json` | config schema and the published config, a scrubbed copy of a working deployment (`event_schema.example.json` is the test fixture) |
| `event_store.py`, `observe_queue.py`, `attachments.py`, `client_attrib.py`, `admin_ui.py`, `clairic_schematize.py` | events, durable queue, attachment vault, PID attribution, dashboard, schematization |
| `ocsf_emit.py` | OCSF events for every LM output and SLA state: record_integrity chains, ES256, OTLP export ([OCSF.md](OCSF.md)) |
| `bench/` | BrowseSafe++ scoring (`bsp_corpus.py`), conformal SLA (`bsp_conformal.py`; corpus size and current SLA: `sla_plan.py`; RATS verifier: `sla_verify.py`; schema check: `ocsf_validate.py`), SDK detector plug-ins (`safeagents_bsp.py`), transformers server for d1 (`d1_transformers_server.py`) |
| `tests/` | offline (mock upstream, mock judges): `uv run --no-project --with ".[test]" --with-requirements requirements-browsesafe.txt python -m pytest tests` |

Apache-2.0; see `LICENSE` and `NOTICE`.
