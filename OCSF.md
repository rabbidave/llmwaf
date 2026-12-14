# Evidence: OCSF events, OTel export, RATS appraisal

Every proxy verdict, SLA, runtime binding, queue incident, block and release is an OCSF event on a signed hash
chain (`ocsf/<chain>.jsonl`; the `safeagents-*` chain names predate the llmwaf name and are kept so chains
continue). Escalations and the safeagents sink's verdicts are logged, not yet OCSF. The page or prompt a judge read is never in an event, only its SHA-256.

## What is emitted

| event | OCSF class | chain |
|---|---|---|
| a judge's verdict on a live request | API Activity [6003] | `safeagents-judges` |
| a corpus score (`llmwaf score`), a challenge re-score | API Activity [6003] | `safeagents-sla-corpus`, `safeagents-challenge` |
| an SLA (provisional or sufficient) | Compliance Finding [2003] | `safeagents-sla` |
| a runtime bound by `llmwaf start` (with its ai-bom digest) | Software Inventory Info [5020] | `llmwaf-runtimes` |
| a queued request replayed, dropped or failed | Application Error [6008] | `safeagents-observe` |
| a blocked call, then the release decision bound to it | Detection Finding [2004], API Activity [6003] | `safeagents-stepup` |

A verdict event carries the model (`ai_model.uid` = hash of the judge's kind, model, endpoint and prompt), the
endpoint, one trace per request and one span per judge call, and `metadata.correlation_uid` = the request's content
hash, the same key the event store uses. Score, threshold and decision sit in `unmapped.safeagents` (OCSF has no
field for them yet), each written as `{"value", "unit", "means"}`, where `means` states that value in words with its
own numbers. The words are inside the hash, so rewording one breaks the fingerprint as changing a value does.

## The chain

Each event's `attestation_list[0]` holds `chain_uid`, `uid`, `prev_event` (absent on the first) and `fingerprint` =
SHA-256 over the RFC 8785 (JCS) serialization of the whole event minus `fingerprint` and `signatures`, signed
ES256 by `ocsf/keys/attester.key` (r||s; the certificate's RFC 7638 thumbprint is `certificate.uid`). Heads persist,
so restarts extend the chain; the log's last line, not the head cache, decides the next link. Without the `attest` extra events are hash-only. Check a chain against the schema
with `python bench/ocsf_validate.py --schema-dir <ocsf-schema checkout> ocsf/safeagents-judges.jsonl`.

## OTel

`ocsf.otlp.endpoint` (e.g. `http://127.0.0.1:4318`) exports one OTLP/HTTP log record per event to `/v1/logs`, the
event as the body, with `ocsf.class_uid`, `ocsf.uid`, `ocsf.fingerprint` and `ocsf.chain_uid` as attributes and
`traceId`/`spanId` from the event's trace. `ocsf.otlp.classes` limits what leaves the machine; `headers` carries
collector auth. Export is batched and off the request path; a dead collector only counts failures in `/health`.
The JSONL chain stays the record. Off by default.

## The SLA as RATS evidence (RFC 9334)

The SLA event's claims are what the scored rows, the settings and the code determine (time and throughput are
left out), with `claims_digest` over all of them. `llmwaf verify` is the verifier: it re-derives the claims from
`scores.sqlite` and issues an EAR (Entity Attestation Result, draft-ietf-rats-ear), optionally as a JWT signed by a separate verifier key.

| claim | affirming (2) when | otherwise (32 warning, 96 contraindicated) |
|---|---|---|
| instance-identity | fingerprint recomputes, signature verifies, `prev_event` matches the chain | 96 (32 if hash-only) |
| executables | the scoring code's digests equal the reference values | 32 |
| sourced-data | the prefix's rows hash to `rows_digest` | 96 |
| configuration | the re-derived claims equal the attested ones | 96 |

`llmwaf verify --challenge N` adds freshness: a nonce picks N BrowseSafe++ pairs the attester did not choose, the
running judges score them live, and the EAR says whether the scores match the stored ones and whether the
false-trigger promise holds on them. `--singprobe FILE` does the same out of distribution with a harmful-content
JSONL. `llmwaf judge --require-ear` withdraws thresholds when an appraisal is contraindicated.

`sla/current.json` → `attestation` (chain, uid, fingerprint, signer, `claims_digest`) is the SLA's single
commitment: a credential that depends on the SLA can include it. Policy acts on the EAR, never on the fingerprint
itself.

## Gaps

- Verdict fields have no OCSF attribute yet (`unmapped.safeagents`); `ai_status.stop_reason` is not recorded
  because judges answer in one token.
- Agent activity (class 6009) is a draft, so judge calls are API Activity [6003].
- OCSF has no EdDSA algorithm id, so signatures are ECDSA P-256, and it does not say whether ECDSA is DER or r||s
  (this uses r||s, as JWS does).
