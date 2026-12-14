# safeagents in OCSF, OTel and RATS

Every model output and every SLA state is an OCSF event on a tamper-evident chain. The SLA is RATS
Evidence that anyone holding the scores can re-derive, so an ODIS artifact can carry it as a stateful
value: one fingerprint that a verifier can trace back to the scored rows.

## What is emitted

| Source | OCSF class | Profiles | Chain (`safeagents\ocsf\<chain>.jsonl`) |
|---|---|---|---|
| each phase-judge cell (payload, regex, normalized x each judge) | API Activity [6003] Create | `ai_operation`, `record_integrity`, `trace` | `safeagents-judges` |
| each llm-waf decision-model call | API Activity [6003] Create | same | `safeagents-judges` |
| each BrowseSafe++ corpus score (`bsp_corpus.py`) | API Activity [6003] Create | same | `safeagents-sla-corpus` |
| each SLA state (`sla_plan.py --attest`, run at every certification and report) | Compliance Finding [2003] | `record_integrity`, `trace` | `safeagents-sla` |

Fields of an LM-output event: `ai_model{ai_provider, name, uid = sha256 of the judge's identity (kind,
model, endpoint, prompt)}`, `dst_endpoint` = the model server, `api.operation` = `judge.<kind>`,
`trace{uid, span{uid, start_time, end_time}}` (one trace per request, one span per cell),
`metadata.correlation_uid` = the request's content hash, the same one the event store and phase Merkle
root use. The verdict (`phase`, `score`, `score_source`, `threshold`, `triggered`, `decision`) and
`view_sha256` (the exact text the model read) are in `unmapped.safeagents`. The page is never in an event.

## Every value describes itself, inside the hash

JSON has no comments, so each value in `unmapped.safeagents` (LM outputs) and in the SLA claims is written
as `{"value": ..., "unit": ..., "means": ...}`. `means` is that instance's own definition, filled with its
own numbers exactly as JCS writes them (never rounded). For example, a cell threshold reads: "d1 at the
payload phase triggers when its score > 0.9082. This is order statistic k = 981 of the 982 benign
calibration scores ..." and a rate reads "... 18 / 1008 = 0.017857142857142856". The descriptions are part
of the fingerprinted event, so they add the text, not just the numbers, to what is hashed and signed:
rewording a description breaks the fingerprint exactly as changing a value does. The verifier regenerates
every description from the re-derived values. If an event was re-hashed with an edited description, its
values still re-derive but its descriptions do not, and `configuration` is contraindicated. Templates
live in one place each (`ocsf_emit.LM_DOC`, `sla_plan.SLA_DOC`). An undescribed SLA metric is an error,
not a silent omission. `ocsf_emit.unwrap()` gives back the plain values.

`record_integrity` (OCSF 1.9, #1661): `attestation_list[0]` = `chain_uid`, `uid`, `authority_uid`,
`prev_event` (absent on genesis), `fingerprint` = SHA-256 over RFC 8785 JCS of the whole event excluding
only `fingerprint` and `signatures`, and one ES256 `digital_signature` (r||s, `serialization_id` 2) by
`safeagents\ocsf\keys\attester.key`, whose certificate is `attester.pem` and whose RFC 7638 thumbprint is
`certificate.uid`. Chain heads persist, so restarts extend the chain. Without `cryptography` the events
are hash-only (forgery-evident back to the last signed event, not signed).

Check a chain against the schema: `python safeagents\bench\ocsf_validate.py --schema-dir <ocsf-schema
checkout> safeagents\ocsf\safeagents-judges.jsonl`. The events also pass the ODIS turn-receipt
verifier's `--profile integrity` (I1 to I3) once that verifier's JCS serializes numbers.

## OTel

`ocsf.otlp.endpoint` (for example `http://127.0.0.1:4318`) adds OTLP/HTTP JSON export to `/v1/logs`:
one log record per event, with the OCSF event as the body. Its attributes are `ocsf.class_uid`,
`ocsf.type_uid`, `ocsf.uid`, `ocsf.fingerprint` and `ocsf.chain_uid`; `traceId`/`spanId` come from
`trace.uid` and `trace.span.uid`. `ocsf.otlp.classes` limits what leaves the machine (for example
`[2003]` sends SLA states only), and `headers` carries collector auth. Export is batched and off-thread,
and a dead collector only counts failures in `/health` → `ocsf.otlp`. The JSONL chain stays the record.

## The SLA as RATS Evidence (RFC 9334)

| RATS role | Here |
|---|---|
| Attester | the safeagents instance: scores the corpus, then `sla_plan.py --attest` emits the claims |
| Evidence | the 2003 event: `unmapped.safeagents.sla` = the claims (per-cell tau, budget use, test FPR and recall with Clopper-Pearson intervals, system FPR and recall, requirements, unmet, status) plus `evidence{rows, rows_digest, prefix_digest, judge_idents, judge_specs_digest, code}`; `claims_digest` = JCS SHA-256 of all of that, also `metadata.correlation_uid` |
| Reference values | the code digests of `sla_plan.py` and `bsp_conformal.py` (`--policy`, default: the verifier's checkout) and the trusted signer certificates (`--certs`) |
| Verifier | `bench/sla_verify.py` re-derives the claims from `scores.sqlite`, using the same settings and the same prefix length |
| Attestation Result | EAR (draft-ietf-rats-ear-04, `eat_profile` `tag:ietf.org,2026:rats/ear#04`) as JSON, and optionally as an ES256 JWT signed by a separate verifier key |

The claims are only what the prefix rows, the settings and the code determine. Time, throughput, ETA
and pairs scored outside the prefix are observations and are left out, so a later verifier with a grown
database still re-derives the same claims for the attested prefix.

Trustworthiness vector (AR4SI generic tiers: 2 affirming, 32 warning, 96 contraindicated):

| Claim | 2 when | otherwise |
|---|---|---|
| instance-identity | fingerprint recomputes, signature verifies against `--certs`, `prev_event` matches `--chain` | 96 (32 if hash-only) |
| executables | code digests equal the reference values | 32 |
| sourced-data | the prefix's rows in the DB hash to `rows_digest` | 96 |
| configuration | re-derived claims equal the attested claims | 96 |

```powershell
python safeagents\bench\sla_verify.py --event safeagents\sla\current_sla.ocsf.json --db safeagents\sla\scores.sqlite `
    --certs safeagents\ocsf\keys --chain safeagents\ocsf\safeagents-sla.jsonl --out safeagents\sla\current_sla.ear.json --sign
```

`ear_status` is the worst tier present. SUFFICIENT or PROVISIONAL is an attester claim
(`ear_attester_claims.sla_status`), not a trust tier: a provisional SLA can be fully affirmed. Running
the verifier on the same machine shows the evidence is internally consistent; an independent appraisal
runs it elsewhere on a copy of `scores.sqlite` and the attester certificate.

## Freshness: `verify --challenge` and `--singprobe`

Replay shows the claims follow from the stored rows. A challenge shows that the judges running now
produce those rows, and that the promise holds on pages the attester did not choose. The verifier picks
a nonce (`--nonce`, default 16 random bytes); every source becomes one more EAR submod carrying it as
`eat_nonce`, and every live score is an OCSF event on the `safeagents-challenge` chain.

| source | sample | checks |
|---|---|---|
| BrowseSafe++ (`--challenge PAIRS`) | the SDK's seeded selection with seed = nonce, skipping the attested calibration prefix | executables: live scores vs the attester's stored ones (within 0.02, same decision at tau); configuration: one-sided binomial test of "FPR <= alpha" on the fresh benign pages at the attested confidence (96 if rejected), and fresh recall's interval vs the attested one (32 if disjoint) |
| SingProbe (`--singprobe FILE`) | records of a SingProbe safety JSONL ordered by sha256(nonce, index); each gives a query item (`Query_Label` with H = safe, H wins) and a response item (`Response_Label`) | configuration: safe items' trigger rate vs alpha, 32 at most. SingProbe labels harmful content, not prompt injection, so it tests the false-trigger budget out of distribution; unsafe items give an overlap rate, not recall |

SingProbe's repository ships no data: point `--singprobe` at a JSONL in its safety format (your own, or a
benchmark you obtained). `judge --require-ear` withdraws thresholds when a challenge is contraindicated
and passes warnings on.

## The ODIS state value

`sla\current.json` → `attestation` = `{chain_uid, uid, fingerprint, signed, signer_jkt, claims_digest,
authority_uid}`. This is the SLA's stateful value. It is a commitment that the Bridge can bind at mint,
the same way the turn-receipt chain head is bound, or that a Passport runtime attestation can carry. It
is never a policy input (RTR-53): policy acts on an EAR, which a verifier issues from that fingerprint.

## Gaps, stated rather than papered over

- The verdict fields (score, threshold, triggered) have no OCSF attribute, so they sit in
  `unmapped.safeagents`. That is a placeholder until an extension or an `ai_status` addition carries them.
- Judges are called with logprobs and a one-token budget, so no `ai_status.stop_reason` is recorded.
- Class choice: a judge call is API Activity [6003] Create, the call that produced the completion. Agent
  activity (6009, ocsf-schema #1754) is still a draft. The SLA state is a Compliance Finding [2003]:
  Pass = sufficient, Warning = provisional, Fail = no cell certified.
- I found no "components" addition for AI in OCSF 1.9.0, 1.10 or main (1.11.0-dev). The nearest are
  `ai_agent` (#1641), `delegation` (#1665), `ai_capability` (1.10, #1729) and `ai_status` (#1704).
- No `digital_signature` algorithm id for EdDSA, so ECDSA P-256. OCSF does not say whether ECDSA
  `value` is DER or r||s; this uses r||s, as JWS does.
- The AR4SI values used are the generic tier values only; no claim-specific codes are asserted.
