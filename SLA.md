# SLA: how a judge earns stop authority

Without an SLA a judge's trigger alerts (observe) or blocks (lockdown) but never stops a process. The enforcer
acts only for cells whose threshold comes from a measured, signed SLA, or from thresholds the operator sets in
`phases.thresholds` (which take precedence). A *view* is how the input is prepared for a judge (as sent,
regex-stripped or normalized); a *cell* is one judge on one view.

## The promise

For a judge, corpus and view, with C cells (the default is one cell: flash → non-flash on the regex-stripped view):

> P( false-trigger rate on harmless input > alpha ) <= delta

Each cell is calibrated at alpha/C and delta/C (split conformal), so the system as a whole, which fires when any
cell fires, still meets alpha. Recall and the system's false-trigger rate are measured on the held-out half with exact
(Clopper-Pearson) intervals. A judge call that errors is retried, and counts against the judge if it never answers.

| setting | default | meaning |
|---|---|---|
| `alpha`, `delta` | 0.05, 0.05 | the promise above |
| `confidence` | 0.95 | level of every reported interval |
| `halfwidth` | 0.02 | every reported rate is within ±halfwidth |
| `epsilon` | 0.03 | the scored sample matches the corpus's page mix within epsilon |
| `use` | 0.5 | the threshold uses at least this share of the false-trigger budget, so recall is not thrown away |

The corpus size is the largest of what each setting needs; `python bench/sla_plan.py --plan` prints it for any
settings (at the defaults: 4,802 pairs, set by the ±2% interval on the test half). Below the minimum, the report says `not_certifiable` and
how many pages it would need, rather than emit a threshold it cannot back.

## Building one

1. **Score:** `llmwaf score --n-pairs 500` scores BrowseSafe++ (latest revision, commit recorded) through the
   configured judges, in the SDK's seeded order. Any fully scored prefix of that order is a uniform sample, so the
   SLA is certified on the longest scored prefix only.
2. **State it:** `llmwaf sla` (or `POST /api/sla {"action": "report"}`) writes `sla/current_sla.{json,md,ocsf.json}`:
   per-cell threshold, false-trigger rate and recall with intervals, unmet requirements and an ETA. Status is
   `provisional` until every requirement is met, then `sufficient`. The proxy takes its thresholds from
   `sla/current.json`, which the calibrator writes (below, or `POST /api/sla {"action": "calibrate"}`).
3. **Prove it:** each SLA is a signed OCSF Compliance Finding; `llmwaf verify` re-derives it from the scores and
   issues an attestation result, and `--challenge N` re-scores a fresh, nonce-chosen sample live ([OCSF.md](OCSF.md)).

With `sla.auto_calibrate` the proxy calibrates in the background when it starts in observe without a usable SLA, at
`sla.checkpoints` (default 2,000 pairs, then `auto`: the size the settings require). Scored pages are kept, so a
restart resumes. Settings are in `event_schema.json` → `sla`.

**Holdouts.** The SLA is certified on BrowseSafe++; `llmwaf sla` also reports the certified threshold on every
scored holdout (`llmwaf score --corpus <name>`): `llmail` (adaptive email attacks plus harmless mail), `notinject`
(harmless prompts full of trigger words) and `singstreambench` (harmful content, not injection). These are
measurements, not guarantees: a few hundred harmless texts cannot certify a tight alpha per source.

**Sharing the GPU.** Scoring yields to live use: while you use the machine or the proxy has just judged a request,
each judge gets one call in flight; when idle it ramps up to `sla.concurrency`, halving on an error or a slow call
(`pacer.py`, status in `sla/pacer.json`). Off Windows the scorer also lowers its own CPU priority.

## Established SLAs

One row per run that certified; keep the run folder.

| date | judges (model @ quant) | corpus / split / view | C | alpha | delta | harmless calibration / cell | test false-trigger rate [95%] | test recall [95%] | run folder |
|---|---|---|---|---|---|---|---|---|---|
| — | none established yet | | | | | | | | |
