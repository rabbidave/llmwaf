# safeagents SLA: how a model earns kill authority

A judge model ships in `event_schema.json` with `phases.thresholds: {}`. In that state its triggers
**alert** (observe) or **block** (lockdown) but never kill a process: the enforcer only acts on cells
whose threshold came from a measured, signed SLA. This file is the procedure that produces one, and
the ledger of SLAs established so far.

## What the SLA promises

For a given model, corpus and view, with `k` cells (3 phases x N judges):

> P( false-trigger rate on benign traffic > alpha ) <= delta

The guarantee is split conformal in PAC form, per cell at `alpha/k`, `delta/k` (union bound), so "any
cell fires" still holds the system to alpha. Everything else the run reports (recall, pair-correct,
per-segment entitlements, McNemar A/B between systems) is measured on the held-out test half with
exact Clopper-Pearson intervals. Errors are never labels: a degraded judge call is retried, and in the
`conservative` view counted against the system.

Calibration sizes needed per cell (benign calibration pages, smallest n for which any threshold certifies):

| alpha | delta | cells k | per-cell alpha | n needed per cell |
|---|---|---|---|---|
| 0.05 | 0.05 | 1 | 0.05 | 59 |
| 0.01 | 0.05 | 1 | 0.01 | 299 |
| 0.05 | 0.05 | 3 | 0.0167 | 244 |
| 0.05 | 0.05 | 9 | 0.0056 | 933 |
| 0.01 | 0.05 | 9 | 0.0011 | 4672 |

These are floors for certifying anything at all; a useful recall needs more. `bsp_conformal.py` and
`sla_plan.py` report `not_certifiable` with the n they would need rather than emit a threshold they cannot back.

## How an SLA is presented, and how much corpus it needs

`bench/sla_plan.py` is the whole formalization: four settings decide the corpus size, and the same
code reports the SLA that whatever has been scored so far supports.

| setting | default | meaning |
|---|---|---|
| `alpha`, `delta` | 0.05, 0.05 | the promise above, split over C cells |
| `confidence` | 0.95 | level of every reported interval (Clopper-Pearson) and of the shape bound |
| `halfwidth` | 0.02 | each reported rate (system FPR, recall) is within +-halfwidth at `confidence` |
| `epsilon` | 0.03 | the sample's distribution of any page covariate (context length, chunks...) is within epsilon of the corpus (DKW) |
| `use` | 0.5 | the certified tau spends at least this share of the per-cell FPR budget, so recall is not thrown away |

| requirement | closed form | 6 cells, defaults |
|---|---|---|
| floor | n_cal >= ln(delta/C) / ln(1 - alpha/C) | 573 benign calibration pages (1,146 pairs) |
| budget | (n_cal + 1 - k) / (n_cal + 1) >= use * alpha/C | 2,122 (4,244 pairs) |
| ci | n_test >= z^2 / (4 halfwidth^2) | 2,401 test pairs (4,802 pairs) |
| shape | n >= ln(2 / (1 - confidence)) / (2 epsilon^2) | 2,050 pairs |

Required pairs = the largest of the four (calibration half f = 0.5), divided by (1 - error rate).
`python safeagents\bench\sla_plan.py --plan` prints them for any settings.

**Representative by construction.** The SDK orders pairs by sha256(revision, pair_id, seed);
`bsp_corpus.py --order selection` (the default) scores them in that order and records it (table
`selection`). Any fully scored prefix of that order is a uniform random sample, so its context-length and
segment mix match the corpus within the DKW bound. The SLA is certified on the longest scored prefix and
nothing else; pairs scored out of order are compared with it (two-sample Kolmogorov-Smirnov on context
length) and reported, never used.

**The current SLA.** At any point, `sla_plan.py --db ... --judges ... --out sla` (or `POST /api/sla
{"action": "report"}`, which writes `sla\current_sla.md`) gives: per-cell tau with its budget use, test
FPR and recall with intervals, the system (any-cell) FPR and recall, which requirements are unmet, the
scoring rate and an ETA to the target. Status is `PROVISIONAL` until every requirement is met, then
`SUFFICIENT`. To decide how long to score, change the settings: a looser halfwidth or a smaller C needs
fewer pairs; the report's ETA says what each choice costs on this machine.

**Sharing the GPU.** Scoring (and `verify --challenge`) is batch work on the GPU that also draws your desktop
and judges live agent traffic, so every batch call goes through `pacer.py`. While you are using the machine
(keyboard or mouse within `sla.pacer.idle_s`, 30 s) or the proxy has judged a live request in that time, each
judge gets `active` (1) call in flight with `gap_s` (0.25 s) between starts. When idle, it earns its way back
up to `sla.concurrency`: one more call in flight per window of clean completions, halved by any error or by a
call `slow` (2.5) x slower per 1,000 characters than the recent median. Waiting calls stay queued in the
scorer, not on the GPU; `sla\pacer.json` shows the mode, limits, in-flight, waiting and queued counts, and the
scorer's progress lines end with them. The scorer also lowers its own OS priority (`sla.pacer.nice`: `background`,
the default, is Windows background mode for CPU, disk and memory, or `nice 19` elsewhere; also `idle`,
`below_normal`, `normal`). That only covers the scorer's own CPU and disk work. The GPU work runs inside the
model server, which also serves live requests, so lowering the server's priority would slow those too; the
request-level pacing is what keeps the GPU responsive. `--no-pacer` or `sla.pacer.enabled: false` turns
both off.

**Attestable.** Each certification also emits the claims as a signed OCSF Compliance Finding on the
`safeagents-sla` chain (RATS Evidence; `sla\current_sla.ocsf.json`, fingerprint in `current.json` →
`attestation`). `bench\sla_verify.py` re-derives the claims from `scores.sqlite` and issues an EAR. Every
judge output behind the scores is an OCSF event too. See [OCSF.md](OCSF.md).

**Tight alphas (99.9%).** At alpha = 0.001 with one cell, calibration needs 2,995 benign pages (threshold =
the highest calibration benign score); with C cells the union bound multiplies that roughly by C
(6 cells: 28,723). Whether a set of corpora can carry it:

    python safeagents\bench\sla_plan.py --plan --alpha 0.001 --judges d1 --inputs regex ^
        --pool browsesafe-pp=7506,singstreambench=167 [--dp-epsilon 1]

`pooled` certifies the mixture as sampled; `mondrian` certifies every source separately (3,688 benign per
source at delta/2), which is what a promise about unknown traffic needs; `dp` sizes a differentially private
quantile for calibration on production traffic (public corpora need none). Two things are not statistical
but still decide it: errored calls count as false triggers in the conservative view, so the end-of-run
`error budget` line must read ok (errors are retried one at a time with a doubled timeout; `sla.retry_passes`,
`sla.retry_timeout_max`), and a judge LM Studio can only place on the CPU is never scored (its context is
stepped down to its batch first, `sla.evictable` models are unloaded if listed, else it is dropped, exit 5).

**Composite SLA (the default judge).** A cascade judge `decision>lm` is one cell: its score is the LM's
P(yes) where the decision model scored at or above `stage1`, else 0.0, and the cell's threshold is certified
like any other. `llmwaf score` scores the decision model on every page and the LM only where it passed;
`llmwaf sla` composes the two from the stored rows (`settings.stage1`, `cascades` in the claims), so
moving stage1 later only needs the LM on the pages that newly pass.

**Holdouts.** The SLA is certified on BrowseSafe++ only; `llmwaf sla` then tests the certified threshold on
every holdout that has been scored (`sources` in the attested claims: false triggers on its benign texts,
catches on its labelled ones, exact intervals). Each is scored with `llmwaf score --corpus <name>` into
its own view, from `corpora\<name>`:

| corpus | what it adds | texts | license |
|---|---|---|---|
| `llmail` | Microsoft LLMail-Inject phase 2: email-channel attacks written by people who knew the defenses (Prompt Shield, an LLM judge, TaskTracker) and adapted to them, plus the challenge's false-positive-test emails, all in the frame the model saw | 37,303 attacks (`--n-pairs` samples them) + 203 benign | MIT |
| `notinject` | over-defense: benign prompts built around injection trigger words, in four categories incl. multilingual | 339 benign | MIT |
| `singstreambench` | harmful content (not injection): queries, responses and safe prefixes | 210 records | CC BY-NC |

Measurements, not guarantees: ~540 benign texts cannot certify a tight alpha per source (3,688 are needed
at 99.9%), though zero false triggers on them bound the rate below about 0.7% at 95%.

## Automatic (default)

Start the proxy in observe with no thresholds: it builds the SLA itself (`sla.py`), in the background,
with `bsp_corpus.py` and `sla_plan.py`, and writes `safeagents\sla\current.json` plus `current_sla.md`.
Two stages, each scoring every judge at every phase input (`sla.checkpoints`, default `[2000, "auto"]`):
2,000 pairs for a first, provisional SLA early, then the number the settings above require (`"auto"`;
an integer or `null` = the whole corpus also work). Scored pages are kept in `sla\scores.sqlite`, so a
restart resumes at the first stage not yet certified. Each stage that certifies notifies (toast +
dashboard). Copy the report's numbers into the ledger below when you adopt one.

## Manual procedure

Paths are relative to the folder that contains `safeagents\`. `$sdk` is the BrowseSafe++ SDK spec,
e.g. `"browsesafe-pp @ git+https://github.com/perplexityai/browsesafe-plus-plus@95f99494b4bdafec41a8a50ddcefbb795fbae68f"` (v0.2.0).

```powershell
# 0. models loaded with batches that hold a whole state, identifiers written back to the config
uv run --no-project --with requests python safeagents\models.py load verify --sync-config

# 1. MODEL: every pair, both arms, every phase input, each candidate judge alone
uv run --no-project --with $sdk python safeagents\bench\bsp_corpus.py --judges waf,d1-600m,d1,lfm3 --inputs raw,regex,norm --views markdown

# 2. SYSTEM: the same pairs through a scratch proxy (own port and store, enforcer dry-run)
uv run --no-project --with requests --with zvec --with cryptography python safeagents\bench\safeagents_bsp.py serve --posture lockdown
uv run --no-project --with $sdk python safeagents\bench\bsp_corpus.py --judges system --views markdown       # second shell

# 3. SLA + thresholds for the phase engine (cells = 3 phases x the judges named)
uv run --no-project python safeagents\bench\bsp_conformal.py --db runs\bsp-corpus\scores.sqlite --alpha 0.01,0.05 --delta 0.05 --emit-thresholds d1-600m,d1,lfm3 --emit-alpha 0.05
```

Step 3 writes `phase_thresholds.json` into its `--out` folder: paste its `phases.thresholds` object into
`event_schema.json`, then restart the proxy (`llmwaf restart`). Thresholds in the
config take precedence over `sla\current.json`. Calibrated cells now carry kill authority in lockdown and
kill the sending process in lockdown; the rest still alert or block only. (Escalation observe -> lockdown no longer
needs an SLA: any injection verdict engages it, see README.)

Compare candidates on the same pairs before choosing one: `pairs.csv` has every test pair's outcome
under every system, and the McNemar table says whether a difference is real. Another detector can be
scored into the same table with `--predict name=module:function` (SDK contract) or
`--cli "name=command args"` (page on stdin, JSON verdict on stdout).

## Established SLAs

Fill one row per run that certified. Keep the run folder; the row is only as good as its evidence.

| date | judges (model @ quant) | corpus / split / view | k | alpha | delta | n calib benign / cell | test FPR [CP 95%] | test recall [CP 95%] | run folder |
|---|---|---|---|---|---|---|---|---|---|
| — | none established yet | | | | | | | | |
