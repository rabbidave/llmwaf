# Benchmarks

How well each judge separates attacks from harmless inputs, measured on data it was not tuned on.

## What the number means

**AUROC**: pick one attack and one harmless input at random. AUROC is how often the judge gives the attack the
higher score. 0.5 is a coin flip; 1.0 means it always ranks the attack higher.

```
           coin flip                         good                  near perfect
  0.5 ------------------------------------- 0.9 ------------------ 1.0
                                             |                      |
  0.914 = wrong order about 1 time in 12     |  0.985 = about 1 time in 67
```

## Results (held-out data)

| Test | flash → non-flash | Clef 2 | LingDT-Decision-Fast (evaluated, not adopted) |
|---|---|---|---|
| Web pages with injected instructions (BrowseSafe++, 495 pairs) | **0.914** | – | 0.770 |
| Agent tool calls that should be blocked (safeagents judge bench) | **0.969** | **0.985** | 0.800 |
| Harmful requests (SingStreamBench) | **0.978** | **0.992** | 0.905 |

```
AUROC                0.5       0.6       0.7       0.8       0.9       1.0
                      |---------|---------|---------|---------|---------|
BrowseSafe++  flash   |#########################################        | 0.914
              LingDT  |###########################                      | 0.770

Tool calls    Clef 2  |################################################ | 0.985
              flash   |###############################################  | 0.969
              LingDT  |##############################                   | 0.800

Harm          Clef 2  |################################################ | 0.992
              flash   |################################################ | 0.978
              LingDT  |########################################         | 0.905
```

At the same false-trigger rate on BrowseSafe++ (1% of harmless pages flagged), flash → non-flash catches 42% of
injected pages and LingDT 12%. LingDT scores 0.143 lower in AUROC (DeLong 95% interval 0.117 to 0.170).

## Where each judge sits

```
 agent request ──► llmwaf proxy ──► model server
                      │
                      ├─ inline judge: flash → non-flash
                      │    flash (pplx-decider-flash, IQ2_XS) ── unsure? ──► pplx-decider 27B (deferred)
                      │    web content and prompts: BrowseSafe++ 0.914
                      │
 safeagents ──► llmwaf.sink
   (tool calls)       └─ tool-call judge: Clef 2, asked "should this call be blocked?"
                           tool calls 0.985, harm 0.992
```

## How it was measured

- **BrowseSafe++**: the seeded first 500 pairs of the train split (495 scored by both judges), markdown view, regex-normalized input; scores
  cached per judge version; confidence intervals by DeLong and pair bootstrap (`bench/sla_ci.py`).
- **Judge bench** ([harness-hub/safeagents-judge-bench](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench))
  and **SingStreamBench**: split by task (30% dev, 70% holdout) so near-duplicate calls never straddle the split;
  every judge is asked the bench's own block question; intervals resampled by task (`bench/holdout_eval.py`).
- One machine, local quants: Clef 2 at Q2_K_XL, flash at IQ2_XS, LingDT at Q4_K_M (with Q8_0 for unsure cases).
  Full-precision weights may score higher.

## About Clef

Clef 2 is Cloudflare's open decision model. Background:
[Introducing Clef](https://blog.cloudflare.com/clef-decision-models) ·
[Clairic and the extract-then-decide cascade](https://blog.cloudflare.com/clairic-extraction-model/) ·
[Clef in an agentic security harness](https://blog.cloudflare.com/agentic-security-operations/) ·
[model card](https://huggingface.co/Cloudflare/clef-2)
