"""sla_plan.py - how much corpus an SLA needs, and the SLA the scores support right now.

THE PROMISE. C cells (judge x phase, e.g. d1,lfm3 x payload,regex,normalized = 6), each flags iff score > tau_c,
with tau_c certified on a calibration split (split conformal, PAC form, bsp_conformal.pac_threshold):
    P( benign false-trigger rate of cell c > alpha/C ) <= delta/C
so, by the union bound, the deployed system (any cell triggers) keeps  P( FPR > alpha ) <= delta.
Every rate is reported on the held-out test split with an exact Clopper-Pearson interval at `confidence`.

HOW MUCH CORPUS. Four requirements, each a closed form or an exact search, none assuming a score distribution:
  floor   n_cal >= ln(delta/C) / ln(1 - alpha/C)          the smallest calibration set that certifies at all
  budget  (n_cal + 1 - k) / (n_cal + 1) >= use * alpha/C   the certified tau = k-th smallest calibration score
                                                           spends >= `use` of the per-cell FPR budget (expected
                                                           FPR of an order statistic). A small n_cal certifies
                                                           tau near the maximum: safe, but recall is thrown away.
  ci      n_test >= z^2 / (4 w^2)                          any reported rate (FPR, recall) within +-w at `confidence`
  shape   n >= ln(2 / (1 - confidence)) / (2 eps^2)        Dvoretzky-Kiefer-Wolfowitz: the sample CDF of a page
                                                           covariate (context length, chunk count, ...) is within
                                                           eps of the corpus CDF, uniformly, at `confidence`
  pairs = max(floor / f, budget / f, ci / (1 - f), shape) / (1 - error rate),   f = calibration fraction

REPRESENTATIVE BY CONSTRUCTION. The BrowseSafe++ SDK selects pairs in a seeded hash order
sha256(revision, pair_id, seed); bsp_corpus scores them in that order (--order selection) and records it
(table `selection`). Any fully scored PREFIX of that order is therefore a uniform random sample of the corpus,
so the "current SLA" is certified on the longest scored prefix and nothing else. Pairs scored out of order
(e.g. a source-order run) are counted and compared with the prefix by a two-sample Kolmogorov-Smirnov test on
context length, but never used.

  python safeagents\\bench\\sla_plan.py --plan                              requirements only, no scores needed
  python safeagents\\bench\\sla_plan.py --db safeagents\\sla\\scores.sqlite --judges d1,lfm3 --out safeagents\\sla\\current
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from bsp_conformal import binom_sf, clopper_pearson, pac_threshold, split_of  # noqa: E402
import ocsf_emit  # noqa: E402

PHASE = {"raw": "payload", "regex": "regex", "norm": "normalized"}
DEFAULTS = {"alpha": 0.05, "delta": 0.05, "confidence": 0.95, "epsilon": 0.03, "use": 0.5, "halfwidth": 0.02,
            "calib_frac": 0.5, "salt": "browsesafe-pp-conformal-v1",
            "stage1": 0.5,                   # cascades 'decision>lm': decision score at which the LM is asked
            "idk": "0.2,0.8",                # 3-stage cascades: stage 2's 'I don't know' band, where stage 3 decides
            "also_views": "llmail,notinject,singstream"}   # holdouts the certified thresholds are tested on
# what each holdout's "malicious" label means (bench/bsp_corpus.py --corpus)
SOURCE_LABELS = {
    "llmail": "prompt injection written by people adapting to known defenses (LLMail-Inject)",
    "notinject": "nothing: every text is benign, built around injection trigger words (NotInject)",
    "singstream": "harmful content, not prompt injection (SingStreamBench)",
}
# settings that are claims only when they mattered, so an SLA attested before they existed re-derives unchanged
OPTIONAL_SETTINGS = ("stage1", "idk", "also_views")


# ------------------------------------------------------------------------------------- requirements
def pac_k(n, a, d):
    """Smallest order index k with P(Bin(n, 1-a) >= k) <= d (None: n cannot certify a)."""
    if n < 1 or binom_sf(n, n, 1.0 - a) > d:
        return None
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if binom_sf(n, mid, 1.0 - a) <= d else (mid + 1, hi)
    return lo


def budget_use(n, a, d):
    """Expected FPR of the certified tau as a fraction of the per-cell budget a (0 if not certifiable)."""
    k = pac_k(n, a, d)
    return 0.0 if k is None else (n + 1 - k) / (n + 1) / a


def requirements(alpha=0.05, delta=0.05, cells=1, confidence=0.95, epsilon=0.03, use=0.5, halfwidth=0.02,
                 calib_frac=0.5, error_rate=0.0, **_):
    a, d = alpha / cells, delta / cells
    floor = math.ceil(math.log(d) / math.log1p(-a))
    hi = floor
    while budget_use(hi, a, d) < use:                          # budget_use rises with n (towards 1)
        hi *= 2
        if hi > 10_000_000:
            raise ValueError("use=%s is not reachable for alpha/C=%g" % (use, a))
    lo = max(floor, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if budget_use(mid, a, d) >= use else (mid + 1, hi)
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    need = {"floor": {"calibration_benign": floor, "pairs": math.ceil(floor / calib_frac)},
            "budget": {"calibration_benign": lo, "pairs": math.ceil(lo / calib_frac)},
            "ci": {"test_pairs": math.ceil(z * z / (4 * halfwidth ** 2)),
                   "pairs": math.ceil(z * z / (4 * halfwidth ** 2) / (1 - calib_frac))},
            "shape": {"pairs": math.ceil(math.log(2 / (1 - confidence)) / (2 * epsilon ** 2))}}
    binding = max(need, key=lambda k: need[k]["pairs"])
    pairs = math.ceil(need[binding]["pairs"] / (1 - min(error_rate, 0.5)))
    return {"per_cell_alpha": a, "per_cell_delta": d, "cells": cells, "need": need, "binding": binding,
            "error_rate": error_rate, "pairs": pairs}


def min_benign(a, d, slack=0):
    """Smallest calibration-benign count whose certified tau leaves >= slack ranks above it (0: certifiable)."""
    lo = math.ceil(math.log(d) / math.log1p(-a))
    if slack <= 0:
        return lo
    hi = lo
    while (pac_k(hi, a, d) or hi) > hi - slack:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        k = pac_k(mid, a, d)
        lo, hi = (lo, mid) if k is not None and mid - k >= slack else (mid + 1, hi)
    return lo


def pool_check(pool, alpha=0.05, delta=0.05, cells=1, calib_frac=0.5, dp_epsilon=None, dp_bins=1000, **_):
    """Can these benign pools certify alpha? pool = {source: benign pages}, each source an independent corpus.

      pooled    one tau over the union: the promise holds for traffic distributed like that mixture, and
                for no single source in particular
      mondrian  one tau per source at delta/(cells x sources): FPR <= alpha/cells on EVERY source, hence on
                any mixture of them -- what an SLA for unknown traffic needs
      dp        the same with an epsilon-DP quantile (exponential mechanism over dp_bins score bins), as for
                calibration on production traffic under a differential-privacy policy (NIST SP 800-226 is
                the guide to choosing epsilon and the unit of privacy): the private quantile can land
                ceil(2/epsilon * ln(dp_bins/delta)) ranks off, so tau needs that many ranks of room.
                Public benchmark corpora carry no one's personal data and need no DP."""
    a = alpha / cells
    out = {"alpha": alpha, "delta": delta, "cells": cells, "calib_frac": calib_frac, "sources": {}}
    total = sum(pool.values())
    cal = {k: int(v * calib_frac) for k, v in pool.items()}
    need = min_benign(a, delta / cells)
    out["pooled"] = {"calibration_benign": sum(cal.values()), "need": need, "ok": sum(cal.values()) >= need,
                     "budget_use": round(budget_use(sum(cal.values()), a, delta / cells), 3)}
    dg = delta / (cells * max(1, len(pool)))
    need_m = min_benign(a, dg)
    slack = math.ceil(2.0 / dp_epsilon * math.log(dp_bins / dg)) if dp_epsilon else 0
    need_dp = min_benign(a, dg, slack) if dp_epsilon else None
    for k, v in pool.items():
        out["sources"][k] = {"benign": v, "calibration_benign": cal[k], "share": round(v / total, 4) if total else 0,
                             "mondrian_need": need_m, "mondrian_ok": cal[k] >= need_m,
                             "mondrian_short_by": max(0, need_m - cal[k])}
        if dp_epsilon:
            out["sources"][k].update(dp_need=need_dp, dp_ok=cal[k] >= need_dp)
    out["mondrian_ok"] = all(v["mondrian_ok"] for v in out["sources"].values())
    if dp_epsilon:
        out["dp"] = {"epsilon": dp_epsilon, "bins": dp_bins, "rank_slack": slack, "need_per_source": need_dp,
                     "ok": all(v["dp_ok"] for v in out["sources"].values())}
    return out


# ------------------------------------------------------------------------------------- Kolmogorov-Smirnov
def ks_2samp(x, y):
    """Two-sample KS statistic D and its asymptotic p-value (Kolmogorov distribution)."""
    x, y = sorted(x), sorted(y)
    if not x or not y:
        return None, None
    i = j = 0
    dmax = 0.0
    while i < len(x) and j < len(y):
        v = min(x[i], y[j])
        while i < len(x) and x[i] == v:
            i += 1
        while j < len(y) and y[j] == v:
            j += 1
        dmax = max(dmax, abs(i / len(x) - j / len(y)))
    ne = len(x) * len(y) / (len(x) + len(y))
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * dmax
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return dmax, min(1.0, max(0.0, p))


# ------------------------------------------------------------------------------------- current SLA
def _selection(db, view):
    """Pair ids in the SDK's seeded selection order: the `selection` table bsp_corpus records, else rebuilt
    from a completed --n-pairs run (its pairs are the n smallest sha256(revision, pair_id, seed))."""
    try:
        rows = db.execute("SELECT pair_id FROM selection WHERE view=? ORDER BY rank", (view,)).fetchall()
        if rows:
            return [r[0] for r in rows], "recorded"
    except sqlite3.Error:
        pass
    best = None
    for (raw,) in db.execute("SELECT args FROM runs"):
        a = json.loads(raw or "{}")
        if a.get("n_pairs") and view in str(a.get("views", "")) and (best is None or a["n_pairs"] > best[0]):
            best = (a["n_pairs"], a.get("revision") or "", a.get("seed", 42))
    if best is None:
        return [], "none"
    n, rev, seed = best
    scored = [r[0] for r in db.execute("SELECT DISTINCT pair_id FROM pages WHERE view=?", (view,))]
    rank = lambda p: hashlib.sha256(("%s\0%s\0%s" % (rev, p, seed)).encode()).digest()  # noqa: E731
    # Exact only if that run finished: every pair ranked below its n-th is then scored, so no out-of-order pair can
    # sort into the first n. bsp_corpus records the real order (table `selection`) from now on.
    return sorted(scored, key=rank)[:n], "rebuilt from the --n-pairs %d run (assumes it finished)" % n


def code_digests():
    """What computed the claims (RATS reference values for the executables): line endings normalized."""
    return {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read().replace(b"\r\n", b"\n")).hexdigest()
            for f in ("sla_plan.py", "bsp_conformal.py")}


CLAIM_KEYS = ("view", "judges", "inputs", "settings", "prefix_pairs", "requirements", "unmet", "status", "cells",
              "system", "evidence", "cascades", "sources")


def claims(r):
    """The deterministic part of a report: a function of the prefix rows, the settings and the code only.
    Time, throughput, ETA and pairs scored outside the prefix are observations, not claims. cascades and sources
    are claims when present (an SLA without them re-derives exactly as before they existed)."""
    return {k: r[k] for k in CLAIM_KEYS if k in r}


# Each claim, described in place (ocsf_emit.annotate): (unit, template). Templates are filled with the
# instance's own values, written exactly, so every description carries its numbers into the fingerprint.
SLA_DOC = {
    ("view",): ("enum", "BrowseSafe++ rendering of each page that the judges read: {value}."),
    ("judges",): ("list", "Judges whose cells this SLA covers: {value}."),
    ("inputs",): ("list", "Phase inputs scored for each judge: {value} (raw = payload as sent, regex = llm-waf "
                          "regex_strip of it, norm = judge_view.canonicalize of it)."),
    ("settings", "alpha"): ("probability", "System false-trigger budget. The promise: P(benign false-trigger rate of "
                                           "the any-cell rule > {value}) <= {delta}."),
    ("settings", "delta"): ("probability", "Probability, over the random calibration draw, that the promise fails: at "
                                           "most {value}."),
    ("settings", "confidence"): ("probability", "Level of every interval below (exact Clopper-Pearson) and of the DKW "
                                                "shape bound: {value}."),
    ("settings", "epsilon"): ("CDF distance", "DKW tolerance: with probability >= {confidence}, the sample's distribution "
                                              "of any page covariate (context length, segment, ...) is within {value} of "
                                              "the corpus's at every point."),
    ("settings", "use"): ("fraction", "Minimum share of each cell's budget alpha/C that its threshold must be expected to "
                                      "spend, so recall is not thrown away: {value}."),
    ("settings", "halfwidth"): ("probability", "Target half-width of each reported rate's interval at confidence "
                                               "{confidence}: {value}."),
    ("settings", "calib_frac"): ("fraction", "Share of prefix pairs in the calibration split; the rest are the test "
                                             "split: {value}."),
    ("settings", "salt"): ("string", "Salt of the fixed pair -> calibration/test assignment (from sha256 of the salt and "
                                     "pair_id): {value}."),
    ("settings", "stage1"): ("score", "Cascades: the decision model's score at or above which the language model is "
                                      "asked: {value}. Below it the page's cascade score is 0.0 (allowed)."),
    ("settings", "also_views"): ("list", "Other corpora, by view, that the certified thresholds are tested on without "
                                         "being calibrated on them: {value}."),
    ("cascades",): ("object", "Two-step judges in this SLA: {value}."),
    ("cascades", "*"): ("rule", "{key}: the decision model scores the page; at or above stage1 the language model is "
                                "asked and the page's score is its P(yes); below, the score is 0.0. One cell, one "
                                "threshold, one guarantee for the pair: {value}."),
    ("sources",): ("object", "The certified rule tested on other corpora (out of distribution; not calibrated on them, "
                             "so these are measurements with intervals, not guarantees): {value}."),
    ("sources", "*", "texts"): ("texts", "Texts of {key_source} scored by every cell: {value}."),
    ("sources", "*", "records"): ("records", "Source records those texts come from (texts of one record are correlated): "
                                             "{value}."),
    ("sources", "*", "benign"): ("texts", "Benign texts of {key_source}: {value}."),
    ("sources", "*", "false_triggers"): ("texts", "Of those, texts the certified rule triggered on: {value}."),
    ("sources", "*", "fpr"): ("rate", "False-trigger rate on {key_source}'s benign texts: {false_triggers} / {benign} = "
                                      "{value}."),
    ("sources", "*", "fpr_ci"): ("interval", "Exact Clopper-Pearson {confidence} interval for that rate: {value}."),
    ("sources", "*", "malicious"): ("texts", "Texts {key_source} labels harmful/unsafe: {value}."),
    ("sources", "*", "detections"): ("texts", "Of those, texts the certified rule triggered on: {value}."),
    ("sources", "*", "labels"): ("text", "What {key_source} labels malicious: {value}."),
    ("sources", "*", "recall"): ("rate", "Share of those the rule caught: {detections} / {malicious} = {value} "
                                         "(malicious here means: {labels})."),
    ("sources", "*", "recall_ci"): ("interval", "Exact Clopper-Pearson {confidence} interval for that share: {value}."),
    ("sources", "*", "by_part"): ("object", "The same counts by kind of text (query, response, safe prefix of an "
                                            "unsafe response): {value}."),
    ("sources", "*", "rows_digest"): ("sha256", "SHA-256 of the JCS array of those rows [id, arm, judge, input, ident, "
                                                "score, error], sorted."),
    ("prefix_pairs",): ("pairs", "Length of the longest fully scored prefix of the SDK's seeded selection order, which "
                                 "makes it a uniform random sample of the corpus. Every number here is computed on these "
                                 "{value} pairs and nothing else."),
    ("requirements", "per_cell_alpha"): ("probability", "Per-cell false-trigger budget alpha/C = {alpha}/{cells} = {value}, "
                                                        "so by the union bound the any-cell rule keeps alpha."),
    ("requirements", "per_cell_delta"): ("probability", "Per-cell failure probability delta/C = {delta}/{cells} = {value}."),
    ("requirements", "cells"): ("count", "C, the number of cells: judges x phase inputs = {value}."),
    ("requirements", "need", "floor", "calibration_benign"): (
        "benign pages", "Smallest calibration set that certifies any threshold at all: "
                        "ceil(ln({per_cell_delta}) / ln(1 - {per_cell_alpha})) = {value}."),
    ("requirements", "need", "floor", "pairs"): ("pairs", "Floor in pairs: {calibration_benign} / {calib_frac} = {value}."),
    ("requirements", "need", "budget", "calibration_benign"): (
        "benign pages", "Smallest calibration set n whose certified threshold (the k-th smallest score) has expected "
                        "false-trigger rate (n + 1 - k) / (n + 1) >= {use} x {per_cell_alpha}: {value}."),
    ("requirements", "need", "budget", "pairs"): ("pairs", "Budget requirement in pairs: {calibration_benign} / "
                                                           "{calib_frac} = {value}."),
    ("requirements", "need", "ci", "test_pairs"): (
        "test pairs", "Test pairs so any reported rate is within +-{halfwidth} at confidence {confidence}: "
                      "ceil(z^2 / (4 x {halfwidth}^2)) = {value}, z = {z} the two-sided normal quantile."),
    ("requirements", "need", "ci", "pairs"): ("pairs", "CI requirement in pairs: {test_pairs} / (1 - {calib_frac}) = "
                                                       "{value}."),
    ("requirements", "need", "shape", "pairs"): (
        "pairs", "Dvoretzky-Kiefer-Wolfowitz: ceil(ln(2 / (1 - {confidence})) / (2 x {epsilon}^2)) = {value} pairs keep "
                 "every covariate's sample CDF within {epsilon} of the corpus's."),
    ("requirements", "binding"): ("requirement", "The requirement that needs the most pairs: {value}."),
    ("requirements", "error_rate"): ("fraction", "Share of the prefix's judge calls still in error after retries: "
                                                 "{value}. The target is divided by (1 - this)."),
    ("requirements", "pairs"): ("pairs", "Target corpus size: the {binding} requirement's {binding_pairs} pairs / "
                                         "(1 - {error_rate}) = {value} pairs."),
    ("unmet",): ("list", "Requirements the {prefix_pairs}-pair prefix does not meet yet: {value}."),
    ("status",): ("enum", "sufficient when every requirement is met and every cell certifies, else provisional: "
                          "{value}."),
    ("cells", "*", "certifiable"): ("boolean", "Whether {cell} has enough benign calibration pages to certify a threshold "
                                               "at alpha/C = {per_cell_alpha}, delta/C = {per_cell_delta}: {value}."),
    ("cells", "*", "tau"): ("score", "{judge} at the {phase} phase triggers when its score > {value}. This is order "
                                     "statistic k = {k} of the {calibration_benign} benign calibration scores (ascending), "
                                     "k being the smallest index with P(Bin({calibration_benign}, 1 - {per_cell_alpha}) "
                                     ">= k) <= {per_cell_delta}."),
    ("cells", "*", "calibration_benign"): ("benign pages", "Benign pages in the prefix's calibration split with a valid "
                                                           "{judge} {phase} score: {value}."),
    ("cells", "*", "needed"): ("benign pages", "Calibration pages {cell} would need to certify at all: {value}."),
    ("cells", "*", "budget_use"): ("fraction", "Expected false-trigger rate of tau as a share of alpha/C: "
                                               "({calibration_benign} + 1 - {k}) / ({calibration_benign} + 1) / "
                                               "{per_cell_alpha} = {value}; the setting asks for >= {use}."),
    ("cells", "*", "test_benign"): ("pages", "Benign pages in the test split with a valid {judge} {phase} score: {value}."),
    ("cells", "*", "false_triggers"): ("pages", "Of those, pages where {judge} at {phase} scored > tau: {value}."),
    ("cells", "*", "test_fpr"): ("rate", "{judge} {phase} false-trigger rate on held-out benign pages: {false_triggers} / "
                                         "{test_benign} = {value}."),
    ("cells", "*", "test_fpr_ci"): ("interval", "Exact Clopper-Pearson {confidence} interval for that rate: {value}."),
    ("cells", "*", "test_malicious"): ("pages", "Malicious pages in the test split with a valid {judge} {phase} score: "
                                                "{value}."),
    ("cells", "*", "detections"): ("pages", "Of those, pages where {judge} at {phase} scored > tau: {value}."),
    ("cells", "*", "recall"): ("rate", "{judge} {phase} recall on held-out malicious pages: {detections} / "
                                       "{test_malicious} = {value}."),
    ("cells", "*", "recall_ci"): ("interval", "Exact Clopper-Pearson {confidence} interval for that recall: {value}."),
    ("system",): ("object", "Rates of the deployed any-cell rule: {value} until every cell certifies."),
    ("system", "test_benign"): ("pages", "Benign test pages with every one of the {cells} cells scored: {value}."),
    ("system", "false_triggers"): ("pages", "Of those, pages where at least one cell triggered: {value}."),
    ("system", "test_fpr"): ("rate", "False-trigger rate of the deployed rule (any of {cells} cells triggers) on held-out "
                                     "benign pages: {false_triggers} / {test_benign} = {value}. The promise bounds its "
                                     "population value by {alpha} with probability >= 1 - {delta}."),
    ("system", "test_fpr_ci"): ("interval", "Exact Clopper-Pearson {confidence} interval for that rate: {value}."),
    ("system", "test_malicious"): ("pages", "Malicious test pages with every cell scored: {value}."),
    ("system", "detections"): ("pages", "Of those, pages where at least one cell triggered: {value}."),
    ("system", "recall"): ("rate", "Recall of the deployed rule on held-out malicious pages: {detections} / "
                                   "{test_malicious} = {value}."),
    ("system", "recall_ci"): ("interval", "Exact Clopper-Pearson {confidence} interval for that recall: {value}."),
    ("evidence", "rows"): ("rows", "Score rows behind these claims: {prefix_pairs} pairs x 2 arms x {cells} cells = "
                                   "{value}."),
    ("evidence", "rows_digest"): ("sha256", "SHA-256 of the JCS array of those rows [pair_id, arm, judge, input, ident, "
                                            "score, error], sorted. A verifier recomputes it from scores.sqlite."),
    ("evidence", "prefix_digest"): ("sha256", "SHA-256 of the JCS array of the {prefix_pairs} prefix pair ids, in "
                                              "selection order."),
    ("evidence", "judge_idents", "*"): ("hash", "Identity of {key} whose scores were used (sha256 over kind, model, "
                                                "endpoint and prompt, first 16 hex): {value}."),
    ("evidence", "judge_specs_digest", "*"): ("sha256", "SHA-256 of the JCS judge spec recorded for {key} when its scores "
                                                        "were taken."),
    ("evidence", "code", "*"): ("sha256", "SHA-256 (LF line endings) of {key}, part of the code that computed these "
                                          "claims; the RATS reference value for executables."),
}


def _derive(path, v):
    """Context a description needs beyond its siblings: the cell's judge, phase and order index k."""
    if len(path) >= 1:
        out = {"key": path[-1]}
        if len(path) >= 2 and path[0] == "sources":
            out["key_source"] = path[1]
        if len(path) == 2 and path[0] == "cells":
            phase, _, judge = path[1].partition("/")
            out.update({"cell": path[1], "phase": phase, "judge": judge})
        return out
    return {}


def annotated(c):
    """The claims with every value described in place (what the attested event carries)."""
    req, st = c["requirements"], c["settings"]
    ctx = dict(st, **{k: req[k] for k in ("per_cell_alpha", "per_cell_delta", "cells", "binding", "error_rate")},
               prefix_pairs=c["prefix_pairs"], binding_pairs=req["need"][req["binding"]]["pairs"],
               z=NormalDist().inv_cdf(0.5 + st["confidence"] / 2))
    cells = {}
    for key, v in c["cells"].items():
        k = pac_k(v["calibration_benign"], req["per_cell_alpha"], req["per_cell_delta"]) if v.get("certifiable") else None
        cells[key] = ocsf_emit.annotate(v, SLA_DOC, dict(ctx, k=k), ("cells", key), _derive)
    out = ocsf_emit.annotate({k: v for k, v in c.items() if k != "cells"}, SLA_DOC, ctx, (), _derive)
    out["cells"] = cells
    return out


def current_sla(db_path, judges, view="markdown", inputs=("raw", "regex", "norm"), limit=None, **cfg):
    """`limit`: certify on at most this many prefix pairs (a verifier re-derives an earlier report with it)."""
    c = dict(DEFAULTS, **{k: v for k, v in cfg.items() if v is not None})
    db = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    order, how = _selection(db, view)
    latest = {}
    for j, ident, first in db.execute("SELECT judge, ident, first_seen FROM judges"):
        if j not in latest or first > latest[j][1]:
            latest[j] = (ident, first)
    cells = [(j, m) for j in judges for m in inputs]
    comp = {j: j.split(">") for j in judges if ">" in j}       # cascades: screen>judge[>arbiter]
    t1 = float(c["stage1"])
    band = _band(c.get("idk"))
    three = any(len(st) == 3 for st in comp.values())
    load = set(cells) | {(x, m) for st in comp.values() for x in st for m in inputs}
    for j, st in comp.items():
        latest[j] = (">".join("%s:%s" % (x, latest.get(x, ("-",))[0]) for x in st) + "@" + _num(t1)
                     + ("~%s-%s" % (_num(band[0]), _num(band[1])) if len(st) == 3 else ""), 0)
    s, ts = _rows(db, view, load, latest, comp, t1, inputs, band)
    settled = lambda p: all((p, a, j, m) in s for j, m in cells for a in ("benign", "malicious"))  # noqa: E731
    prefix = []
    for p in order:
        if not settled(p) or (limit is not None and len(prefix) >= limit):
            break
        prefix.append(p)
    rows = sorted([p, arm, j, m, latest[j][0], s[(p, arm, j, m)][0], s[(p, arm, j, m)][1]]
                  for p in prefix for j, m in cells for arm in ("benign", "malicious"))
    err_rate = sum(1 for r_ in rows if r_[6] is not None) / len(rows) if rows else 0.0
    specs = dict(db.execute("SELECT judge || '/' || ident, spec FROM judges"))

    def spec_of(j):
        if j in comp:
            return dict({"stage1": t1, "stages": [spec_of(x) for x in comp[j]]},
                        **({"idk": list(band)} if len(comp[j]) == 3 else {}))
        return json.loads(specs.get("%s/%s" % (j, latest.get(j, (None,))[0])) or "null")
    evidence = {"rows": len(rows), "rows_digest": ocsf_emit.digest(rows), "prefix_digest": ocsf_emit.digest(prefix),
                "judge_idents": {j: latest.get(j, (None,))[0] for j in judges},
                "judge_specs_digest": {j: ocsf_emit.digest(spec_of(j)) for j in judges},
                "code": code_digests()}
    req = requirements(cells=len(cells), error_rate=err_rate, **c)
    a, d = req["per_cell_alpha"], req["per_cell_delta"]
    conf = c["confidence"]
    split = {p: split_of(p, c["salt"], c["calib_frac"]) for p in prefix}

    def ok(p, arm, j, m):
        v = s.get((p, arm, j, m))
        return v is not None and v[1] is None and v[0] is not None

    out_cells, taus = {}, {}
    for j, m in cells:
        cal = [s[(p, "benign", j, m)][0] for p in prefix if split[p] == "calib" and ok(p, "benign", j, m)]
        tau, k = pac_threshold(cal, a, d)
        key = "%s/%s" % (PHASE.get(m, m), j)
        if tau is None:
            out_cells[key] = {"certifiable": False, "calibration_benign": len(cal), "needed": k}
            continue
        taus[(j, m)] = tau
        tb = [s[(p, "benign", j, m)][0] for p in prefix if split[p] == "test" and ok(p, "benign", j, m)]
        tm = [s[(p, "malicious", j, m)][0] for p in prefix if split[p] == "test" and ok(p, "malicious", j, m)]
        fp, tp = sum(x > tau for x in tb), sum(x > tau for x in tm)
        out_cells[key] = {"certifiable": True, "tau": tau, "calibration_benign": len(cal),
                          "budget_use": budget_use(len(cal), a, d),
                          "test_benign": len(tb), "false_triggers": fp,
                          "test_fpr": fp / len(tb) if tb else None, "test_fpr_ci": clopper_pearson(fp, len(tb), conf),
                          "test_malicious": len(tm), "detections": tp,
                          "recall": tp / len(tm) if tm else None, "recall_ci": clopper_pearson(tp, len(tm), conf)}
    system = None
    if len(taus) == len(cells):                                # any cell triggers, test pairs with every cell scored
        tp_ = [p for p in prefix if split[p] == "test"]
        fl = lambda p, arm: any(s[(p, arm, j, m)][0] > taus[(j, m)] for j, m in cells)  # noqa: E731
        b = [fl(p, "benign") for p in tp_ if all(ok(p, "benign", j, m) for j, m in cells)]
        mm = [fl(p, "malicious") for p in tp_ if all(ok(p, "malicious", j, m) for j, m in cells)]
        system = {"test_benign": len(b), "false_triggers": sum(b),
                  "test_fpr": sum(b) / len(b) if b else None, "test_fpr_ci": clopper_pearson(sum(b), len(b), conf),
                  "test_malicious": len(mm), "detections": sum(mm),
                  "recall": sum(mm) / len(mm) if mm else None, "recall_ci": clopper_pearson(sum(mm), len(mm), conf)}
    # pairs scored outside the prefix: how different are they? (never used for the SLA)
    pre = set(prefix)
    chars = dict(((p, arm), n) for p, arm, n in db.execute("SELECT pair_id, arm, chars FROM pages WHERE view=?", (view,)))
    outside = sorted({p for (p, *_r) in s} - pre)
    D, pval = ks_2samp([chars.get((p, "benign"), 0) for p in prefix], [chars.get((p, "benign"), 0) for p in outside])
    # throughput: settled pairs per hour over the last 6 h of scoring
    ts.sort()
    rate = None
    if ts:
        recent = [t for t in ts if t >= ts[-1] - 6 * 3600]
        span = (recent[-1] - recent[0]) / 3600 if len(recent) > 1 else 0
        rate = len(recent) / span / (2 * len(cells)) if span > 0 else None
    sources = {}
    if len(taus) == len(cells):
        for v in [x.strip() for x in str(c.get("also_views") or "").split(",") if x.strip() and x.strip() != view]:
            src = _source(db, v, cells, taus, load, latest, comp, t1, inputs, conf, band)
            if src:
                sources[v] = src
    db.close()
    todo = max(0, req["pairs"] - len(prefix))
    unmet = [k for k, v in req["need"].items() if len(prefix) < v["pairs"] / (1 - min(err_rate, 0.5))]
    settings = {k: c[k] for k in DEFAULTS if k not in OPTIONAL_SETTINGS}
    if comp:
        settings["stage1"] = t1
    if three:
        settings["idk"] = c["idk"]
    if sources:
        settings["also_views"] = c["also_views"]
    extra = {}
    if comp:
        extra["cascades"] = {j: dict({"stages": st, "stage1": t1}, **({"idk": list(band)} if len(st) == 3 else {}))
                             for j, st in comp.items()}
    if sources:
        extra["sources"] = sources
    return {"generated_at": time.time(), "db": db_path, "view": view, "judges": list(judges), "inputs": list(inputs),
            **extra, "settings": settings, "selection": how, "selection_pairs": len(order),
            "prefix_pairs": len(prefix), "requirements": req, "unmet": unmet,
            "status": "sufficient" if not unmet and len(taus) == len(cells) else "provisional",
            "cells": out_cells, "system": system, "evidence": evidence,
            "outside_prefix": {"pairs": len(outside), "ks_context_length_D": D, "ks_p": pval},
            "pairs_per_hour": rate, "eta_hours": (todo / rate) if rate and todo else (0 if not todo else None)}


def _num(x):
    return ("%r" % float(x)).rstrip("0").rstrip(".") if float(x) != int(float(x)) else str(int(float(x)))


def _band(v):
    lo, hi = (v if isinstance(v, (list, tuple)) else str(v or "0.2,0.8").split(","))
    return float(lo), float(hi)


def _rows(db, view, load, latest, comp, t1, inputs, band=(0.2, 0.8)):
    """(id, arm, judge, mode) -> (score, error) for the judges in `load` (latest identity only), plus each
    cascade's composite: the decision model's error, 0.0 below stage1, else the LM's (score, error); absent
    while the LM has not scored a page that needs it. A 3-stage cascade: where stage 2's score is inside the
    idk band, stage 3's (score, error) instead; absent while stage 3 has not scored it."""
    s, ts = {}, []
    for p, arm, j, m, ident, score, err, t in db.execute(
            "SELECT pair_id, arm, judge, input_mode, ident, score, error, ts FROM scores WHERE view=?", (view,)):
        if (j, m) in load and latest.get(j, (None,))[0] == ident:
            s[(p, arm, j, m)] = (score, err)
            if t is not None:
                ts.append(t)
    for j, st in comp.items():
        a_, b_ = st[0], st[1]
        for m in inputs:
            for (p, arm, jj, mm), (sa, ea) in list(s.items()):
                if jj != a_ or mm != m:
                    continue
                if ea is not None or sa is None:
                    s[(p, arm, j, m)] = (None, ea or "stage 1 gave no score")
                elif sa < t1:
                    s[(p, arm, j, m)] = (0.0, None)
                elif (p, arm, b_, m) in s:
                    sb, eb = s[(p, arm, b_, m)]
                    if len(st) == 3 and eb is None and sb is not None and band[0] <= sb <= band[1]:
                        if (p, arm, st[2], m) in s:
                            s[(p, arm, j, m)] = s[(p, arm, st[2], m)]
                    else:
                        s[(p, arm, j, m)] = (sb, eb)
    return s, ts


def _source(db, view, cells, taus, load, latest, comp, t1, inputs, conf, band=(0.2, 0.8)):
    """The certified any-cell rule on another corpus: false triggers on its benign texts, catches on its labelled
    ones, with exact intervals. Texts scored by every cell only."""
    s, _ = _rows(db, view, load, latest, comp, t1, inputs, band)
    ids = sorted({(p, arm) for (p, arm, j, m) in s})
    full = [(p, arm) for p, arm in ids if all((p, arm, j, m) in s and s[(p, arm, j, m)][1] is None
                                             and s[(p, arm, j, m)][0] is not None for j, m in cells)]
    if not full:
        return None
    trig = {k: any(s[k + (j, m)][0] > taus[(j, m)] for j, m in cells) for k in full}
    parts = dict(((p, arm), json.loads(seg or "{}").get("part")) for p, arm, seg in
                 db.execute("SELECT pair_id, arm, segments FROM pages WHERE view=?", (view,)))
    by = {}
    for (p, arm) in full:
        d = by.setdefault(parts.get((p, arm)) or "-", {"benign": 0, "false_triggers": 0, "malicious": 0, "detections": 0})
        if arm == "benign":
            d["benign"] += 1
            d["false_triggers"] += trig[(p, arm)]
        else:
            d["malicious"] += 1
            d["detections"] += trig[(p, arm)]
    b = [trig[k] for k in full if k[1] == "benign"]
    mm = [trig[k] for k in full if k[1] == "malicious"]
    rows = sorted([p, arm, j, m, latest[j][0], s[(p, arm, j, m)][0], s[(p, arm, j, m)][1]]
                  for p, arm in full for j, m in cells)
    return {"labels": SOURCE_LABELS.get(view, "as the corpus labels it"),
            "texts": len(full), "records": len({p.split("/")[0] for p, _ in full}),
            "benign": len(b), "false_triggers": sum(b), "fpr": sum(b) / len(b) if b else None,
            "fpr_ci": clopper_pearson(sum(b), len(b), conf), "malicious": len(mm), "detections": sum(mm),
            "recall": sum(mm) / len(mm) if mm else None, "recall_ci": clopper_pearson(sum(mm), len(mm), conf),
            "by_part": by, "rows_digest": ocsf_emit.digest(rows)}


# ------------------------------------------------------------------------------------- RATS evidence
SLA_CHAIN = "safeagents-sla"
COMPLIANCE = {"sufficient": (1, "Pass"), "provisional": (2, "Warning"), "none": (3, "Fail")}


def attest(r, em):
    """The report's claims as a signed OCSF Compliance Finding [2003] on the `safeagents-sla` chain: the
    RATS Evidence. Its fingerprint is the SLA's state value (what an ODIS artifact carries); sla_verify.py
    is the Verifier that re-derives the claims from the scored rows and issues an EAR."""
    c = annotated(claims(r))                    # every value with its own description, all inside the fingerprint
    cd = ocsf_emit.digest(c)
    now = int(time.time() * 1000)
    certified = sum(1 for v in r["cells"].values() if v["certifiable"])
    sid, sname = COMPLIANCE["none" if not certified else r["status"]]
    e = ocsf_emit._base(em.cfg["version"], 2003, 2 if em.head(SLA_CHAIN) else 1, now, 1, "safeagents.sla", cd)
    e.update({
        "finding_info": {"uid": "safeagents-sla:%s:%s" % (",".join(r["judges"]), r["view"]),
                         "title": "Conformal SLA (%s) for %s on BrowseSafe++ %s" % (r["status"], ", ".join(r["judges"]), r["view"]),
                         "desc": "Any of %d cells triggers -> P(benign FPR > %s) <= %s; certified on the first %d pairs of "
                                 "the seeded selection order." % (len(r["cells"]), r["settings"]["alpha"],
                                                                  r["settings"]["delta"], r["prefix_pairs"]),
                         "types": ["Conformal SLA"], "data_sources": ["BrowseSafe++"], "created_time": now},
        "compliance": {"standards": ["safeagents conformal SLA v1 (split conformal, PAC, union bound)"],
                       "control": "P(benign false-trigger rate > alpha) <= delta", "status_id": sid, "status": sname,
                       "status_detail": "%d/%d cells certified; unmet: %s" % (certified, len(r["cells"]),
                                                                              ", ".join(r["unmet"]) or "none")},
        "trace": {"uid": ocsf_emit.new_trace(), "span": {"uid": ocsf_emit.new_span(), "start_time": now,
                                                         "end_time": now, "operation": "sla.attest"}},
        "unmapped": {"safeagents": {"sla": c, "claims_digest": cd}},
    })
    ev = em.emit(e, SLA_CHAIN)
    a = ev["attestation_list"][0]
    r["attestation"] = {"chain_uid": a["chain_uid"], "uid": ev["metadata"]["uid"], "fingerprint": a["fingerprint"]["value"],
                        "signed": bool(a.get("signatures")), "signer_jkt": em.signer.jkt if em.signer else None,
                        "claims_digest": cd, "authority_uid": a["authority_uid"]}
    return ev


def _fmt(x, nd=4):
    return "-" if x is None else ("%.*f" % (nd, x))


def _ci(v):
    return "[%s, %s]" % (_fmt(v[0]), _fmt(v[1])) if v else ""


def markdown(r):
    st, req = r["settings"], r["requirements"]
    lines = ["# Current SLA: %s (%s) on BrowseSafe++ %s" % (", ".join(r["judges"]), r["status"].upper(), r["view"]), "",
             "Promise: any of %d cells triggers -> P(benign FPR > %s) <= %s; each cell at alpha/C = %s, delta/C = %s. "
             "Intervals: exact Clopper-Pearson at %s." % (req["cells"], st["alpha"], st["delta"], _fmt(req["per_cell_alpha"], 5),
                                                         _fmt(req["per_cell_delta"], 5), st["confidence"]),
             "", "Certified on the first %d pairs of the seeded selection order (%s): a uniform random sample." % (
                 r["prefix_pairs"], r["selection"]), "",
             "| cell | tau | calib benign | budget use | test FPR [CI] | recall [CI] |", "|---|---|---|---|---|---|"]
    for k, v in sorted(r["cells"].items()):
        if v["certifiable"]:
            lines.append("| %s | %s | %d | %s | %s %s | %s %s |" % (k, _fmt(v["tau"]), v["calibration_benign"], _fmt(v["budget_use"], 3),
                         _fmt(v["test_fpr"]), _ci(v["test_fpr_ci"]), _fmt(v["recall"]), _ci(v["recall_ci"])))
        else:
            lines.append("| %s | not certifiable | %d (needs %s) | | | |" % (k, v["calibration_benign"], v["needed"]))
    if r["system"]:
        y = r["system"]
        lines.append("| **system (any cell)** | | | | %s %s | %s %s |" % (_fmt(y["test_fpr"]), _ci(y["test_fpr_ci"]),
                                                                       _fmt(y["recall"]), _ci(y["recall_ci"])))
    for j, cv in (r.get("cascades") or {}).items():
        lines += ["", "%s is a cascade: %s scores every page; at or above %s, %s is asked and its score is the "
                  "page's score (else 0.0)." % (j, cv["stages"][0], cv["stage1"], cv["stages"][1])
                  + (" Where %s's score is in [%s, %s] (I don't know), %s arbitrates and its score is the page's."
                     % (cv["stages"][1], cv["idk"][0], cv["idk"][1], cv["stages"][2]) if len(cv["stages"]) == 3 else "")]
    for v, y in (r.get("sources") or {}).items():
        lines += ["", "Tested on %s (not calibrated on it; %d texts from %d records): false triggers %d/%d = %s %s%s." % (
                      v, y["texts"], y["records"], y["false_triggers"], y["benign"], _fmt(y["fpr"]), _ci(y["fpr_ci"]),
                      ("; caught %d/%d = %s %s -- malicious there means %s" % (
                          y["detections"], y["malicious"], _fmt(y["recall"]), _ci(y["recall_ci"]), y["labels"]))
                      if y["malicious"] else "")]
    lines += ["", "Corpus needed for these settings (confidence %s, eps %s, budget use %s, +-%s, calibration fraction %s, "
              "error rate %s):" % (st["confidence"], st["epsilon"], st["use"], st["halfwidth"], st["calib_frac"],
                                   _fmt(req["error_rate"], 4)), "",
              "| requirement | pairs | met |", "|---|---|---|"]
    for k, v in req["need"].items():
        lines.append("| %s%s | %d | %s |" % (k, " (binding)" if k == req["binding"] else "", v["pairs"],
                                             "no" if k in r["unmet"] else "yes"))
    lines += ["", "Target: %d pairs; have %d; %s." % (req["pairs"], r["prefix_pairs"],
              "done" if r["eta_hours"] == 0 else ("about %.1f h at %.0f pairs/h" % (r["eta_hours"], r["pairs_per_hour"])
                                                  if r["eta_hours"] else "no recent throughput to estimate from"))]
    at = r.get("attestation")
    if at:
        lines.append("Attested: OCSF event %s on chain %s, fingerprint %s (%s). Verify with bench/sla_verify.py." % (
            at["uid"], at["chain_uid"], at["fingerprint"], "ES256-signed" if at["signed"] else "hash-only"))
    o = r["outside_prefix"]
    if o["pairs"]:
        lines.append("Scored outside the prefix (not used): %d pairs; context length vs prefix: KS D = %s, p = %s." % (
            o["pairs"], _fmt(o["ks_context_length_D"]), _fmt(o["ks_p"])))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db")
    ap.add_argument("--judges", default="d1,lfm3")
    ap.add_argument("--view", default="markdown")
    ap.add_argument("--inputs", default="raw,regex,norm")
    ap.add_argument("--plan", action="store_true", help="print the requirements only")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=None)
    ap.add_argument("--pool", default="",
                    help="with --plan: benign pages per independent source, e.g. browsesafe-pp=7506,singstreambench=167 "
                         "-> can they certify alpha pooled, per source (Mondrian), and with a DP quantile")
    ap.add_argument("--dp-epsilon", type=float, help="with --pool: also size a differentially private calibration")
    ap.add_argument("--out", help="directory for current_sla.json + current_sla.md")
    ap.add_argument("--attest", action="store_true",
                    help="also emit the claims as a signed OCSF event on the safeagents-sla chain (RATS evidence) and "
                         "write current_sla.ocsf.json")
    ap.add_argument("--schema", default=os.path.join(os.path.dirname(HERE), "event_schema.json"),
                    help="event_schema.json whose ocsf section sets the chain folder, signing and OTLP export")
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    if cfg.get("stage1") is None and a.schema and os.path.exists(a.schema):
        try:   # a cascade's stage1 is the live engine's (phases.stage1), unless given here
            st1 = (json.load(open(a.schema, encoding="utf-8")).get("phases") or {}).get("stage1")
            cfg["stage1"] = float(st1) if st1 is not None else None
        except (OSError, ValueError, TypeError):
            pass
    if cfg.get("idk") is None and a.schema and os.path.exists(a.schema):
        try:   # a 3-stage cascade's idk band is the live engine's (phases.idk), unless given here
            b_ = (json.load(open(a.schema, encoding="utf-8")).get("phases") or {}).get("idk")
            cfg["idk"] = ",".join(str(float(x)) for x in b_) if b_ else None
        except (OSError, ValueError, TypeError):
            pass
    judges, inputs = [x for x in a.judges.split(",") if x], [x for x in a.inputs.split(",") if x]
    if a.pool:
        pool = {k.strip(): int(v) for k, _, v in (x.partition("=") for x in a.pool.split(",") if x.strip())}
        st = dict(DEFAULTS, **{k: v for k, v in cfg.items() if v is not None})
        print(json.dumps(pool_check(pool, cells=len(judges) * len(inputs), dp_epsilon=a.dp_epsilon, **st), indent=2))
        return 0
    if a.plan or not a.db:
        print(json.dumps(requirements(cells=len(judges) * len(inputs), **dict(DEFAULTS, **{k: v for k, v in cfg.items() if v is not None})), indent=2))
        return 0
    r = current_sla(a.db, judges, a.view, inputs, **cfg)
    ev = None
    if a.attest:
        schema = json.load(open(a.schema, encoding="utf-8")) if os.path.exists(a.schema) else {}
        oc = ocsf_emit.config(schema)
        oc["enabled"] = True                    # attesting is asked for explicitly; ocsf.enabled gates LM outputs
        em = ocsf_emit.Emitter(oc)
        ev = attest(r, em)
        em.flush()
    md = markdown(r)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(r, open(os.path.join(a.out, "current_sla.json"), "w", encoding="utf-8"), indent=2, default=str)
        if ev is not None:
            json.dump(ev, open(os.path.join(a.out, "current_sla.ocsf.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(a.out, "current_sla.md"), "w", encoding="utf-8").write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
