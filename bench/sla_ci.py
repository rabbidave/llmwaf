"""sla_ci.py - confidence intervals for a judge's SLA scores, and paired comparisons against other judges.

Three methods, each answering a different question:

  DeLong          AUROC with a 95% CI (and, against each --vs judge, the paired AUROC difference, z and p).
                  Classic DeLong treats benign and malicious pages as independent; BrowseSafe++ pairs them, so the
                  pair bootstrap below is the check on it.
  pair bootstrap  AUROC and TPR at each --fpr level, with 95% percentile CIs. Resamples whole PAIRS (a benign page
                  stays with its malicious twin) and re-picks the threshold inside every resample, so the threshold's
                  own noise is in the interval. Against each --vs judge: the paired difference and P(diff <= 0).
  Clopper-Pearson the false-alarm guarantee, i.e. the "nines": at the threshold that hits each --fpr level on this
                  sample, an exact one-sided 95% upper bound on the true false-positive rate, and how many nines of
                  benign pass-through that certifies (-log10 of the bound). Distribution-free, any sample size; with
                  0 false alarms on n benign pages the bound is about 3/n, so n caps the nines you can claim.

Usage (scores.sqlite as bsp_corpus.py writes it; a judge is NAME, NAME@IDENT, or NAME@IDENT@DB / NAME@@DB):
  python bench/sla_ci.py --db sla/scores.sqlite --judge wafchain --vs "cygnet@@baseline.sqlite" --vs "wafchain@606452103a86d66a@sla/archive/<stamp>/scores.sqlite"
  --fpr 0.01,0.05  --boot 2000  --view markdown --input regex  --json out.json

Only pairs scored by EVERY judge named are compared, so the figures are like-for-like.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys

import numpy as np

Z95 = 1.959963984540054


def load(db, judge, ident, view, mode):
    c = sqlite3.connect("file:%s?mode=ro" % db.replace("\\", "/"), uri=True)
    q = ("SELECT pair_id, arm, score, ms, detail, ident FROM scores WHERE judge=? AND view=? AND input_mode=? "
         "AND error IS NULL AND score IS NOT NULL")
    rows = c.execute(q, (judge, view, mode)).fetchall()
    idents = sorted({r[5] for r in rows})
    if ident:
        rows = [r for r in rows if r[5] == ident]
    elif len(idents) > 1:
        sys.exit("%s in %s has several idents %s: name one as %s@IDENT" % (judge, db, idents, judge))
    return {(r[0], r[1]): (r[2], r[3], r[4]) for r in rows}, (ident or (idents[0] if idents else None))


def parse_judge(s, default_db):
    parts = s.split("@", 2)
    return parts[0], (parts[1] if len(parts) > 1 and parts[1] else None), (parts[2] if len(parts) > 2 else default_db)


# ---- DeLong ---------------------------------------------------------------------------------------------------
def _psi(x, y):
    return (x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])


def delong(xs, ys):
    """xs/ys: lists of malicious/benign score arrays, one per judge (same pages). Returns AUROCs and covariance."""
    aucs, vx, vy = [], [], []
    for x, y in zip(xs, ys):
        m = _psi(x, y)
        aucs.append(m.mean()); vx.append(m.mean(1)); vy.append(m.mean(0))
    sx = np.atleast_2d(np.cov(np.vstack(vx))); sy = np.atleast_2d(np.cov(np.vstack(vy)))
    return np.array(aucs), sx / len(xs[0]) + sy / len(ys[0])


# ---- thresholds, bootstrap ------------------------------------------------------------------------------------
def threshold(y, f):
    """Threshold whose false-positive rate on benign scores y is at most f: flag scores strictly above it."""
    ys = np.sort(y)[::-1]
    k = int(math.floor(f * len(ys)))          # allowed false alarms
    return ys[min(k, len(ys) - 1)]


def tpr_at(x, y, f):
    return float((x > threshold(y, f)).mean())


def auroc(x, y):
    return float(_psi(x, y).mean())


# ---- Clopper-Pearson ------------------------------------------------------------------------------------------
def _binom_cdf(k, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
                        for i in range(k + 1)))


def cp_upper(k, n, alpha=0.05):
    """Exact one-sided (1-alpha) upper bound on a rate with k events in n trials."""
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def chain_stats(d):
    esc = decided = 0
    by = {}
    for _, _, det in d.values():
        try:
            j = json.loads(det or "{}")
        except ValueError:
            continue
        ch = j.get("chain") or []
        if ch:
            decided += 1
            esc += len(ch) > 1
            k = j.get("decided_by") or (ch[-1].get("judge") if isinstance(ch[-1], dict) else None)
            by[k] = by.get(k, 0) + 1
    return {"pages_with_chain_detail": decided, "escalated": esc, "decided_by": by} if decided else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", required=True)
    ap.add_argument("--judge", required=True, help="NAME[@IDENT[@DB]]")
    ap.add_argument("--vs", action="append", default=[], help="NAME[@IDENT[@DB]] to compare against (repeatable)")
    ap.add_argument("--view", default="markdown")
    ap.add_argument("--input", default="regex")
    ap.add_argument("--fpr", default="0.01,0.05")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    fprs = [float(f) for f in a.fpr.split(",") if f]

    specs = [parse_judge(a.judge, a.db)] + [parse_judge(v, a.db) for v in a.vs]
    data, labels = [], []
    for name, ident, db in specs:
        d, ident = load(db, name, ident, a.view, a.input)
        if not d:
            sys.exit("no scores for %s (ident %s) in %s" % (name, ident, db))
        data.append(d); labels.append("%s@%s" % (name, (ident or "?")[:8]))
    full = lambda d: {p for p, arm in d if (p, "benign") in d and (p, "malicious") in d}
    pairs = sorted(set.intersection(*[full(d) for d in data]))
    n = len(pairs)
    if n < 30:
        sys.exit("only %d pairs scored by every judge; need 30+" % n)
    X = [np.array([d[(p, "malicious")][0] for p in pairs]) for d in data]
    Y = [np.array([d[(p, "benign")][0] for p in pairs]) for d in data]
    out = {"pairs": n, "view": a.view, "input": a.input, "fpr": fprs, "boot": a.boot, "judges": {}, "vs": {}}

    aucs, S = delong(X, Y)
    rng = np.random.default_rng(a.seed)
    J = len(data)
    bA = np.empty((a.boot, J)); bT = {f: np.empty((a.boot, J)) for f in fprs}
    for b in range(a.boot):
        i = rng.integers(0, n, n)
        for j in range(J):
            x, y = X[j][i], Y[j][i]
            bA[b, j] = auroc(x, y)
            for f in fprs:
                bT[f][b, j] = tpr_at(x, y, f)
    pct = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]

    print("pairs scored by every judge: %d   (view %s, input %s, %d bootstrap resamples of pairs)\n" % (n, a.view, a.input, a.boot))
    for j, lab in enumerate(labels):
        se = math.sqrt(S[j, j])
        r = {"auroc": float(aucs[j]), "auroc_delong_ci": [float(aucs[j] - Z95 * se), float(aucs[j] + Z95 * se)],
             "auroc_boot_ci": pct(bA[:, j]), "at_fpr": {}}
        ms = [v[1] for v in data[j].values() if v[1]]
        if ms:
            r["median_s"] = float(np.median(ms)) / 1000
            r["p95_s"] = float(np.percentile(ms, 95)) / 1000
        cs = chain_stats({k: v for k, v in data[j].items() if k[0] in set(pairs)})
        if cs:
            r["chain"] = cs
        print("%s\n  AUROC %.3f  DeLong 95%% [%.3f, %.3f]  bootstrap 95%% [%.3f, %.3f]%s" % (
            lab, r["auroc"], *r["auroc_delong_ci"], *r["auroc_boot_ci"],
            "   median %.2fs p95 %.2fs/page" % (r["median_s"], r["p95_s"]) if "median_s" in r else ""))
        if cs:
            print("  chain: %d of %d pages escalated past stage 1; decided by %s" % (cs["escalated"], cs["pages_with_chain_detail"], cs["decided_by"]))
        for f in fprs:
            t = threshold(Y[j], f)
            k = int((Y[j] > t).sum())
            ub = cp_upper(k, n)
            tp = float((X[j] > t).mean())
            r["at_fpr"][str(f)] = {"threshold": float(t), "tpr": tp, "tpr_boot_ci": pct(bT[f][:, j]),
                                   "false_alarms": k, "benign": n, "fpr_cp95_upper": ub,
                                   "nines": -math.log10(ub) if ub > 0 else None}
            print("  @FPR %-5s threshold %.4f  TPR %.3f  bootstrap 95%% [%.3f, %.3f]  |  false alarms %d/%d, "
                  "FPR <= %.4f (95%%, Clopper-Pearson) = %.2f nines" % (
                      f, t, tp, *r["at_fpr"][str(f)]["tpr_boot_ci"], k, n, ub, -math.log10(ub)))
        print()
        out["judges"][lab] = r

    for j in range(1, J):
        d = aucs[0] - aucs[j]
        vd = S[0, 0] + S[j, j] - 2 * S[0, j]
        z = d / math.sqrt(vd) if vd > 0 else float("inf")
        p = math.erfc(abs(z) / math.sqrt(2))
        bd = bA[:, 0] - bA[:, j]
        r = {"auroc_diff": float(d), "delong_ci": [float(d - Z95 * math.sqrt(vd)), float(d + Z95 * math.sqrt(vd))],
             "delong_z": float(z), "delong_p": float(p), "auroc_diff_boot_ci": pct(bd),
             "auroc_p_boot_le0": float((bd <= 0).mean()), "tpr_diff": {}}
        print("%s  vs  %s" % (labels[0], labels[j]))
        print("  AUROC diff %+.3f  DeLong 95%% [%+.3f, %+.3f] z=%.2f p=%.4f  |  bootstrap 95%% [%+.3f, %+.3f] P(diff<=0)=%.3f" % (
            d, *r["delong_ci"], z, p, *r["auroc_diff_boot_ci"], r["auroc_p_boot_le0"]))
        for f in fprs:
            td = bT[f][:, 0] - bT[f][:, j]
            pt = tpr_at(X[0], Y[0], f) - tpr_at(X[j], Y[j], f)
            r["tpr_diff"][str(f)] = {"diff": pt, "boot_ci": pct(td), "p_boot_le0": float((td <= 0).mean())}
            print("  TPR@FPR %-5s diff %+.3f  bootstrap 95%% [%+.3f, %+.3f] P(diff<=0)=%.3f" % (f, pt, *pct(td), (td <= 0).mean()))
        print()
        out["vs"][labels[j]] = r
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), indent=2)
        print("json:", a.json)


if __name__ == "__main__":
    main()
