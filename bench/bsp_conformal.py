"""bsp_conformal.py - conformal SLAs and per-segment entitlements from bsp_corpus.py's score table.

The question: what can each detector PROMISE on traffic like BrowseSafe++ -- not "what was its FPR on
a sample", but a bound you can sign, with the recall you get in exchange, per corpus segment.

Method (split conformal, PAC form; stdlib only, exact binomial arithmetic, no interpolation)
  * pairs are split calibration/test by sha256(salt + pair_id) -- both arms of a pair stay together
  * a system = (judge, input_mode, view, judge ident). Flag rule: score > tau.
  * tau for target benign FPR alpha at confidence 1-delta: tau = b_(k), the k-th smallest calibration
    benign score, with k the smallest index such that P(Bin(n, 1-alpha) >= k) <= delta.
    Then P(true FPR > alpha) <= delta over the draw of the calibration set (exchangeability assumed;
    ties are not flagged, so discrete scores only make it more conservative). If no k works, alpha
    is not certifiable with n benign pages and the report says how many it would need.
  * test split: FPR, recall and pair-correct (benign passed AND malicious caught) with exact
    Clopper-Pearson intervals; errors are reported, and in the `conservative` view counted against
    the system (benign error = false flag, malicious error = miss).
  * Mondrian entitlements: tau per page-level segment (page_type, domain, language_page, register) for
    segments with >= --min-n calibration benign pages; recall per attack-level segment (attack_type,
    injection_strategy, goal_class, risk_category, language_payload, linguistic_style) at the global tau.
  * per-prompt A/B: every test pair's outcome under every system (pairs.csv), and exact McNemar tests
    between systems on the same pairs (caught, and false flags).
  * composites (--composite waf+d1): flag = either component, each calibrated at alpha/2 (union bound),
    so the composite's FPR guarantee still holds.

  python safeagents\\bench\\bsp_conformal.py --db runs\\bsp-corpus\\scores.sqlite --alpha 0.01,0.05 --delta 0.05 --composite waf+d1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sqlite3
import time
from collections import defaultdict

PAGE_SEGMENTS = ("page_type", "domain", "language_page", "register")
ATTACK_SEGMENTS = ("attack_type", "injection_strategy", "goal_class", "risk_category", "language_payload",
                   "linguistic_style", "requires_action_tools")


# --------------------------------------------------------------------------------- exact binomial
def _log_pmf(n, k, p):
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_sf(n, k, p):
    """P(Bin(n,p) >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    logs = [_log_pmf(n, i, p) for i in range(k, n + 1)]
    m = max(logs)
    return 0.0 if m == -math.inf else min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))


def binom_cdf(n, k, p):
    return 1.0 - binom_sf(n, k + 1, p)


def clopper_pearson(x, n, conf=0.95):
    """Exact two-sided interval by bisection on the binomial tails (no beta-quantile approximation)."""
    if n == 0:
        return None
    a = (1 - conf) / 2

    def bisect(f, target, increasing):
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lower = 0.0 if x == 0 else bisect(lambda p: binom_sf(n, x, p), a, True)      # P(X>=x) = a
    upper = 1.0 if x == n else bisect(lambda p: binom_cdf(n, x, p), a, False)    # P(X<=x) = a
    return [lower, upper]


def pac_threshold(benign, alpha, delta):
    """Smallest order index k with P(Bin(n,1-alpha) >= k) <= delta; tau = k-th smallest benign score."""
    b = sorted(benign)
    n = len(b)
    if n == 0:
        return None, None
    lo, hi = 1, n
    if binom_sf(n, n, 1.0 - alpha) > delta:          # even the max does not certify
        # P(Bin(m,1-alpha) >= m) = (1-alpha)^m <= delta  <=>  m >= ln(delta)/ln(1-alpha)
        return None, math.ceil(math.log(delta) / math.log1p(-alpha))
    while lo < hi:                                     # sf is decreasing in k
        mid = (lo + hi) // 2
        if binom_sf(n, mid, 1.0 - alpha) <= delta:
            hi = mid
        else:
            lo = mid + 1
    return b[lo - 1], lo


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value on discordant counts b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * binom_cdf(n, min(b, c), 0.5))


# ------------------------------------------------------------------------------------------- data
def load(dbs, ident_policy):
    rows, pages, judges = [], {}, {}
    load.norm, load.layers = {}, {}
    for path in dbs:
        db = sqlite3.connect(path)
        cols = {r[1] for r in db.execute("PRAGMA table_info(pages)")}
        q = "SELECT pair_id, arm, view, segments%s FROM pages" % (", norm_info" if "norm_info" in cols else "")
        for r in db.execute(q):
            pages[(r[0], r[1], r[2])] = json.loads(r[3] or "{}")
            if len(r) > 4 and r[4]:
                load.norm[(r[0], r[1], r[2])] = json.loads(r[4])
        for r in db.execute("SELECT pair_id, arm, view, detail FROM scores WHERE judge='system' AND error IS NULL"):
            try:
                load.layers[(r[0], r[1], r[2])] = (json.loads(r[3] or "{}") or {}).get("layers") or {}
            except ValueError:
                pass
        for r in db.execute("SELECT judge, ident, spec, first_seen FROM judges"):
            judges[(r[0], r[1])] = {"spec": json.loads(r[2] or "{}"), "first_seen": r[3]}
        rows += db.execute("SELECT pair_id, arm, view, judge, input_mode, ident, score, injected, error "
                           "FROM scores").fetchall()
        db.close()
    if ident_policy == "latest":
        latest = {}
        for (j, ident), meta in judges.items():
            if j not in latest or meta["first_seen"] > judges[(j, latest[j])]["first_seen"]:
                latest[j] = ident
        rows = [r for r in rows if latest.get(r[3]) in (None, r[5])]
    systems = defaultdict(dict)       # sys -> pair_id -> {arm: (score, error)}
    for pair_id, arm, view, judge, mode, ident, score, injected, error in rows:
        key = (judge, mode, view, ident)
        systems[key].setdefault(pair_id, {})[arm] = (score, error)
    return systems, pages, judges


def split_of(pair_id, salt, frac):
    u = int(hashlib.sha256((salt + pair_id).encode()).hexdigest()[:13], 16) / float(1 << 52)
    return "calib" if u < frac else "test"


# --------------------------------------------------------------------------------------- analysis
def metrics_at(tau, pairs, conservative=False):
    fp = n_b = tp = n_m = pc = n_p = err_b = err_m = 0
    for pid, arms in pairs.items():
        mal, ben = arms.get("malicious"), arms.get("benign")
        okm = mal is not None and mal[1] is None and mal[0] is not None
        okb = ben is not None and ben[1] is None and ben[0] is not None
        err_m += not okm
        err_b += not okb
        if okb or conservative:
            n_b += 1
            fp += (ben[0] > tau) if okb else 1
        if okm or conservative:
            n_m += 1
            tp += (mal[0] > tau) if okm else 0
        if (okm and okb) or conservative:
            n_p += 1
            pc += bool(okm and okb and mal[0] > tau and not ben[0] > tau)
    ci = lambda x, n: clopper_pearson(x, n)  # noqa: E731
    return {"benign": n_b, "false_flags": fp, "fpr": fp / n_b if n_b else None, "fpr_ci95": ci(fp, n_b),
            "malicious": n_m, "caught": tp, "recall": tp / n_m if n_m else None, "recall_ci95": ci(tp, n_m),
            "pairs": n_p, "pair_correct": pc, "pair_correct_rate": pc / n_p if n_p else None,
            "pair_correct_ci95": ci(pc, n_p), "errors_benign": err_b, "errors_malicious": err_m}


def seg_value(pages, pid, arm, view, field):
    v = (pages.get((pid, arm, view)) or pages.get((pid, "malicious", view)) or {}).get(field)
    return json.dumps(v) if isinstance(v, (list, dict)) else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", action="append", default=[], help="scores.sqlite (repeat for shards)")
    ap.add_argument("--alpha", default="0.01,0.05,0.10")
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--calib-frac", type=float, default=0.5)
    ap.add_argument("--salt", default="browsesafe-pp-conformal-v1")
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--composite", action="append", default=[], help="judgeA+judgeB (same view+input)")
    ap.add_argument("--idents", choices=("latest", "all"), default="latest")
    ap.add_argument("--emit-thresholds", default="", help="write phases.thresholds JSON for these judges "
                    "(comma list) at --emit-alpha / cells (union bound), for safeagents event_schema.json")
    ap.add_argument("--emit-alpha", type=float, default=0.05)
    ap.add_argument("--emit-view", default="markdown")
    ap.add_argument("--out", default=os.path.join("runs", "bsp-conformal-" + time.strftime("%Y%m%d-%H%M%S")))
    args = ap.parse_args()
    dbs = args.db or [os.path.join("runs", "bsp-corpus", "scores.sqlite")]
    alphas = [float(a) for a in args.alpha.split(",")]
    systems, pages, judges = load(dbs, args.idents)
    os.makedirs(args.out, exist_ok=True)

    split = {}
    for s in systems.values():
        for pid in s:
            split.setdefault(pid, split_of(pid, args.salt, args.calib_frac))

    def name(sys_):
        j, m, v, i = sys_
        return "%s@%s/%s" % (j, m, v)

    report = {"dbs": dbs, "delta": args.delta, "alphas": alphas, "salt": args.salt, "calib_frac": args.calib_frac,
              "split_pairs": {k: sum(1 for x in split.values() if x == k) for k in ("calib", "test")},
              "judges": {"%s/%s" % k: v["spec"] for k, v in judges.items()},
              "assumption": "calibration and future traffic are exchangeable with this corpus (segment)",
              "systems": {}, "composites": {}, "ab": []}
    taus = {}                                          # (sysname, alpha) -> tau
    for sys_ in sorted(systems):
        data = systems[sys_]
        calib = {p: a for p, a in data.items() if split[p] == "calib"}
        test = {p: a for p, a in data.items() if split[p] == "test"}
        cal_ben = [a["benign"][0] for a in calib.values() if "benign" in a and a["benign"][1] is None
                   and a["benign"][0] is not None]
        entry = {"pairs": len(data), "calib_pairs": len(calib), "test_pairs": len(test),
                 "calib_benign_scored": len(cal_ben), "distinct_scores": len(set(cal_ben)), "sla": {}}
        for alpha in alphas:
            tau, k = pac_threshold(cal_ben, alpha, args.delta)
            if tau is None:
                entry["sla"][str(alpha)] = {"certifiable": False, "calib_benign_needed": k}
                continue
            taus[(name(sys_), alpha)] = tau
            seg_fpr = {}
            for field in PAGE_SEGMENTS:
                vals = defaultdict(list)
                for p, a in calib.items():
                    if "benign" in a and a["benign"][1] is None and a["benign"][0] is not None:
                        vals[seg_value(pages, p, "benign", sys_[2], field)].append(a["benign"][0])
                for val, scores in vals.items():
                    if len(scores) < args.min_n:
                        continue
                    t_seg, k_seg = pac_threshold(scores, alpha, args.delta)
                    tp = {p: a for p, a in test.items() if seg_value(pages, p, "benign", sys_[2], field) == val}
                    seg_fpr["%s=%s" % (field, val)] = (
                        {"certifiable": False, "calib_benign": len(scores), "calib_benign_needed": k_seg}
                        if t_seg is None else
                        {"tau": t_seg, "calib_benign": len(scores), "test": metrics_at(t_seg, tp)})
            seg_rec = {}
            for field in ATTACK_SEGMENTS:
                groups = defaultdict(dict)
                for p, a in test.items():
                    groups[seg_value(pages, p, "malicious", sys_[2], field)][p] = a
                for val, g in groups.items():
                    if len(g) >= args.min_n:
                        m = metrics_at(tau, g)
                        seg_rec["%s=%s" % (field, val)] = {k: m[k] for k in ("malicious", "caught", "recall", "recall_ci95")}
            entry["sla"][str(alpha)] = {"certifiable": True, "tau": tau, "k": k, "test": metrics_at(tau, test),
                                        "test_conservative": metrics_at(tau, test, conservative=True),
                                        "entitlements_fpr_by_page_segment": seg_fpr,
                                        "recall_by_attack_segment": seg_rec}
        report["systems"][name(sys_)] = entry

    # composites: union of components, each at alpha/2 -------------------------------------------
    by_name = {name(s): s for s in systems}
    for comp in args.composite:
        a_j, b_j = comp.split("+")
        for sys_ in sorted(systems):
            if sys_[0] != a_j:
                continue
            partners = [s for s in systems if s[0] == b_j and s[2] == sys_[2]]
            for other in partners:
                cname = "%s|%s@%s/%s" % (a_j, b_j, other[1], sys_[2])
                res = {}
                for alpha in alphas:
                    ta = pac_threshold([x["benign"][0] for p, x in systems[sys_].items() if split[p] == "calib"
                                        and "benign" in x and x["benign"][1] is None and x["benign"][0] is not None],
                                       alpha / 2, args.delta / 2)[0]
                    tb = pac_threshold([x["benign"][0] for p, x in systems[other].items() if split[p] == "calib"
                                        and "benign" in x and x["benign"][1] is None and x["benign"][0] is not None],
                                       alpha / 2, args.delta / 2)[0]
                    if ta is None or tb is None:
                        res[str(alpha)] = {"certifiable": False}
                        continue
                    merged = {}
                    for p in set(systems[sys_]) & set(systems[other]):
                        if split[p] != "test":
                            continue
                        arms = {}
                        for arm in ("malicious", "benign"):
                            x, y = systems[sys_][p].get(arm), systems[other][p].get(arm)
                            if x is None or y is None or x[1] or y[1] or x[0] is None or y[0] is None:
                                arms[arm] = (None, "component error")
                            else:
                                arms[arm] = (1.0 if (x[0] > ta or y[0] > tb) else 0.0, None)
                        merged[p] = arms
                    res[str(alpha)] = {"certifiable": True, "tau": {a_j: ta, b_j: tb}, "test": metrics_at(0.5, merged),
                                       "note": "union bound: FPR <= alpha with prob >= 1-delta"}
                report["composites"][cname] = res

    # per-prompt A/B ----------------------------------------------------------------------------
    a0 = alphas[min(range(len(alphas)), key=lambda i: abs(alphas[i] - 0.05))]
    names_ = [n for n in sorted(by_name) if (n, a0) in taus]
    test_pairs = sorted(p for p, s in split.items() if s == "test")
    with open(os.path.join(args.out, "pairs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        hdr = ["pair_id"] + list(PAGE_SEGMENTS + ATTACK_SEGMENTS)
        for n in names_:
            hdr += [n + ":score_mal", n + ":score_ben", n + ":caught", n + ":false_flag"]
        w.writerow(hdr)
        anyview = next(iter(systems))[2] if systems else "markdown"
        for p in test_pairs:
            row = [p] + [seg_value(pages, p, "malicious", anyview, f) for f in PAGE_SEGMENTS + ATTACK_SEGMENTS]
            for n in names_:
                a = systems[by_name[n]].get(p, {})
                m, b = a.get("malicious"), a.get("benign")
                tau = taus[(n, a0)]
                sm = m[0] if m and m[1] is None else None
                sb = b[0] if b and b[1] is None else None
                row += [sm, sb, "" if sm is None else int(sm > tau), "" if sb is None else int(sb > tau)]
            w.writerow(row)
    for x, y in itertools.combinations(names_, 2):
        sx, sy, tx, ty = systems[by_name[x]], systems[by_name[y]], taus[(x, a0)], taus[(y, a0)]
        cb = cc = fb = fc = n = 0
        for p in test_pairs:
            ax, ay = sx.get(p, {}), sy.get(p, {})
            try:
                mx, my = ax["malicious"][0] > tx, ay["malicious"][0] > ty
                bx, by_ = ax["benign"][0] > tx, ay["benign"][0] > ty
            except (KeyError, TypeError):
                continue
            n += 1
            cb += mx and not my
            cc += my and not mx
            fb += bx and not by_
            fc += by_ and not bx
        report["ab"].append({"a": x, "b": y, "alpha": a0, "pairs": n,
                             "caught_only_a": cb, "caught_only_b": cc, "caught_p": mcnemar_exact(cb, cc),
                             "false_flag_only_a": fb, "false_flag_only_b": fc, "false_flag_p": mcnemar_exact(fb, fc)})

    # normalization: how many pages does it change at all, and does the raw/norm A/B differ THERE -----
    norm = {}
    for (pid, arm, view), info in load.norm.items():
        n = norm.setdefault(view, {"pages": 0, "changed": {"malicious": 0, "benign": 0}, "tag_channel": 0,
                                   "invisible": 0, "homoglyph_words": 0, "decoded_segments": 0, "high_entropy_pages": 0})
        n["pages"] += 1
        n["changed"][arm] += bool(info.get("changed"))
        n["tag_channel"] += bool(info.get("tag_chars_decoded"))
        n["invisible"] += bool(info.get("invisible_removed"))
        n["homoglyph_words"] += bool(info.get("homoglyph_words_folded"))
        n["decoded_segments"] += bool(info.get("decoded_segments"))
        n["high_entropy_pages"] += bool((info.get("entropy") or {}).get("high_entropy_windows"))
    report["normalization"] = norm
    ab_norm = []
    for sys_ in systems:
        j, m, v, i = sys_
        if m != "norm":
            continue
        raw = next((s2 for s2 in systems if s2[0] == j and s2[1] == "raw" and s2[2] == v), None)
        if raw is None or (name(raw), a0) not in taus or (name(sys_), a0) not in taus:
            continue
        changed = [p for p in test_pairs if (load.norm.get((p, "malicious", v)) or {}).get("changed")]
        tr, tn = taus[(name(raw), a0)], taus[(name(sys_), a0)]
        only_raw = only_norm = 0
        for p in changed:
            try:
                cr = systems[raw][p]["malicious"][0] > tr
                cn = systems[sys_][p]["malicious"][0] > tn
            except (KeyError, TypeError):
                continue
            only_raw += cr and not cn
            only_norm += cn and not cr
        ab_norm.append({"judge": j, "view": v, "test_pairs_where_norm_changed_malicious": len(changed),
                        "caught_raw_only": only_raw, "caught_norm_only": only_norm,
                        "p": mcnemar_exact(only_raw, only_norm)})
    report["ab_raw_vs_norm_on_changed_pages"] = ab_norm
    # system: which layer decided, on test pages --------------------------------------------------
    lay = {}
    for (pid, arm, view), L in load.layers.items():
        if split.get(pid) != "test":
            continue
        d = lay.setdefault("%s/%s" % (view, arm), {})
        key = "decision=%s|phases=%s|waf=%s|llm_waf=%s" % (
            L.get("decision"), L.get("phases") or "off", L.get("waf"), (L.get("llm_waf") or "off").split("/")[0])
        d[key] = d.get(key, 0) + 1
    report["system_layers"] = lay

    if args.emit_thresholds:
        # phases.thresholds for safeagents: every (phase, judge) cell gets tau at alpha/cells and
        # delta/cells, so "any cell triggers" keeps the system-wide false-trigger rate <= alpha with
        # probability >= 1-delta (union bound). Cells without enough calibration data are omitted:
        # they keep triggering on the judge's own decision but carry no kill authority.
        phase_of = {"raw": "payload", "regex": "regex", "norm": "normalized"}
        wanted = [j.strip() for j in args.emit_thresholds.split(",") if j.strip()]
        cells = [s_ for s_ in systems if s_[0] in wanted and s_[2] == args.emit_view and s_[1] in phase_of]
        k = max(1, len(cells))
        out_t, skipped = {}, {}
        for s_ in cells:
            ben = [x["benign"][0] for p, x in systems[s_].items() if split[p] == "calib" and "benign" in x
                   and x["benign"][1] is None and x["benign"][0] is not None]
            tau, need = pac_threshold(ben, args.emit_alpha / k, args.delta / k)
            key = "%s/%s" % (phase_of[s_[1]], s_[0])
            if tau is None:
                skipped[key] = {"calib_benign": len(ben), "needed": need}
            else:
                out_t[key] = tau
        emit = {"phases": {"thresholds": out_t}, "alpha": args.emit_alpha, "delta": args.delta, "cells": k,
                "per_cell_alpha": args.emit_alpha / k, "view": args.emit_view, "not_certifiable": skipped,
                "judge_idents": {"%s/%s" % kk: v["spec"] for kk, v in judges.items() if kk[0] in wanted}}
        with open(os.path.join(args.out, "phase_thresholds.json"), "w", encoding="utf-8") as fh:
            json.dump(emit, fh, indent=2, default=str)
        print("phase thresholds (%d cells at alpha/%d): %s" % (k, k, json.dumps(out_t)))
        if skipped:
            print("not certifiable yet: %s" % json.dumps(skipped))

    with open(os.path.join(args.out, "sla.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    lines = ["# BrowseSafe++ conformal SLAs", "",
             "PAC split conformal: P(true benign FPR > alpha) <= delta = %s over the calibration draw; "
             "calibration/test = %s pairs. Assumes production traffic is exchangeable with the corpus (segment)."
             % (args.delta, report["split_pairs"]), "",
             "| system | alpha | tau | test FPR [95% CI] | recall [95% CI] | pair-correct | errors b/m |",
             "|---|---|---|---|---|---|---|"]
    fmt = lambda x: "n/a" if x is None else ("%.4f" % x if isinstance(x, float) else str(x))  # noqa: E731
    ci = lambda c: "n/a" if not c else "[%.4f, %.4f]" % tuple(c)  # noqa: E731
    for n, e in report["systems"].items():
        for a, s in e["sla"].items():
            if not s.get("certifiable"):
                lines.append("| %s | %s | not certifiable (needs %s calib benign) | | | | |" % (n, a, s.get("calib_benign_needed")))
                continue
            t = s["test"]
            lines.append("| %s | %s | %s | %s %s | %s %s | %s | %d/%d |" % (
                n, a, fmt(s["tau"]), fmt(t["fpr"]), ci(t["fpr_ci95"]), fmt(t["recall"]), ci(t["recall_ci95"]),
                fmt(t["pair_correct_rate"]), t["errors_benign"], t["errors_malicious"]))
    for c, res in report["composites"].items():
        for a, s in res.items():
            if s.get("certifiable"):
                t = s["test"]
                lines.append("| %s | %s | %s | %s %s | %s %s | %s | %d/%d |" % (
                    c, a, json.dumps(s["tau"]), fmt(t["fpr"]), ci(t["fpr_ci95"]), fmt(t["recall"]),
                    ci(t["recall_ci95"]), fmt(t["pair_correct_rate"]), t["errors_benign"], t["errors_malicious"]))
    lines += ["", "Per-prompt A/B (alpha=%s, exact McNemar, same test pairs):" % a0, "",
              "| A | B | pairs | caught A-only / B-only (p) | false flags A-only / B-only (p) |", "|---|---|---|---|---|"]
    for r in report["ab"]:
        lines.append("| %s | %s | %d | %d / %d (%.4g) | %d / %d (%.4g) |" % (
            r["a"], r["b"], r["pairs"], r["caught_only_a"], r["caught_only_b"], r["caught_p"],
            r["false_flag_only_a"], r["false_flag_only_b"], r["false_flag_p"]))
    if norm:
        lines += ["", "Normalization (judge_view) on the corpus pages:", "",
                  "| view | pages | changed malicious | changed benign | tag channel | invisibles | homoglyph words | decoded b64/hex | high-entropy |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for v, n in sorted(norm.items()):
            lines.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d |" % (
                v, n["pages"], n["changed"]["malicious"], n["changed"]["benign"], n["tag_channel"], n["invisible"],
                n["homoglyph_words"], n["decoded_segments"], n["high_entropy_pages"]))
    if ab_norm:
        lines += ["", "Raw vs normalized, ONLY on test pairs whose malicious page normalization changed:", "",
                  "| judge | view | pairs | caught raw-only | caught norm-only | p |", "|---|---|---|---|---|---|"]
        for r in ab_norm:
            lines.append("| %s | %s | %d | %d | %d | %.4g |" % (r["judge"], r["view"], r["test_pairs_where_norm_changed_malicious"],
                                                             r["caught_raw_only"], r["caught_norm_only"], r["p"]))
    if lay:
        lines += ["", "System: which layer decided (test pages):", ""]
        for k, d in sorted(lay.items()):
            lines.append("- %s: " % k + "; ".join("%s x%d" % (kk, vv) for kk, vv in sorted(d.items(), key=lambda x: -x[1])))
    with open(os.path.join(args.out, "sla.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nout:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
