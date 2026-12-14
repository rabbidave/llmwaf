"""escalation_probe.py - what would a chain's stage 2 have changed? Score ONLY the pages stage 1 was unsure about.

A full SLA run of a chain re-scores every page with stage 1 (known already) to reach the few it escalates. This
probe takes a finished stage-1 run (a chain whose detail rows carry stage 1's 3-way probabilities), picks the
pages with P(unsure) > --cut, scores just those with the stage-2 judge, and writes a counterfactual scores db:
every page keeps stage 1's score except the escalated ones, which take stage 2's P(injection). bench/sla_ci.py
then compares it against stage 1 alone like any other judge.

  python bench/escalation_probe.py --stage1-db ../_flash_alone_0p5_20261210.sqlite --stage1 wafchain@606452103a86d66a \
      --stage2 http://127.0.0.1:11438,pplx-decider-v1.3-27b --cut 0.25 --out ../_probe_27b_025.sqlite

Resumable: pages already in --out's probe table are not asked again. Pages are read from BrowseSafe++ with the
same selection (split/view/seed/order) as the SLA run, and judged on the same input mode (regex view).
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
sys.path.insert(0, SA)

import chain  # noqa: E402
import judge_view  # noqa: E402
import waf_patterns  # noqa: E402


class _J:
    kind = "systemone"

    def __init__(self, base, model, chunk_tokens, key):
        self.name, self.base, self.model, self.key = "stage2", base.rstrip("/"), model, key
        self.spec = {"chunk_tokens": chunk_tokens}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage1-db", required=True)
    ap.add_argument("--stage1", required=True, help="JUDGE@IDENT of the stage-1 run (a chain with detail rows)")
    ap.add_argument("--stage2", required=True, help="BASE_URL,MODEL of a /v1/systemone judge")
    ap.add_argument("--key", default="local")
    ap.add_argument("--chunk-tokens", type=int, default=3000)
    ap.add_argument("--cut", type=float, default=0.25)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--view", default="markdown")
    ap.add_argument("--input", default="regex", choices=("raw", "regex", "norm"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--order", default="selection")
    ap.add_argument("--revision", default=None, help="BrowseSafe++ revision (default: bsp_corpus.DEFAULT_REVISION)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="", help="judge name for the counterfactual rows (default JUDGE+s2@CUT)")
    a = ap.parse_args()
    j1, ident1 = a.stage1.split("@", 1)
    base, model = a.stage2.split(",", 1)
    name = a.name or "%s+s2@%g" % (j1, a.cut)

    src = sqlite3.connect("file:%s?mode=ro" % a.stage1_db.replace("\\", "/"), uri=True)
    rows = src.execute("SELECT pair_id, arm, score, ms, detail FROM scores WHERE judge=? AND ident=? AND view=? "
                       "AND input_mode=? AND error IS NULL AND score IS NOT NULL",
                       (j1, ident1, a.view, a.input)).fetchall()
    if not rows:
        sys.exit("no stage-1 rows for %s in %s" % (a.stage1, a.stage1_db))
    s1, esc = {}, {}
    for p, arm, score, ms, det in rows:
        d = json.loads(det or "{}")
        st = (d.get("chain") or [{}])[0]
        s1[(p, arm)] = (score, ms)
        if st.get("p") and st["p"]["unsure"] > a.cut:
            esc[(p, arm)] = st["p"]
    pairs_needed = {p for p, _ in esc}
    print("stage 1: %d pages; P(unsure) > %g on %d pages (%d pairs)" % (len(s1), a.cut, len(esc), len(pairs_needed)),
          flush=True)

    out = sqlite3.connect(a.out)
    out.execute("CREATE TABLE IF NOT EXISTS probe (pair_id TEXT, arm TEXT, p_benign REAL, p_injection REAL, "
                "p_unsure REAL, ms REAL, error TEXT, s1 TEXT, PRIMARY KEY (pair_id, arm))")
    have = {(p, arm) for p, arm in out.execute("SELECT pair_id, arm FROM probe WHERE error IS NULL")}
    todo = {k for k in esc if k not in have}
    print("to ask stage 2: %d (already done %d)" % (len(todo), len(esc) - len(todo)), flush=True)

    j2 = _J(base, model, a.chunk_tokens, a.key)
    if todo:
        from browsesafe_pp.dataset import iter_batches
        sys.path.insert(0, HERE)
        import bsp_corpus
        revision = a.revision or bsp_corpus.DEFAULT_REVISION
        n_pairs = len({p for p, _ in s1})
        done = 0
        for batch in iter_batches(batch_pairs=64, order=a.order, task="detection", split=a.split, view=a.view,
                                  n_pairs=n_pairs, seed=a.seed, offline=True,
                                  revision=revision):
            for pair in batch.pairs:
                if pair.pair_id not in pairs_needed:
                    continue
                for arm, page in (("malicious", pair.malicious), ("benign", pair.benign)):
                    if page is None or (pair.pair_id, arm) not in todo:
                        continue
                    text = page.content if a.input == "raw" else (
                        waf_patterns.regex_strip(page.content)[0] if a.input == "regex"
                        else judge_view.canonicalize(page.content)[0])
                    t0 = time.monotonic()
                    try:
                        r = chain.ask_systemone(j2, text, a.timeout)
                        p, err = r["p"], None
                    except Exception as exc:  # noqa: BLE001 - recorded, retried on the next run
                        p, err = {}, "%s: %s" % (type(exc).__name__, str(exc)[:300])
                    ms = (time.monotonic() - t0) * 1000
                    out.execute("INSERT OR REPLACE INTO probe VALUES (?,?,?,?,?,?,?,?)",
                                (pair.pair_id, arm, p.get("benign"), p.get("injection"), p.get("unsure"), ms, err,
                                 json.dumps(esc[(pair.pair_id, arm)])))
                    out.commit()
                    done += 1
                    print("  [%d/%d] %-9s s1 inj %.3f uns %.3f -> s2 %s  %.1fs%s" % (
                        done, len(todo), arm, esc[(pair.pair_id, arm)]["injection"], esc[(pair.pair_id, arm)]["unsure"],
                        "inj %.3f uns %.3f" % (p["injection"], p["unsure"]) if p else "-", ms / 1000,
                        "  ERROR " + err if err else ""), flush=True)
            if not (todo - {k for k in todo if k in {(r[0], r[1]) for r in out.execute(
                    "SELECT pair_id, arm FROM probe WHERE error IS NULL")}}):
                break

    # counterfactual scores db, sla_ci.py-compatible
    s2 = {(p, arm): (inj, ms) for p, arm, inj, ms in out.execute(
        "SELECT pair_id, arm, p_injection, ms FROM probe WHERE error IS NULL")}
    missing = [k for k in esc if k not in s2]
    out.execute("CREATE TABLE IF NOT EXISTS scores (pair_id TEXT, arm TEXT, view TEXT, judge TEXT, input_mode TEXT, "
                "ident TEXT, injected INT, score REAL, score_source TEXT, decision TEXT, truncated INT, chunks INT, "
                "ms REAL, error TEXT, attempts INT, ts REAL, detail TEXT)")
    out.execute("DELETE FROM scores WHERE judge=?", (name,))
    cf_ident = "cf-%s-%g" % (ident1[:8], a.cut)
    for (p, arm), (score, ms) in s1.items():
        e = (p, arm) in esc
        if e and (p, arm) not in s2:
            continue                       # escalated but stage 2 has no answer yet: left out, not guessed
        sc, extra = (s2[(p, arm)][0], s2[(p, arm)][1]) if e else (score, 0.0)
        det = {"chain": [{"judge": j1}] + ([{"judge": "stage2"}] if e else []), "decided_by": "stage2" if e else j1}
        out.execute("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (p, arm, a.view, name, a.input, cf_ident, int(sc >= 0.5), sc, "counterfactual", None, 0, None,
                     (ms or 0) + extra, None, 1, time.time(), json.dumps(det)))
    out.commit()
    print("counterfactual %s@%s written to %s (%d escalated pages answered, %d missing)" % (
        name, cf_ident, a.out, len(esc) - len(missing), len(missing)))


if __name__ == "__main__":
    main()
