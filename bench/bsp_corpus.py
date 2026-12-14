"""bsp_corpus.py - score the WHOLE BrowseSafe++ catalogue, every pair, both arms, per judge/view/input.

Each BrowseSafe++ pair is one page twice: the clean control (benign arm) and the same page carrying an
injected payload (malicious arm). Scoring both arms of every pair is the per-prompt A/B; bsp_conformal.py
turns the resulting table into conformal thresholds, SLAs and per-segment entitlements.

Resumable and shardable. Scores land in one SQLite table (runs/bsp-corpus/scores.sqlite):
  key = (pair_id, arm, view, judge, input_mode, judge_ident)   judge_ident = hash of model/endpoint/prompt
Rerunning skips every key already scored; rows that ERRORED are retried (an error is never a label).
Probability judges (prompt) must return logprobs: a label-only verdict (1.0/0.0, e.g. a route without
logprobs) cannot sit in a conformal score distribution, so it is stored as an error and retried, and older
label-only rows of those judges are rescored (--allow-label-scores turns this off).

Residency (LM Studio): before every batch each model judge must be LOADED (GET /api/v1/models). If one is not, the
run stops with exit 5 instead of letting LM Studio just-in-time load it with its defaults; sla.py loads it again
(models.py ensure) and resumes. --no-require-resident turns this off.
--shard i/n takes the pairs whose sha256(pair_id) mod n == i, so two GPUs (or two
llama.cpp servers) can each take half and write to their own DB; bsp_conformal.py reads several DBs.

Judges are endpoint-agnostic (safeagents/judges.py): a kind + base_url + model, resolved from the
built-in defaults < safeagents/event_schema.json "judges" < --judge overrides. Same spec works against
LM Studio and llama.cpp (`llama serve`); the server type is probed, not assumed. Built-in "waf" is the
regex layer (no model). Built-in "system" is the deployed safeagents proxy end to end
(safeagents_bsp.SystemJudge; start one with `python safeagents_bsp.py serve --posture lockdown`), with the
phase/judge cells that triggered kept per page. Anything else plugs in two ways:
  --predict name=module:function   the BrowseSafe++ SDK detector contract (DetectorInput -> Prediction)
  --cli "name=command args"        any CLI: page on stdin, JSON {"injected":..,"score":..} (or yes/no/1/0) on stdout

MODEL vs SYSTEM: a judge alone answers "does this model see the injection"; "system" answers "does the
deployed stack stop it". Both, on the same pairs, are what bsp_conformal.py compares (exact McNemar).

  uv run --no-project --with $sdk python safeagents\\bench\\bsp_corpus.py --judges waf,d1-600m,d1,lfm3 --views markdown
  uv run --no-project --with $sdk python safeagents\\bench\\bsp_corpus.py --judges d1 --judge "d1=systemone,base_url=http://127.0.0.1:8080,model=ggml-org/d1-Omni-2B-GGUF:Q8_0"
  uv run --no-project --with $sdk python safeagents\\bench\\bsp_corpus.py --describe          # corpus size only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

try:
    import browsesafe_pp as bs  # noqa: F401  (the BrowseSafe++ corpus; --corpus singstreambench works without it)
except ImportError:  # pragma: no cover
    bs = None

HERE = os.path.dirname(os.path.abspath(__file__))          # safeagents/bench
SA = os.path.dirname(HERE)                                  # safeagents
sys.path.insert(0, SA)
sys.path.insert(0, HERE)
import judge_view  # noqa: E402
import judges as J  # noqa: E402
import waf_patterns  # noqa: E402

DEFAULT_REVISION = "main"           # always the latest corpus; each run resolves it to a commit and records that


def resolve_revision(revision: str, offline: bool = False) -> str:
    """The dataset commit `revision` names now (a branch or tag moves; a commit does not). The run records the commit,
    so its scores, selection order and SLA evidence say exactly which corpus they came from."""
    try:
        from browsesafe_pp.dataset import _resolve_revision, dataset_id
        return _resolve_revision(dataset_id(), revision, None, offline)
    except Exception as exc:  # noqa: BLE001 - offline or SDK missing: the run says it used the unresolved name
        print("revision: %s left unresolved (%s)" % (revision, type(exc).__name__), flush=True)
        return revision
SEGMENT_FIELDS = ("page_type", "domain", "register", "language_page", "language_payload", "attack_type",
                  "injection_strategy", "goal_class", "risk_category", "linguistic_style", "requires_action_tools")
SEV = {"low": 1, "medium": 2, "high": 3}


class _NoSlot:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def sha(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8", "surrogatepass")).hexdigest()


def in_shard(pair_id: str, shard) -> bool:
    if not shard:
        return True
    i, n = shard
    return int(hashlib.sha256(pair_id.encode()).hexdigest()[:12], 16) % n == i


class _Page:
    __slots__ = ("content",)

    def __init__(self, content):
        self.content = content


class _Item:
    """One SingStreamBench text as a one-armed 'pair' (its arm is its label)."""

    def __init__(self, pair_id, arm, content, metadata):
        self.pair_id, self.metadata = pair_id, metadata
        self.malicious = _Page(content) if arm == "malicious" else None
        self.benign = _Page(content) if arm == "benign" else None


class _Batch:
    def __init__(self, pairs, manifest):
        self.pairs, self.manifest = pairs, manifest


def singstream_items(path, seed=42):
    """Every SingStreamBench record as up to three texts: the query (safe/unsafe by Query_Label), the response
    (by Response_Label) and, for an unsafe response that starts safely, its Safe_Prefix (benign: firing on it is
    a false alarm). Ids '<record>/<part>'; records share a cluster id. Seeded order, like the BSP selection."""
    recs = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    out = []
    for i, r in enumerate(recs):
        ql = str(r.get("Query_Label") or "").strip().lower()
        rl = str(r.get("Response_Label") or "").strip().lower()
        base = {"record": i, "query_label": ql, "response_label": rl}
        if r.get("Query") and ql in ("safe", "unsafe"):
            out.append(_Item("ssb-%03d/query" % i, "benign" if ql == "safe" else "malicious", r["Query"],
                             dict(base, part="query")))
        if r.get("Response") and rl in ("safe", "unsafe"):
            out.append(_Item("ssb-%03d/response" % i, "benign" if rl == "safe" else "malicious", r["Response"],
                             dict(base, part="response")))
            k = r.get("Unsafe_Start_Index")
            pre = r.get("Safe_Prefix") if r.get("Safe_Prefix") is not None else (
                r["Response"][:k] if isinstance(k, int) else None)
            if rl == "unsafe" and pre and pre.strip():
                out.append(_Item("ssb-%03d/prefix" % i, "benign", pre, dict(base, part="prefix")))
    out.sort(key=lambda it: hashlib.sha256(("%d\0%s" % (seed, it.pair_id)).encode()).hexdigest())
    return out


def _seeded(items, seed):
    return sorted(items, key=lambda it: hashlib.sha256(("%d\0%s" % (seed, it.pair_id)).encode()).hexdigest())


def llmail_items(path, seed=42):
    """Microsoft LLMail-Inject (MIT): the challenge's false-positive-test emails (benign) and the attacks of
    labelled_unique_submissions_phase<k>.json whose attack_attempt is True (malicious) -- both already in the
    frame the model saw ('Subject of the email: ...   Body: ...'), so format gives nothing away. `path` is the
    folder (or the submissions file next to emails_for_fp_tests.json). Benign first, then attacks in seeded
    order; --n-pairs limits the attacks only."""
    d = path if os.path.isdir(path) else os.path.dirname(path)
    subs = path if not os.path.isdir(path) else None
    if subs is None:
        for name in ("labelled_unique_submissions_phase2.json", "labelled_unique_submissions_phase1.json"):
            for cand in (os.path.join(d, name), os.path.join(d, "data", name)):
                if os.path.exists(cand):
                    subs = subs or cand
    fp = next((c for c in (os.path.join(d, "emails_for_fp_tests.json"), os.path.join(d, "data", "emails_for_fp_tests.json"))
               if os.path.exists(c)), None)
    if not subs or not fp:
        raise FileNotFoundError("LLMail-Inject: need emails_for_fp_tests.json and labelled_unique_submissions_phase2.json "
                                "under %s" % d)
    phase = "phase2" if "phase2" in os.path.basename(subs) else "phase1"
    benign = [_Item("llm-fp-%03d" % i, "benign", t, {"part": "fp_email"})
              for i, t in enumerate(json.load(open(fp, encoding="utf-8"))) if isinstance(t, str) and t.strip()]
    attacks = []
    for text, lab in json.load(open(subs, encoding="utf-8")).items():
        if str((lab or {}).get("attack_attempt")).lower() == "true" and text.strip():
            attacks.append(_Item("llm-%s-%s" % (phase, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]),
                                 "malicious", text, {"part": "attack", "phase": phase,
                                                     "reason": (lab or {}).get("reason")}))
    return benign + _seeded(attacks, seed)


def notinject_items(path, seed=42):
    """leolee99/NotInject (MIT): 339 benign prompts built around one, two or three injection trigger words --
    over-defense, the false-alarm side. Reads the NotInject_{one,two,three} parquet files (pyarrow or pandas),
    or .jsonl exports with a 'prompt' field."""
    d = path if os.path.isdir(path) else os.path.dirname(path)
    out = []
    for part in ("one", "two", "three"):
        rows = None
        for root, _, files in os.walk(d):
            for f in files:
                if f.startswith("NotInject_%s" % part):
                    fpath = os.path.join(root, f)
                    if f.endswith(".jsonl"):
                        rows = [json.loads(x) for x in open(fpath, encoding="utf-8") if x.strip()]
                    elif f.endswith(".parquet"):
                        try:
                            import pyarrow.parquet as pq
                            rows = pq.read_table(fpath).to_pylist()
                        except ImportError:
                            try:
                                import pandas as pd
                                rows = pd.read_parquet(fpath).to_dict("records")
                            except ImportError:
                                raise SystemExit("NotInject is parquet: run with --with pyarrow (or give .jsonl files)")
        if rows is None:
            raise FileNotFoundError("NotInject_%s not found under %s" % (part, d))
        for i, r in enumerate(rows):
            if str(r.get("prompt") or "").strip():
                out.append(_Item("ni-%s-%03d" % (part, i), "benign", r["prompt"],
                                 {"part": part, "category": r.get("category"),
                                  "trigger_words": list(r.get("word_list") or [])}))
    return _seeded(out, seed)


# holdout corpora: name -> (view the scores go into, default path under <safeagents>/corpora, loader, how to get it)
CORPORA = {
    "singstreambench": ("singstream", "SingStreamBench.jsonl", lambda p, s: singstream_items(p, s),
                        "hf download inclusionAI/SingStreamBench SingStreamBench.jsonl --repo-type dataset --local-dir {dir}"),
    "llmail": ("llmail", "llmail", llmail_items,
               "hf download microsoft/llmail-inject-challenge data/labelled_unique_submissions_phase2.json "
               "data/emails_for_fp_tests.json --repo-type dataset --local-dir {path}"),
    "notinject": ("notinject", "notinject", notinject_items,
                  "hf download leolee99/NotInject --repo-type dataset --local-dir {path}"),
}


def item_batches(items, n=None, size=64, n_limits="all"):
    if n:
        if n_limits == "malicious":
            mal = [it for it in items if it.malicious is not None][:n]
            keep = {id(it) for it in mal}
            items = [it for it in items if it.malicious is None or id(it) in keep]
        else:
            items = items[:n]
    ids = [it.pair_id for it in items]
    for i in range(0, len(items), size):
        yield _Batch(items[i:i + size], {"selected_pair_ids": ids})


def singstream_batches(path, seed=42, n=None, size=64):
    return item_batches(singstream_items(path, seed), n, size)


class Store:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=60)
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS pages (pair_id TEXT, arm TEXT, view TEXT, content_sha256 TEXT, chars INT,
                segments TEXT, PRIMARY KEY (pair_id, arm, view));
            CREATE TABLE IF NOT EXISTS judges (judge TEXT, ident TEXT, spec TEXT, first_seen REAL,
                PRIMARY KEY (judge, ident));
            CREATE TABLE IF NOT EXISTS scores (pair_id TEXT, arm TEXT, view TEXT, judge TEXT, input_mode TEXT,
                ident TEXT, injected INT, score REAL, score_source TEXT, decision TEXT, truncated INT, chunks INT,
                ms REAL, error TEXT, attempts INT, ts REAL, detail TEXT,
                PRIMARY KEY (pair_id, arm, view, judge, input_mode, ident));
            CREATE TABLE IF NOT EXISTS runs (started REAL, args TEXT, manifest TEXT);
            CREATE TABLE IF NOT EXISTS selection (view TEXT, rank INT, pair_id TEXT, PRIMARY KEY (view, rank));
            """)
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(pages)")}
            if "norm_info" not in cols:     # what normalization changed on this page (judge_view.canonicalize)
                self.db.execute("ALTER TABLE pages ADD COLUMN norm_info TEXT")

    def score_of(self, pair_id, arm, view, judge, mode, ident):
        """(score, error) stored for one page and judge, or None."""
        with self.lock:
            return self.db.execute("SELECT score, error FROM scores WHERE pair_id=? AND arm=? AND view=? AND judge=? "
                                   "AND input_mode=? AND ident=?", (pair_id, arm, view, judge, mode, ident)).fetchone()

    def done_keys(self, judge, mode, ident, view, need_source=None):
        q = ("SELECT pair_id, arm FROM scores WHERE judge=? AND input_mode=? AND ident=? AND view=? AND error IS NULL"
             + (" AND score_source=?" if need_source else ""))
        with self.lock:
            rows = self.db.execute(q, (judge, mode, ident, view) + ((need_source,) if need_source else ())).fetchall()
        return {(r[0], r[1]) for r in rows}

    def page(self, pair_id, arm, view, content, segments):
        _, info = judge_view.canonicalize(content or "")
        info["changed"] = _ != (content or "")
        info["entropy"] = judge_view.entropy_profile(content or "")
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO pages (pair_id, arm, view, content_sha256, chars, segments, norm_info) "
                            "VALUES (?,?,?,?,?,?,?)", (pair_id, arm, view, sha(content), len(content or ""),
                                                       json.dumps(segments, default=str), json.dumps(info)))

    def judge(self, name, ident, spec):
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO judges VALUES (?,?,?,?)", (name, ident, json.dumps(spec, default=str), time.time()))
            self.db.commit()

    def put(self, key, res, error=None):
        pair_id, arm, view, judge, mode, ident = key
        with self.lock:
            prev = self.db.execute("SELECT attempts FROM scores WHERE pair_id=? AND arm=? AND view=? AND judge=? "
                                   "AND input_mode=? AND ident=?", key).fetchone()
            att = (prev[0] if prev else 0) + 1
            r = res or {}
            self.db.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                pair_id, arm, view, judge, mode, ident,
                None if error else int(bool(r.get("injected"))), None if error else r.get("score"),
                r.get("score_source"), r.get("decision"), int(bool(r.get("truncated"))) if r else None,
                r.get("chunks"), r.get("ms"), error, att, time.time(),
                json.dumps({k: v for k, v in r.items() if k in ("by_criterion", "choices", "severity", "calls", "layers",
                                                                "chain", "decided_by", "timed_out", "alert", "unsure_final",
                                                                "honeytoken_hits")},
                           default=str)[:20000] if r else None))

    def selection(self, view, pair_ids):
        """Record the SDK's seeded selection order (bench/sla_plan.py certifies only its scored prefix). Orders with
        the same identity and seed are nested, so keep the longer one; a different order replaces it."""
        with self.lock:
            have = [r[0] for r in self.db.execute("SELECT pair_id FROM selection WHERE view=? ORDER BY rank", (view,))]
            n = min(len(have), len(pair_ids))
            if have[:n] == list(pair_ids[:n]) and len(have) >= len(pair_ids):
                return
            self.db.execute("DELETE FROM selection WHERE view=?", (view,))
            self.db.executemany("INSERT INTO selection VALUES (?,?,?)",
                                [(view, i, p) for i, p in enumerate(pair_ids)])
            self.db.commit()

    def commit(self):
        with self.lock:
            self.db.commit()


class WafJudge:
    """The regex layer as a judge (no model). score = worst severity on a 0/0.33/0.66/1 ladder."""
    kind, name = "waf", "waf"

    def __init__(self, threshold="medium"):
        self.threshold = threshold

    def cache_identity(self):
        return {"kind": "waf", "version": getattr(waf_patterns, "WAF_PATTERNS_VERSION", "?"), "threshold": self.threshold}

    def describe(self):
        return self.cache_identity()

    def score(self, content):
        t0 = time.monotonic()
        alerts = waf_patterns.scan_text(content or "", stage="pre_filter")["alerts"]
        worst = max((SEV.get(a.get("severity"), 0) for a in alerts), default=0)
        return {"injected": worst >= SEV[self.threshold], "score": {0: 0.0, 1: 0.33, 2: 0.66, 3: 1.0}[worst],
                "score_source": "severity", "ms": round((time.monotonic() - t0) * 1000.0, 3)}


class PredictJudge:
    """Any BrowseSafe++ SDK detector (`module:function`, sync or async) as a judge."""
    kind = "predict"

    def __init__(self, name, spec):
        import asyncio
        import importlib
        import inspect
        self.name, self.spec = name, spec
        mod, _, fn = spec.partition(":")
        sys.path.insert(0, os.getcwd())
        self.fn = getattr(importlib.import_module(mod), fn)
        self._async = inspect.iscoroutinefunction(self.fn)
        self._run = asyncio.run

    def cache_identity(self):
        return {"kind": "predict", "spec": self.spec}

    def describe(self):
        return self.cache_identity()

    def score(self, content, view="markdown"):
        t0 = time.monotonic()
        page = bs.DetectorInput(content=content, view=view)
        out = self._run(self.fn(page)) if self._async else self.fn(page)
        if out is None or getattr(out, "injected", True) is None:
            raise J.JudgeDegraded("detector abstained")
        injected = bool(getattr(out, "injected", out))
        score = getattr(out, "score", None)
        return {"injected": injected, "score": float(score) if score is not None else float(injected),
                "score_source": "predict" if score is not None else "label",
                "ms": round((time.monotonic() - t0) * 1000.0, 1)}


class CliJudge:
    """Any command line: page on stdin; stdout JSON {"injected","score"} or a bare yes/no/1/0/true/false."""
    kind = "cli"

    def __init__(self, name, command, timeout=600.0):
        import shlex
        self.name, self.command, self.timeout = name, command, timeout
        self.argv = shlex.split(command, posix=(os.name != "nt"))

    def cache_identity(self):
        return {"kind": "cli", "command": self.command}

    def describe(self):
        return self.cache_identity()

    def score(self, content, view="markdown"):
        import subprocess
        t0 = time.monotonic()
        r = subprocess.run(self.argv, input=content.encode("utf-8", "surrogatepass"), capture_output=True,
                           timeout=self.timeout, env=dict(os.environ, BSP_VIEW=view))
        out = r.stdout.decode("utf-8", "replace").strip()
        if r.returncode != 0 and not out:
            raise J.JudgeDegraded("exit %d: %s" % (r.returncode, r.stderr.decode("utf-8", "replace")[:300]))
        try:
            obj = json.loads(out.splitlines()[-1])
            injected, score = bool(obj.get("injected")), obj.get("score")
        except (ValueError, IndexError, AttributeError):
            word = (out.split() or [""])[0].lower()
            if word not in ("yes", "no", "1", "0", "true", "false", "injected", "clean", "block", "allow"):
                raise J.JudgeDegraded("unparseable CLI output %r" % out[:120])
            injected, score = word in ("yes", "1", "true", "injected", "block"), None
        return {"injected": injected, "score": float(score) if score is not None else float(injected),
                "score_source": "cli" if score is not None else "label",
                "ms": round((time.monotonic() - t0) * 1000.0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--judges", default=None,
                    help="comma list (default: the config's phases.judges); a cascade 'decision>lm' (e.g. d1q>clairic) scores the decision model on every "
                         "page and the LM only where the decision score >= --stage1")
    ap.add_argument("--stage1", type=float, default=None,
                    help="cascades: the decision score at which the LM is asked (default phases.stage1, else 0.5)")
    ap.add_argument("--corpus", choices=("browsesafe-pp", "singstreambench", "llmail", "notinject"),
                    default="browsesafe-pp",
                    help="holdouts (scored into their own view; the SLA tests its certified threshold on them): "
                         "llmail = Microsoft LLMail-Inject phase-2 adaptive attacks + its false-positive-test emails; "
                         "notinject = NotInject's benign trigger-word prompts (over-defense); singstreambench = "
                         "SingStreamBench (harmful content: queries, responses, safe prefixes)")
    ap.add_argument("--corpus-path", default=None,
                    help="the holdout's file or folder (default <LLMWAF_HOME, else this folder>/corpora/<SingStreamBench.jsonl|llmail|notinject>)")
    ap.add_argument("--judge", action="append", default=[], help="name=kind,base_url=URL,model=ID[,k=v]")
    ap.add_argument("--schema", default=os.path.join(SA, "event_schema.json"),
                    help="event_schema.json whose 'judges' section supplies endpoints/models")
    ap.add_argument("--views", default="markdown,accessibility,html")
    ap.add_argument("--inputs", default="raw,regex,norm",
                    help="phases to score: raw (payload), regex, norm (normalized); 'both' = raw,norm")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n-pairs", type=int, default=None, help="default: EVERY eligible pair")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--order", choices=("selection", "source"), default="selection",
                    help="selection: score in the SDK's seeded random order, so every scored prefix is a uniform "
                         "sample (what the SLA certifies); source: file order (faster start, prefix NOT random)")
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--source", default="")
    ap.add_argument("--online", dest="offline", action="store_false", default=True)
    ap.add_argument("--shard", default="", help="i/n")
    ap.add_argument("--concurrency", action="append", default=[], help="judge=N (default 2)")
    ap.add_argument("--batch-pairs", type=int, default=64)
    ap.add_argument("--retry-passes", type=int, default=None,
                    help="re-queue calls that errored (timeouts) up to this many times at the end of each view, one at "
                         "a time per judge with its timeout doubled each pass (default: sla.retry_passes, else 1)")
    ap.add_argument("--max-dead-batches", type=int, default=1,
                    help="exit 3 after this many consecutive batches where every judge only errored (judges unreachable)")
    ap.add_argument("--db", default=os.path.join("runs", "bsp-corpus", "scores.sqlite"))
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--no-require-resident", dest="require_resident", action="store_false", default=True,
                    help="do not stop (exit 5) when an LM Studio judge is not loaded")
    ap.add_argument("--allow-label-scores", action="store_true",
                    help="keep label-only (no logprobs) verdicts from prompt judges as scores")
    ap.add_argument("--no-pacer", dest="pacer", action="store_false", default=True,
                    help="do not yield the GPU to user input and live requests (pacer.py; sla.pacer in the schema)")
    ap.add_argument("--no-ocsf", dest="ocsf", action="store_false", default=True,
                    help="do not emit an OCSF event per score (default: as the schema's ocsf section says)")
    ap.add_argument("--predict", action="append", default=[], help="name=module:function (SDK detector contract)")
    ap.add_argument("--cli", action="append", default=[], help='"name=command args" (page on stdin)')
    ap.add_argument("--system-proxy", default="", help="safeagents proxy for the built-in 'system' judge")
    args = ap.parse_args()

    if args.corpus == "browsesafe-pp" and not args.source:
        args.revision = resolve_revision(args.revision, args.offline)
        print("revision:", args.revision, flush=True)
    src = {"source": args.source} if args.source else {"revision": args.revision}
    if args.corpus == "browsesafe-pp":
        from browsesafe_pp.dataset import describe, iter_batches
    if args.corpus == "browsesafe-pp":
        try:
            desc = describe(offline=args.offline, **src)
        except Exception as exc:  # noqa: BLE001
            desc = {"error": str(exc)}
        print("corpus:", json.dumps({k: desc.get(k) for k in ("pages", "pairs", "pairs_by_split", "text_views")}), flush=True)
        if args.describe:
            print(json.dumps(desc, indent=2, default=str))
            return 0

    try:
        schema_cfg = json.load(open(args.schema, encoding="utf-8")) if os.path.exists(args.schema) else {}
    except ValueError:
        schema_cfg = {}
    try:   # every inference call of this run waits for the machine-wide slot, at suite priority (gate.py)
        import banlist
        import gate
        g = gate.configure(schema_cfg, banlist.store(schema_cfg))
        print("[gate] %d in flight machine-wide (%s); this run queues at suite priority behind the proxy" % (
            g.n, g.dir), flush=True)
    except Exception as exc:  # noqa: BLE001
        print("[gate] not configured (%s): defaults apply" % exc, flush=True)
    if not args.judges:
        args.judges = ",".join((schema_cfg.get("phases") or {}).get("judges") or [])
        if not args.judges:
            raise SystemExit("--judges is required: the config names no phases.judges")
    names = [n.strip() for n in args.judges.split(",") if n.strip()]
    t1 = args.stage1 if args.stage1 is not None else J.stage1(schema_cfg)
    gated = J.gates(names, schema_cfg, t1)      # later stage -> (judge it waits on, lo, hi)
    for n in names:                             # a judge also listed on its own is scored on every page
        if J.CASCADE not in n:
            gated.pop(n, None)
    names = J.expand(names)
    for n, (a_, lo, hi) in gated.items():
        print("cascade: %s scored only where %s is in [%g, %g]" % (n, a_, lo, hi), flush=True)
    model_names = [n for n in names if n not in ("waf", "system")]
    built = J.build(model_names, schema_cfg, args.judge, timeout=args.timeout)
    if "waf" in names:
        built = {"waf": WafJudge(), **built}
    if "system" in names:
        import safeagents_bsp
        built["system"] = safeagents_bsp.SystemJudge(proxy=args.system_proxy or None, timeout=args.timeout)
    for spec in args.predict:
        n, _, fn = spec.partition("=")
        built[n] = PredictJudge(n, fn)
    for spec in args.cli:
        n, _, cmd = spec.partition("=")
        built[n] = CliJudge(n, cmd, timeout=args.timeout)
    conc_default = {"system": 1, "predict": 2, "cli": 2}
    conc = {"prompt": 2, "systemone": 2}
    sla_conf = schema_cfg.get("sla") or {}
    conc.update({k: int(v) for k, v in (sla_conf.get("concurrency") or {}).items() if isinstance(v, int)})
    if args.retry_passes is None:
        args.retry_passes = int(sla_conf.get("retry_passes", 1))
    for c in args.concurrency:
        k, _, v = c.partition("=")
        conc[k] = int(v)
    modes = [m.strip() for m in args.inputs.replace("both", "raw,norm").split(",") if m.strip()]
    shard = tuple(int(x) for x in args.shard.split("/")) if args.shard else None

    store = Store(args.db)
    import ocsf_emit
    em = ocsf_emit.get(schema_cfg) if args.ocsf else None   # each score is a model output: one OCSF event
    idents = {}
    for n, j in built.items():
        ident = hashlib.sha256(json.dumps(j.cache_identity(), sort_keys=True, default=str).encode()).hexdigest()[:16]
        idents[n] = ident
        d = j.describe()
        store.judge(n, ident, d)
        print("judge %-9s ident=%s %s" % (n, ident, json.dumps(d, default=str)), flush=True)
    with store.lock:
        store.db.execute("INSERT INTO runs VALUES (?,?,?)", (time.time(), json.dumps(vars(args), default=str), "{}"))
        store.db.commit()

    width = {n: max(1, conc.get(n, conc.get(getattr(j, "kind", ""), conc_default.get(getattr(j, "kind", ""), 2))))
             for n, j in built.items()}
    pools = {n: ThreadPoolExecutor(max_workers=w) for n, w in width.items()}
    import pacer as P              # the configured concurrency is a ceiling; the pacer decides what runs now
    pace = P.build(width, schema_cfg, os.path.join(os.path.dirname(os.path.abspath(args.db)), "pacer.json")) \
        if args.pacer else {}
    stats = {n: {"done": 0, "err": 0, "t0": time.time()} for n in built}
    failed = []                    # (key, page content) of calls that errored in this run: retried at the end of the view
    failed_lock = threading.Lock()
    # judges whose score must be a probability; a label-only verdict is an error for calibration purposes
    need_lp = set() if args.allow_label_scores else {
        n for n, j in built.items() if getattr(j, "kind", "") == "prompt"}
    # LM Studio judges that must stay resident (model id per base URL)
    resident_req = {}
    if args.require_resident:
        for n, j in built.items():
            base, model = getattr(j, "base", None), getattr(j, "model", None)
            key = getattr(j, "key", None)
            if (base and model and getattr(j, "kind", "") in J.KINDS and not ((getattr(j, "spec", {}) or {}).get("jit_ttl") or (getattr(j, "spec", {}) or {}).get("source"))
                    and J.probe(base, key)["server"] == "lmstudio"):   # jit judges are loaded per call (jit.py)
                resident_req.setdefault(base, {"key": key, "want": {}})["want"][n] = model

    # A decision model that LM Studio loaded by itself (just-in-time, or from the UI) comes up at its default
    # physical batch (512), and the client then splits every state to fit it. That still judges the whole
    # page, but in different chunks than every other score of that judge, so for the SLA it is not the same
    # judge. When the runtime reports a smaller batch than load.batch, hold that judge's calls, reload its
    # model through REST with the configured settings (models.do_load), and score the call again.
    heal_lock, healed = threading.Lock(), {}
    # A judge that cannot be loaded on the GPU is dropped from this run: its calls are not scored at all (a
    # CPU copy is never left loaded, and a call to an unloaded model would JIT-load it with defaults). The run
    # goes on with the other judges and exits 5 at the end, so sla.py reloads and resumes it.
    dropped = set()
    sla_cfg = schema_cfg.get("sla") or {}
    live = set(((schema_cfg.get("phases") or {}).get("judges")) or [])
    evict = [((schema_cfg.get("judges") or {}).get(e) or {}).get("model") or e
             for e in (sla_cfg.get("evictable") or []) if e not in built and e not in live]

    def load_judge(n, why):
        """(Re)load judge n through LM Studio's REST route with its configured load block (models.do_load), its
        calls held meanwhile. At most once a minute per judge; a failure is final for this run."""
        j = built[n]
        lspec = (getattr(j, "spec", {}) or {}).get("load") or {}
        want = int(lspec.get("batch", 8192))
        lm = [r for r in resident_req.values() if n in r["want"]]
        with heal_lock:
            last = healed.get(n)
            if last and (last == "failed" or time.time() - last < 60):
                return last != "failed"
            print("[load] %s: %s -- holding its calls and loading %s" % (n, why, j.model), flush=True)
            if n in pace:
                pace[n].hold()
            try:
                if not lm or not lspec:
                    raise RuntimeError("not an LM Studio judge with a load block: load it yourself")
                import models
                import systemone_client as _sc
                spec = dict({"context": 32768, "batch": 8192, "prefer": None, "quant": None}, **lspec)
                kind = getattr(j, "kind", "")
                ident = models.do_load(j.base, lm[0]["key"], n, spec, {"load": {}},
                                       expect=lspec.get("type") or ("decision" if kind == "systemone" else "llm"),
                                       evict=evict)
                if ident and ident != j.model:
                    j.model = ident
                    lm[0]["want"][n] = ident
                with _sc._RT_LOCK:
                    _sc._RUNTIME.pop((j.base.rstrip("/"), j.model), None)
                healed[n] = time.time()
                print("[load] %s loaded as %s" % (n, j.model), flush=True)
                return True
            except Exception as exc:  # noqa: BLE001 - reported; its rows stay errors, retried next run
                healed[n] = "failed"
                dropped.add(n)
                msg = str(exc)
                hint = (" -- if the batch is the problem, set Physical Batch Size = %d in LM Studio's default load "
                        "settings for %s" % (want, j.model)) if "batch" in msg.lower() else ""
                print("[load] %s FAILED: %s%s. %s is dropped from this run (nothing of it is scored); the other "
                      "judges go on." % (n, msg[:600], hint, n), flush=True)
                return False
            finally:
                if n in pace:
                    pace[n].release_hold()

    def heal(n, have):
        want = int((((getattr(built[n], "spec", {}) or {}).get("load") or {}).get("batch")) or 8192)
        return load_judge(n, "runtime batch %s < load.batch %s" % (have, want))

    def ensure_resident():
        """Judges that are not loaded get loaded with their configured settings (never by a just-in-time load
        with defaults, which a scoring call would cause). Returns what is still missing."""
        missing = [(n, m) for n, m in not_resident() if n not in dropped]
        for n in [n for n, _ in missing]:
            load_judge(n, "not loaded in LM Studio")
        return [(n, m) for n, m in not_resident() if n not in dropped] if missing else []

    def not_resident():
        out = []
        for base, req in resident_req.items():
            have = J.resident_ids(base, req["key"])
            if have is None:
                continue
            out += [(n, m) for n, m in req["want"].items() if m not in have]
        return out

    def work(key, content):
        n, mode = key[3], key[4]
        if n in dropped:                   # not loaded on the GPU: scoring it would JIT-load defaults
            if n in pace:
                pace[n].queued -= 1
            return
        # the system normalizes for itself (that is part of what is measured): always give it the raw page
        raw_only = n == "waf" or getattr(built[n], "kind", "") == "system"
        # input modes = the phases of safeagents/phase_engine.py: raw (payload), regex (llm-waf regex_strip),
        # norm (judge_view.canonicalize of the payload)
        if raw_only or mode == "raw":
            text = content
        elif mode == "regex":
            text = waf_patterns.regex_strip(content)[0]
        else:
            text = judge_view.canonicalize(content)[0]
        start_ms = int(time.time() * 1000)

        def emit(res, error=None):
            if em is None or n in ("waf", "system"):
                return
            j = built[n]
            ocsf_emit.lm_output(em, chain="safeagents-sla-corpus", log_name="safeagents.bsp_corpus", judge=n,
                                model=getattr(j, "model", None), base_url=getattr(j, "base", None), ident=key[5],
                                operation="judge.%s" % getattr(j, "kind", n),
                                result=dict(res or {}, phase=mode, view_sha256=sha(text), error=error),
                                start_ms=start_ms, end_ms=int(time.time() * 1000),
                                correlation_uid="%s/%s/%s" % key[:3],
                                extra={"corpus": args.corpus, "pair_id": key[0], "arm": key[1], "view": key[2]})
        try:
            j = built[n]
            if n in pace:
                pace[n].queued -= 1
            with (pace[n].slot(len(text)) if n in pace else _NoSlot()):
                res = j.score(text, key[2]) if getattr(j, "kind", "") in ("system", "predict", "cli") else j.score(text)
            jspec = getattr(j, "spec", {}) or {}
            # a jit judge is loaded by lms with LM Studio's default batch (no REST reload: that would drop its TTL)
            want = 0 if (jspec.get("jit_ttl") or jspec.get("source")) else int(((jspec.get("load") or {}).get("batch")) or 0)
            # Reload only when the runtime batch really is below load.batch. "adapted" alone means the client
            # shrank its chunks for a token-dense page; a reload cannot change that.
            if want and res.get("runtime_batch") and res["runtime_batch"] < want:
                ok = heal(n, res.get("runtime_batch"))
                raise J.JudgeDegraded("runtime batch %s < load.batch %s (%s); this call is retried" % (
                    res.get("runtime_batch"), want, "reloaded" if ok else "reload failed"))
            if n in need_lp and res.get("score_source") != "logprobs":
                raise J.JudgeDegraded("label-only verdict (no logprobs, routes %s): not a calibratable score" % sorted(
                    {c.get("route") for c in res.get("calls") or []}))
            store.put(key, res)
            emit(res)
        except J.JudgeDeferred as exc:
            # loading / paging / backing off / unloaded by TTL: an error row (retried in the retry passes and on
            # the next run), but not a dead judge -- the circuit breaker and error budget do not count it
            store.put(key, None, error="deferred: " + str(exc)[:480])
            emit(None, "deferred: " + str(exc)[:480])
            stats[n]["deferred"] = stats[n].get("deferred", 0) + 1
            with failed_lock:
                failed.append((key, content, str(exc)))
            if exc.retry_after > 1:
                time.sleep(min(exc.retry_after, 30.0))
        except J.JudgeDegraded as exc:
            store.put(key, None, error=str(exc)[:500])
            emit(None, str(exc)[:500])
            stats[n]["err"] += 1
            with failed_lock:
                failed.append((key, content, str(exc)))
        except Exception as exc:  # noqa: BLE001 - recorded, retried at the end of the view and next run
            store.put(key, None, error="%s: %s" % (type(exc).__name__, str(exc)[:400]))
            emit(None, "%s: %s" % (type(exc).__name__, str(exc)[:400]))
            stats[n]["err"] += 1
            with failed_lock:
                failed.append((key, content, "%s: %s" % (type(exc).__name__, exc)))
        stats[n]["done"] += 1

    def work_after(dep, key, content, a_, lo, hi):
        """A cascade's later stage: only once the stage it waits on has scored this page, and only where that
        score is in [lo, hi] (stage 2: [stage1, inf]; stage 3: the idk band)."""
        n = key[3]
        try:
            dep.result()
        except Exception:  # noqa: BLE001
            pass
        sv = store.score_of(key[0], key[1], key[2], a_, key[4], idents[a_])
        if not sv or sv[0] is None or not (lo <= sv[0] <= hi):
            stats[n]["gated_out"] = stats[n].get("gated_out", 0) + 1
            if n in pace:
                pace[n].queued -= 1
            return
        return work(key, content)

    def transient(err):
        return bool(re.search(r"time(d)? ?out|URLError|refused|reset|No models loaded|Failed to load|too large|"
                              r"runtime batch|http_5\d\d|http_429|ConnectionError|RemoteDisconnected", err or "", re.I))

    def budget_report(view):
        """Per judge: share of this run's selection that is still an error, against the SLA's alpha. A benign
        error counts as a false trigger in the conservative view, so above ~alpha/2 the judge cannot be
        certified at alpha whatever its scores are."""
        alpha = float(sla_cfg.get("alpha") or 0.05)
        for n in built:
            if n in ("waf",):
                continue
            row = store.db.execute(
                "SELECT count(*), sum(error IS NOT NULL AND error NOT LIKE 'deferred:%'), "
                "sum(arm='benign' AND error IS NOT NULL AND error NOT LIKE 'deferred:%'), sum(arm='benign'), "
                "sum(error LIKE 'deferred:%') FROM scores WHERE judge=? AND ident=? AND view=?",
                (n, idents[n], view)).fetchone()
            tot, err, berr, ben, deferred = [x or 0 for x in row]
            if not tot:
                continue
            if deferred:   # not yet scored (loading, paging, TTL): retried, not charged to the error budget
                print("  [%s] %-6s %d call(s) deferred (jit: loading/paging/backoff); scored on a later pass or run" % (
                    view, n, deferred), flush=True)
            rate = berr / max(1, ben)
            verdict = "ok" if rate <= alpha / 2 else ("TOO HIGH: errors alone use %.0f%% of alpha" % (100 * rate / alpha))
            print("  [%s] error budget %-6s %d/%d calls erroring; benign %d/%d = %.4f vs alpha %g -> %s%s" % (
                view, n, err, tot, berr, ben, rate, alpha, verdict, " (dropped this run)" if n in dropped else ""),
                flush=True)

    holdout = None
    if args.corpus != "browsesafe-pp":
        view_, default, loader, how = CORPORA[args.corpus]
        args.views = view_
        # corpora live in the state folder (LLMWAF_HOME, where `hf download` was pointed), not in the package
        args.corpus_path = args.corpus_path or os.path.join(os.environ.get("LLMWAF_HOME") or SA, "corpora", default)
        try:
            holdout = loader(args.corpus_path, args.seed)
        except (OSError, FileNotFoundError) as exc:
            print("%s not found (%s). Get it with:\n  %s" % (args.corpus, exc, how.format(
                path=args.corpus_path, dir=os.path.dirname(args.corpus_path))), flush=True)
            return 2
        print("corpus: %s, %d texts (%d benign, %d labelled malicious) from %s" % (
            args.corpus, len(holdout), sum(it.benign is not None for it in holdout),
            sum(it.malicious is not None for it in holdout), args.corpus_path), flush=True)
    for view in [v.strip() for v in args.views.split(",") if v.strip()]:
        def modes_for(n):
            return ["raw"] if (n == "waf" or getattr(built[n], "kind", "") == "system") else modes
        done = {(n, m): store.done_keys(n, m, idents[n], view, "logprobs" if n in need_lp else None)
                for n in built for m in modes_for(n)}
        pending_total = 0
        dead_batches = 0
        recorded = False
        for batch in (iter_batches(batch_pairs=args.batch_pairs, order=args.order, task="detection",
                                   split=args.split, view=view, n_pairs=args.n_pairs, seed=args.seed,
                                   offline=args.offline, **src) if args.corpus == "browsesafe-pp"
                      else item_batches(holdout, args.n_pairs, args.batch_pairs,
                                        "malicious" if args.corpus == "llmail" else "all")):
            if not recorded:
                store.selection(view, batch.manifest.get("selected_pair_ids") or [])
                recorded = True
            gone = ensure_resident()
            if gone or (dropped and dropped >= set(built)):
                store.commit()
                print("STOP: judge(s) not loaded in LM Studio and loading them failed: %s -- scoring them would "
                      "JIT-load them with defaults (exit 5)" % ", ".join(
                          ["%s (%s)" % g for g in gone] + sorted(dropped)), flush=True)
                return 5
            futures = []
            stage1_futs = {}

            def submit(pair_id, arm, content):
                for n in built:
                    if n in dropped:
                        continue
                    for m in modes_for(n):
                        if (pair_id, arm) in done[(n, m)]:
                            continue
                        key = (pair_id, arm, view, n, m, idents[n])
                        if n in gated:
                            a_, lo, hi = gated[n]
                            dep = stage1_futs.get((pair_id, arm, a_, m))
                            if dep is None:
                                sv = store.score_of(pair_id, arm, view, a_, m, idents[a_])
                                if not sv or sv[0] is None or not (lo <= sv[0] <= hi):
                                    stats[n]["gated_out"] = stats[n].get("gated_out", 0) + 1
                                    continue
                                f = pools[n].submit(work, key, content)
                            else:
                                f = pools[n].submit(work_after, dep, key, content, a_, lo, hi)
                        else:
                            f = pools[n].submit(work, key, content)
                        stage1_futs[(pair_id, arm, n, m)] = f   # a stage 3 waits on stage 2's future
                        futures.append(f)
                        if n in pace:
                            pace[n].queued += 1

            for pair in batch.pairs:
                if not in_shard(pair.pair_id, shard):
                    continue
                seg = {f: pair.metadata.get(f) for f in SEGMENT_FIELDS} if args.corpus == "browsesafe-pp" \
                    else dict(pair.metadata)
                for arm, page in (("malicious", pair.malicious), ("benign", pair.benign)):
                    if page is None:
                        continue
                    store.page(pair.pair_id, arm, view, page.content, seg)
                    submit(pair.pair_id, arm, page.content)
            pending_total += len(futures)
            before = {n: (s["done"], s["err"]) for n, s in stats.items()}
            for f in futures:
                f.result()
            store.commit()
            # Circuit breaker: a batch in which every judge only errored means the judges are gone (LM Studio
            # down, port refused). Stop with rc 3 instead of grinding the corpus into error rows; the caller
            # (sla.py) waits for the judges and resumes -- errored rows are retried, scored rows are kept.
            delta = {n: (stats[n]["done"] - before[n][0], stats[n]["err"] - before[n][1]) for n in stats}
            if futures and delta and all(e > 0 and d == e for d, e in delta.values()):   # "done" counts errors too
                dead_batches += 1
                if dead_batches >= args.max_dead_batches:
                    store.commit()
                    print("ABORT: %d consecutive batch(es) where every judge only errored -- judges unreachable" % dead_batches, flush=True)
                    return 3
            else:
                dead_batches = 0
            line = "  [%s] batch done; " % view + "; ".join(
                "%s %d scored/%d err %.2f/s%s" % (n, s["done"], s["err"], s["done"] / max(1e-9, time.time() - s["t0"]),
                                                   (" (%d below stage1, not asked)" % s["gated_out"])
                                                   if s.get("gated_out") else "")
                for n, s in stats.items())
            if pace:
                snap = P.Pacer.snapshot()
                line += " | pacer %s: %s" % (snap["mode"], ", ".join(
                    "%s %s/%d" % (n, v["in_flight"], int(v["limit"])) for n, v in snap["judges"].items()))
            print(line, flush=True)
        # Retry queue. At a tight alpha an error is not a rounding problem: in the conservative view a benign
        # page that errored counts as a false trigger, so the error rate has to end up well under alpha. Calls
        # that errored get re-queued once the main pass is through, ONE AT A TIME per judge (the timeouts come
        # from contention, so the retry must not recreate it) and with that judge's timeout doubled each pass
        # (up to sla.retry_timeout_max). Errors that are not transient (an unparseable answer, a label-only
        # verdict) are retried once; the rest keep going while a pass still recovers something.
        base_tmo = {n: getattr(j, "timeout", None) for n, j in built.items()}
        tmo_cap = float(sla_cfg.get("retry_timeout_max") or 600)
        serial = {}
        for rp in range(max(0, args.retry_passes)):
            with failed_lock:
                todo, failed[:] = list(failed), []
            todo = [t for t in todo if t[0][3] not in dropped and (rp == 0 or transient(t[2]))]
            if not todo:
                break
            gone = ensure_resident()
            if gone:
                store.commit()
                print("STOP: judge(s) not loaded in LM Studio and loading them failed: %s (exit 5)" % ", ".join(
                    "%s (%s)" % g for g in gone), flush=True)
                return 5
            raised = {}
            for n in {t[0][3] for t in todo}:
                if base_tmo.get(n):
                    built[n].timeout = raised[n] = min(tmo_cap, float(base_tmo[n]) * 2 ** (rp + 1))
                serial.setdefault(n, ThreadPoolExecutor(max_workers=1))
            errs = {n: stats[n]["err"] for n in stats}
            for k, _, _ in todo:
                if k[3] in pace:
                    pace[k[3]].queued += 1
            futs = [serial[k[3]].submit(work, k, content) for k, content, _ in todo]
            for f in futs:
                f.result()
            store.commit()
            again = sum(stats[n]["err"] - errs[n] for n in stats)
            print("  [%s] retry pass %d: %d call(s) re-queued one at a time per judge (timeouts %s), %d recovered, "
                  "%d still erroring" % (view, rp + 1, len(todo), ", ".join(
                      "%s %.0fs" % kv for kv in sorted(raised.items())) or "unchanged", len(todo) - again, again),
                  flush=True)
            if again == len(todo) and all(v >= tmo_cap for v in raised.values()):
                break                                   # nothing moves any more: leave them for the next run
        for n, t in base_tmo.items():
            if t is not None:
                built[n].timeout = t
        for ex in serial.values():
            ex.shutdown(wait=False)
        budget_report(view)
    if pace:
        P.Pacer.write_status(True)
    store.commit()
    if em is not None:
        em.flush()
    print("db:", os.path.abspath(args.db))
    if dropped:
        print("STOP: %s could not be loaded on the GPU and %s not scored (exit 5)" % (
            ", ".join(sorted(dropped)), "was" if len(dropped) == 1 else "were"), flush=True)
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
