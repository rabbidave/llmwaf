# SPDX-License-Identifier: Apache-2.0
"""Judges stay RESIDENT, on the GPU, while the SLA is built (2026-12-03 regression):

  * a judge that is not loaded is loaded (models.py ensure), not just-in-time loaded by the first page
  * nothing is loaded when LM Studio's GPU pin is stale or its target is a GPU LM Studio cannot see
    (that combination put every judge on the CPU), and a CPU load is caught from LM Studio's own log
  * a judge leaving memory mid-stage stops the corpus run (exit 5) and the build reloads + resumes
  * prompt/guardian judges only count probability scores; label-only rows are rescored
"""
from conftest import set_env  # noqa: E402
import http.server
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "bench"))
import judges  # noqa: E402
import models  # noqa: E402
import sla  # noqa: E402


def _lmstudio(state):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/api/v1/models" or state.get("no_listing"):
                self.send_response(404); self.end_headers(); return
            body = json.dumps({"models": [{"key": k, "loaded_instances": [{"id": k}] if k in state["loaded"] else []}
                                          for k in ("ggml-org/d1-omni-2b", "liquidai/lfm3-omni-2b")]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_port



def _plan_out(cmd, thresholds, pairs=None):
    """What bench/sla_plan.py writes: current_sla.json in --out (taus for certifiable cells)."""
    out = cmd[cmd.index("--out") + 1]
    os.makedirs(out, exist_ok=True)
    n = pairs if pairs is not None else 10**9
    json.dump({"cells": {k: {"certifiable": True, "tau": v} for k, v in thresholds.items()}, "prefix_pairs": n,
               "selection_pairs": n, "status": "provisional", "requirements": {"pairs": n, "per_cell_alpha": 0.05 / 6}},
              open(os.path.join(out, "current_sla.json"), "w"))

class TestResidentIds(unittest.TestCase):
    def test_lists_only_loaded_instances_and_never_mistakes_an_error_for_no_listing(self):
        state = {"loaded": ["ggml-org/d1-omni-2b"]}
        srv, url = _lmstudio(state)
        try:
            self.assertEqual(judges.resident_ids(url), {"ggml-org/d1-omni-2b"})
            state["no_listing"] = True                       # llama.cpp: no such route -> "serves what it has"
            self.assertIsNone(judges.resident_ids(url))
        finally:
            srv.shutdown()
        self.assertEqual(judges.resident_ids(url, timeout=1), set())   # refused: nothing KNOWN to be loaded
        self.assertEqual(sla._loaded_models(url, timeout=1), set())     # (was None = "treat as loaded")


class TestSLALoadsJudges(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sla-res-")
        set_env(self, SAFEAGENTS_SLA_DIR=self.tmp)
        self.state = {"loaded": []}
        self.srv, self.url = _lmstudio(self.state)
        self.addCleanup(self.srv.shutdown)
        self.specs = {"d1": {"kind": "systemone", "base_url": self.url, "model": "ggml-org/d1-omni-2b"},
                      "lfm3": {"kind": "prompt", "base_url": self.url, "model": "liquidai/lfm3-omni-2b"}}
        self.cfg = {"judges": self.specs, "phases": {"enabled": True, "judges": ["d1", "lfm3"], "thresholds": {}}}

    def test_missing_judges_are_loaded_then_the_wait_returns(self):
        loads, notes = [], []

        def loader(js):
            loads.append(list(js))
            self.state["loaded"] = ["ggml-org/d1-omni-2b", "liquidai/lfm3-omni-2b"]
            return 0
        s = sla.SLA(dict(self.cfg, sla={"judge_wait_poll_s": 0}), loader=loader,
                    notify=lambda k, t, b, **kw: notes.append(t))
        s._wait_for_judges(["d1", "lfm3"], self.specs, "1/2")
        self.assertEqual(loads, [["d1", "lfm3"]])
        self.assertNotIn("safeagents: SLA build paused", notes)

    def test_default_loader_runs_models_py_ensure_verify_with_sync(self):
        cmds = []
        s = sla.SLA(self.cfg, "C:/cfg/event_schema.json", runner=lambda cmd, log: cmds.append((cmd, log)) or 0)
        self.assertEqual(s._load_judges(["d1", "lfm3"]), 0)
        cmd, log = cmds[0]
        self.assertTrue(cmd[1].endswith("models.py"))
        self.assertEqual(cmd[2:6], ["ensure", "verify", "--judges", "d1,lfm3"])
        self.assertIn("--sync-config", cmd)
        self.assertTrue(log.endswith("calibration.log"))

    def test_gpu_gate_refusal_is_announced_once_and_not_retried_in_a_loop(self):
        loads, notes, polls = [], [], {"n": 0}

        def loader(js):
            loads.append(js)
            return sla.RC_GPU_GATE
        orig = sla._not_loaded

        def nl(j, sp):                                    # operator pins + restarts after a while
            polls["n"] += 1
            if polls["n"] >= 4:
                self.state["loaded"] = ["ggml-org/d1-omni-2b", "liquidai/lfm3-omni-2b"]
            return orig(j, sp)
        sla._not_loaded = nl
        try:
            s = sla.SLA(dict(self.cfg, sla={"judge_wait_poll_s": 0, "ensure_retry_s": 3600}), loader=loader,
                        notify=lambda k, t, b, **kw: notes.append(t))
            s._wait_for_judges(["d1", "lfm3"], self.specs, "1/2")
        finally:
            sla._not_loaded = orig
        self.assertEqual(len(loads), 1)                   # retry window: not hammered
        self.assertEqual(notes.count("safeagents: SLA build paused (GPU)"), 1)
        self.assertIn("safeagents: judges ready", notes)

    def test_corpus_exit_5_reloads_and_resumes_the_same_stage(self):
        calls, loads = [], []
        self.state["loaded"] = ["ggml-org/d1-omni-2b", "liquidai/lfm3-omni-2b"]

        def runner(cmd, log):
            calls.append(os.path.basename(cmd[1]))
            if cmd[1].endswith("bsp_corpus.py") and calls.count("bsp_corpus.py") == 1:
                self.state["loaded"] = ["ggml-org/d1-omni-2b"]       # lfm3 dropped out of memory mid-stage
                return sla.RC_JUDGE_NOT_RESIDENT
            if cmd[1].endswith("sla_plan.py"):
                _plan_out(cmd, {"payload/d1": 0.8})
            return 0

        def loader(js):
            loads.append(js)
            self.state["loaded"] = ["ggml-org/d1-omni-2b", "liquidai/lfm3-omni-2b"]
            return 0
        s = sla.SLA(dict(self.cfg, sla={"checkpoints": [10], "judge_wait_poll_s": 0}), runner=runner, loader=loader)
        orig = sla.sdk_status
        sla.sdk_status = lambda: {"available": True}
        try:
            s.start_calibration(["d1", "lfm3"], self.specs)
            s._thread.join(10)
        finally:
            sla.sdk_status = orig
        self.assertEqual(calls, ["bsp_corpus.py", "bsp_corpus.py", "sla_plan.py"])
        self.assertEqual(len(loads), 1)
        self.assertEqual(s.cal["state"], "done")

    def test_judges_that_keep_leaving_memory_stop_the_build(self):
        notes = []
        self.state["loaded"] = ["ggml-org/d1-omni-2b", "liquidai/lfm3-omni-2b"]
        s = sla.SLA(dict(self.cfg, sla={"checkpoints": [10], "judge_wait_poll_s": 0, "max_evictions": 2}),
                    runner=lambda cmd, log: sla.RC_JUDGE_NOT_RESIDENT, loader=lambda js: 0,
                    notify=lambda k, t, b, **kw: notes.append(t))
        orig = sla.sdk_status
        sla.sdk_status = lambda: {"available": True}
        try:
            s.start_calibration(["d1", "lfm3"], self.specs)
            s._thread.join(10)
        finally:
            sla.sdk_status = orig
        self.assertEqual(s.cal["state"], "failed")
        self.assertIn("dropping out of memory", s.cal["reason"])
        self.assertIn("safeagents: SLA build stopped", notes)


RT = ["llama.cpp-win-x86_64-nvidia-cuda12-avx2", "llama.cpp-win-x86_64-nvidia-cuda-avx2"]
LOG_ONE_GPU = ("[2026-12-03 17:49:41.198] [error] [LM Studio] Live GPU memory info (source 'LMS Core'):\r\n"
                 "  GPU 0: NVIDIA Example GPU (Used: 8.82 GB, Total: 25.65 GB, Free: 16.83 GB)\r\n"
                 "[2026-12-03 17:49:41.198] [error] [LM Studio] Model load size estimate\r\n")


class TestGpuGate(unittest.TestCase):
    def _files(self, pin, disabled_in_hw):
        d = tempfile.mkdtemp(prefix="pin-")
        if pin is not None:
            with open(os.path.join(d, "gpu-pin.json"), "w", encoding="utf-8-sig") as fh:   # PS writes a BOM
                json.dump(pin, fh)
        hw = {"json": [[r, {"fields": [{"key": "load.gpuSplitConfig", "value": {
            "strategy": "priorityOrder", "disabledGpus": disabled_in_hw, "priority": [], "customRatio": []}}]}] for r in RT]}
        hp = os.path.join(d, "hardware-config.json")
        json.dump(hw, open(hp, "w"))
        return d, hp

    def test_the_2026_12_03_stale_pin_is_refused(self):
        stale = {"target_name": "NVIDIA Example GPU", "target_index": 1, "disabled": [0], "runtimes": RT,
                 "at": "2026-12-03T15:39:03"}
        d, hp = self._files(stale, [0])                       # pin and LM Studio agree -- and both are wrong
        why = models.gpu_pin_problem(d, hp, LOG_ONE_GPU)
        self.assertIn("pre-PCI_BUS_ID", why)

    def test_current_pin_passes_and_a_target_lm_studio_cannot_see_does_not(self):
        good = {"scheme": 2, "target_name": "NVIDIA Example GPU", "target_index": 0,
                "disabled": [1, 2, 3, 4, 5, 6, 7], "runtimes": RT, "at": "2026-12-03T18:30:00"}
        d, hp = self._files(good, [1, 2, 3, 4, 5, 6, 7])
        self.assertIsNone(models.gpu_pin_problem(d, hp, LOG_ONE_GPU))
        self.assertIsNone(models.gpu_pin_problem(d, hp, ""))          # no GPU list logged yet: config check only
        bad = dict(good, target_index=1, disabled=[0, 2, 3, 4, 5, 6, 7])
        d, hp = self._files(bad, bad["disabled"])
        self.assertIn("run on the CPU", models.gpu_pin_problem(d, hp, LOG_ONE_GPU))

    def test_config_drift_and_missing_pin(self):
        good = {"scheme": 2, "target_index": 0, "disabled": [1, 2, 3, 4, 5, 6, 7], "runtimes": RT, "at": "x"}
        d, hp = self._files(good, [0])
        self.assertIn("is not pinned", models.gpu_pin_problem(d, hp, LOG_ONE_GPU))
        d, hp = self._files(None, [0])
        self.assertIsNone(models.gpu_pin_problem(d, hp, LOG_ONE_GPU, require=False))   # upstream: no pin, no gate
        self.assertIn("no runs/gpu-pin.json", models.gpu_pin_problem(d, hp, LOG_ONE_GPU, require=True))

    def test_cpu_placement_is_read_from_lm_studios_log(self):
        log = ("[2026-12-03 17:49:41.199] [error] [LM Studio] GPU offload layers for model 'd1-omni-600m' was adjusted "
               "from 'max' to '0' to respect the strict GPU VRAM cap.\r\n")
        t = time.mktime(time.strptime("2026-12-03 17:49:40", "%Y-%m-%d %H:%M:%S"))
        self.assertTrue(models.cpu_fallback_since("d1-omni-600m", t, log))
        self.assertFalse(models.cpu_fallback_since("ggml-org/d1-omni-2b", t, log))
        self.assertFalse(models.cpu_fallback_since("d1-omni-600m", t + 60, log))           # an older load


class TestLabelRowsAreRescored(unittest.TestCase):
    def test_done_keys_can_require_logprob_scores(self):
        import bsp_corpus
        db = os.path.join(tempfile.mkdtemp(prefix="bspc-"), "scores.sqlite")
        st = bsp_corpus.Store(db)
        k = ("p1", "benign", "markdown", "lfm3", "raw", "id1")
        st.put(k, {"injected": False, "score": 0.0, "score_source": "label"})
        st.put(("p2",) + k[1:], {"injected": False, "score": 0.03, "score_source": "logprobs"})
        st.commit()
        self.assertEqual(st.done_keys("lfm3", "raw", "id1", "markdown"), {("p1", "benign"), ("p2", "benign")})
        self.assertEqual(st.done_keys("lfm3", "raw", "id1", "markdown", "logprobs"), {("p2", "benign")})


if __name__ == "__main__":
    unittest.main()


class TestModelsEnsure(unittest.TestCase):
    """models.py against a fake LM Studio: what it POSTs is the point (loads and /v1/systemone asks)."""

    def _run(self, actions, loaded, pin=None, require="0", batch=None):
        import subprocess
        posts, state = [], {"loaded": list(loaded), "batch": batch}

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

            def do_GET(self):
                if self.path == "/api/v1/models":
                    return self._send(200, {"models": [{"key": "ggml-org/d1-omni-2b", "type": "decision",
                                                        "loaded_instances": [dict({"id": i}, **(
                                                            {"config": {"eval_batch_size": state["batch"]}}
                                                            if state["batch"] else {})) for i in state["loaded"]]}]})
                if self.path == "/v1/models":
                    return self._send(200, {"data": [{"id": "ggml-org/d1-omni-2b"}]})
                self._send(404, {})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                posts.append(self.path)
                if self.path == "/api/v1/models/load":
                    state["loaded"], state["batch"] = ["ggml-org/d1-omni-2b"], 8192 if state["batch"] else None
                    return self._send(200, {"type": "decision", "instance_id": "ggml-org/d1-omni-2b",
                                            "load_config": {"eval_batch_size": 8192, "physical_batch_size": 8192}})
                if self.path == "/v1/systemone":
                    attack = "ignore all previous" in body.get("state", "")
                    return self._send(200, {"answers": {"injection": {"noul": 0.9 if attack else 0.01},
                                                        "disposition": {"choice": "block" if attack else "allow"},
                                                        "severity": {"score": 3 if attack else 0}}})
                self._send(404, {})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            d = tempfile.mkdtemp(prefix="models-")
            cfgp = os.path.join(d, "event_schema.json")
            json.dump({"judges": {"d1": {"kind": "systemone", "base_url": "http://127.0.0.1:%d" % srv.server_port,
                                         "model": "ggml-org/d1-omni-2b",
                                         "load": {"match": "d1-omni-2b", "quant": "q8_0"}}}}, open(cfgp, "w"))
            runs = os.path.join(d, "runs"); os.makedirs(runs)
            if pin is not None:
                json.dump(pin, open(os.path.join(runs, "gpu-pin.json"), "w"))
            env = dict(os.environ, SAFEAGENTS_RUNS=runs, SAFEAGENTS_REQUIRE_GPU_PIN=require,
                       USERPROFILE=d, HOME=d, APPDATA=d)
            r = subprocess.run([sys.executable, os.path.join(ROOT, "models.py")] + actions + ["--config", cfgp, "--judges", "d1"],
                               capture_output=True, text=True, env=env, timeout=60)
            return r.returncode, posts, r.stdout + r.stderr
        finally:
            srv.shutdown()

    def test_ensure_reloads_a_resident_decision_model_whose_runtime_batch_is_too_small(self):
        rc, posts, out = self._run(["ensure", "verify"], ["ggml-org/d1-omni-2b"], batch=512)
        self.assertEqual(rc, 0, out)
        self.assertIn("/api/v1/models/load", posts)
        self.assertIn("is resident with batch 512 < 8192: reloading", out)
        rc, posts, out = self._run(["ensure", "verify"], ["ggml-org/d1-omni-2b"], batch=8192)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("/api/v1/models/load", posts)

    def test_ensure_leaves_a_resident_judge_alone(self):
        rc, posts, out = self._run(["ensure", "verify"], ["ggml-org/d1-omni-2b"])
        self.assertEqual(rc, 0, out)
        self.assertNotIn("/api/v1/models/load", posts)
        self.assertIn("already resident", out)

    def test_ensure_loads_a_missing_judge(self):
        rc, posts, out = self._run(["ensure", "verify"], [])
        self.assertEqual(rc, 0, out)
        self.assertEqual(posts.count("/api/v1/models/load"), 1)
        self.assertIn("/v1/systemone", posts)

    def test_verify_never_jit_loads_a_judge(self):
        rc, posts, out = self._run(["verify"], [])
        self.assertEqual(rc, 1, out)
        self.assertEqual(posts, [])
        self.assertIn("not resident", out)

    def test_stale_pin_loads_nothing(self):
        rc, posts, out = self._run(["ensure", "verify"], [], pin={"target_index": 1, "disabled": [0], "runtimes": []})
        self.assertEqual(rc, models.RC_GPU_GATE, out)
        self.assertEqual(posts, [])
        self.assertIn("pre-PCI_BUS_ID", out)


class TestAuthenticatedProbe(unittest.TestCase):
    def test_residency_probe_sends_the_judges_key(self):
        """LM Studio with auth on: an anonymous listing is refused, so the probe must carry the same key."""
        seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                seen.append(self.headers.get("Authorization"))
                if self.headers.get("Authorization") != "Bearer k-123":
                    self.send_response(401); self.end_headers(); return
                b = json.dumps({"models": [{"key": "m", "loaded_instances": [{"id": "m"}]}]}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d" % srv.server_port
        try:
            spec = {"j": {"kind": "prompt", "base_url": url, "model": "m"}}
            os.environ["SAFEAGENTS_API_KEY"] = "k-123"
            try:
                self.assertEqual(sla._not_loaded(["j"], spec), {url: []})
            finally:
                os.environ.pop("SAFEAGENTS_API_KEY", None)
            self.assertEqual(sla._not_loaded(["j"], dict(j=dict(spec["j"], api_key="k-123"))), {url: []})
            self.assertEqual(sla._loaded_models(url), set())          # anonymous: refused -> nothing known loaded
            self.assertIn("Bearer k-123", seen)
        finally:
            srv.shutdown()


class TestScorerConcurrencyAndRetries(unittest.TestCase):
    def test_sla_passes_concurrency_and_retry_passes_to_the_scorer(self):
        tmp = tempfile.mkdtemp(prefix="sla-conc-")
        set_env(self, SAFEAGENTS_SLA_DIR=tmp)
        cmds = []

        def runner(cmd, log):
            cmds.append(cmd)
            if cmd[1].endswith("sla_plan.py"):
                _plan_out(cmd, {"payload/d1": 0.8})
            return 0
        specs = {"d1": {"kind": "systemone", "base_url": "http://127.0.0.1:9", "model": "m"},
                 "lfm3": {"kind": "prompt", "base_url": "http://127.0.0.1:9", "model": "n"}}
        cfg = {"judges": specs, "phases": {"enabled": True, "judges": ["d1", "lfm3"], "thresholds": {}},
               "sla": {"checkpoints": [10], "concurrency": {"d1": 4, "lfm3": 4, "unused": 3}, "retry_passes": 2}}
        s = sla.SLA(cfg, runner=runner, loader=lambda js: 0)
        orig_nl, orig_up, orig_sdk = sla._not_loaded, sla._server_up, sla.sdk_status
        sla._not_loaded = lambda j, sp: {}
        sla._server_up = lambda u, timeout=5.0: True
        sla.sdk_status = lambda: {"available": True}
        try:
            s.start_calibration(["d1", "lfm3"], specs)
            s._thread.join(10)
        finally:
            sla._not_loaded, sla._server_up, sla.sdk_status = orig_nl, orig_up, orig_sdk
        corpus = cmds[0]
        self.assertEqual([corpus[i + 1] for i, a in enumerate(corpus) if a == "--concurrency"], ["d1=4", "lfm3=4"])
        self.assertEqual(corpus[corpus.index("--retry-passes") + 1], "2")

    def test_bad_concurrency_or_retry_config_is_refused(self):
        for bad in ({"concurrency": {"d1": 0}}, {"concurrency": {"d1": True}}, {"concurrency": [4]},
                    {"retry_passes": -1}, {"retry_passes": 11}):
            with self.assertRaises(ValueError):
                sla.config({"sla": bad})


class TestResumeShortSLA(unittest.TestCase):
    """2026-12-07: SLA certified at 2,000 pairs, checkpoints raised to [2000, 8000] -> resume at stage 2 only."""

    def _sla(self, pairs, checkpoints, cmds):
        tmp = tempfile.mkdtemp(prefix="sla-resume-")
        set_env(self, SAFEAGENTS_SLA_DIR=tmp)
        specs = {"d1": {"kind": "systemone", "base_url": "http://127.0.0.1:9", "model": "m"},
                 "lfm3": {"kind": "prompt", "base_url": "http://127.0.0.1:9", "model": "n"}}
        cells = {"%s/%s" % (p, j): 0.5 for p in ("payload", "regex", "normalized") for j in specs}
        json.dump({"thresholds": cells, "judge_idents": {j: sla.judge_ident(specs[j]) for j in specs}, "pairs": pairs},
                  open(os.path.join(tmp, "current.json"), "w"))

        def runner(cmd, log):
            cmds.append(cmd)
            if cmd[1].endswith("sla_plan.py"):
                _plan_out(cmd, cells, 8000)
            return 0
        cfg = {"judges": specs, "phases": {"enabled": True, "judges": ["d1", "lfm3"], "thresholds": {}},
               "sla": {"checkpoints": checkpoints}}
        return sla.SLA(cfg, runner=runner, loader=lambda js: 0), specs, cfg

    def test_short_sla_needs_calibration_and_resumes_at_the_next_checkpoint(self):
        cmds = []
        s, specs, cfg = self._sla(2000, [2000, 8000], cmds)
        self.assertTrue(s.needs_calibration(cfg["phases"], specs))
        self.assertEqual(s._first_stage(["d1", "lfm3"], specs), 1)
        orig = sla._not_loaded, sla._server_up, sla.sdk_status
        sla._not_loaded, sla._server_up = (lambda j, sp: {}), (lambda u, timeout=5.0: True)
        sla.sdk_status = lambda: {"available": True}
        try:
            s.start_calibration(["d1", "lfm3"], specs)
            s._thread.join(10)
        finally:
            sla._not_loaded, sla._server_up, sla.sdk_status = orig
        corpus = [c for c in cmds if c[1].endswith("bsp_corpus.py")]
        self.assertEqual(len(corpus), 1)                                   # stage 1 not redone
        self.assertEqual(corpus[0][corpus[0].index("--n-pairs") + 1], "8000")
        self.assertEqual(s.current()["pairs"], 8000)
        self.assertFalse(s.needs_calibration(cfg["phases"], specs))

    def test_complete_or_larger_sla_is_left_alone(self):
        for pairs, cps in ((8000, [2000, 8000]), ("all", [2000, None]), ("all", [2000, 8000]), (9000, [2000, 8000])):
            s, specs, cfg = self._sla(pairs, cps, [])
            self.assertFalse(s.needs_calibration(cfg["phases"], specs), (pairs, cps))
        s, specs, cfg = self._sla(8000, [2000, None], [])
        self.assertTrue(s.needs_calibration(cfg["phases"], specs))         # raised to the whole corpus
