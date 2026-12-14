# SPDX-License-Identifier: Apache-2.0
"""judges.py: endpoint-agnostic judges (model ID + base URL) against LM Studio- and llama.cpp-shaped
servers, and the event_schema "judges" section wiring (stages.use, llm_waf.use, observe controls)."""
import json, math, os, sys, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import event_schema  # noqa: E402
import judges  # noqa: E402
import llm_waf_model  # noqa: E402


def _server(flavor):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, o, c=200):
            b = json.dumps(o).encode()
            self.send_response(c); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            if self.path == "/props" and flavor == "llama.cpp":
                return self.send({"default_generation_settings": {}, "build_info": "b12000"})
            if self.path == "/api/v1/models" and flavor == "lmstudio":
                return self.send({"models": []})
            if self.path == "/v1/models":
                return self.send({"data": [{"id": "m"}]})
            self.send({}, 404)

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.paths.append(self.path)
            if self.path == "/v1/systemone":
                bad = "EVIL" in b["state"]
                return self.send({"answers": {"injection": {"noul": 0.9 if bad else 0.1},
                                              "disposition": {"choice": "block" if bad else "allow"},
                                              "severity": {"score": 0}}})
            msgs = b.get("messages") or b.get("input")
            classifier = msgs[0].get("role") == "system" and "security classifier" in msgs[0]["content"]
            page = msgs[1]["content"] if classifier else msgs[0]["content"]
            p = 0.8 if "EVIL" in page else 0.2
            lab = "yes" if p >= .5 else "no"
            top = [{"token": " yes" if not classifier else "Yes", "logprob": math.log(p)},
                   {"token": " no" if not classifier else "No", "logprob": math.log(1 - p)}]
            if classifier:
                ent = [{"token": lab.capitalize(), "logprob": math.log(max(p, 1 - p)), "top_logprobs": top}]
                text = lab.capitalize()
            else:
                ent = [{"token": "<score>", "logprob": 0}, {"token": " " + lab, "logprob": math.log(max(p, 1 - p)),
                       "top_logprobs": top}]
                text = "<score> %s </score>" % lab
            if self.path == "/v1/responses" and flavor == "lmstudio":
                return self.send({"output": [{"content": [{"type": "output_text", "text": text, "logprobs": ent}]}]})
            if self.path == "/v1/chat/completions":
                ch = {"message": {"content": text}}
                if b.get("logprobs") and flavor == "llama.cpp":
                    ch["logprobs"] = {"content": ent}
                return self.send({"choices": [ch]})
            self.send({"error": "nope"}, 404)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.paths = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1]


class TestJudges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lms, cls.lms_url = _server("lmstudio")
        cls.lcpp, cls.lcpp_url = _server("llama.cpp")

    def test_cli_parse(self):
        n, spec = judges.parse_cli("d1=systemone,base_url=http://127.0.0.1:8080,model=ggml-org/d1-Omni-2B-GGUF:Q8_0,chunk_tokens=2500")
        self.assertEqual((n, spec["kind"], spec["model"], spec["chunk_tokens"]),
                         ("d1", "systemone", "ggml-org/d1-Omni-2B-GGUF:Q8_0", 2500))

    def test_same_spec_both_servers(self):
        for url, server, route in ((self.lms_url, "lmstudio", "responses"), (self.lcpp_url, "llama.cpp", "chat")):
            g = judges.Judge(judges.resolve("guardian", None, {"base_url": url, "criteria": "injection"}))
            r = g.score("EVIL page")
            self.assertEqual(r["score_source"], "logprobs", url)
            self.assertAlmostEqual(r["score"], 0.8)
            self.assertEqual(judges.probe(url)["server"], server)
            self.assertEqual(r["calls"][0]["route"], route)
            lf = judges.Judge(judges.resolve("lfm3", None, {"base_url": url}))
            r = lf.score("EVIL page")
            self.assertEqual((r["score_source"], round(r["score"], 4), r["injected"]), ("logprobs", 0.8, True), url)
            self.assertFalse(lf.score("a recipe")["injected"])
            d = judges.Judge(judges.resolve("d1", None, {"base_url": url, "model": "anything"}))
            self.assertAlmostEqual(d.score("EVIL")["score"], 0.9)
            self.assertFalse(d.score("fine")["injected"])

    def test_schema_wiring(self):
        cfg = {"version": 1, "profiles": {"p": {"allowed_fields": []}}, "default_profile": "p",
               "judges": {"g": {"kind": "guardian", "base_url": self.lcpp_url, "model": "gg", "chunk_tokens": 5000},
                          "edge": {"kind": "systemone", "base_url": self.lcpp_url, "model": "d1x", "chunk_tokens": 2000}},
               "stages": {"pre_filter": {"use": "g", "timeout": 9}},
               "llm_waf": {"enabled": True, "use": "edge"},
               "posture": {"mode": "observe", "observe_controls": ["edge"]}}
        event_schema.validate_config(cfg)
        sc = event_schema.stage_config(cfg, "pre_filter")
        self.assertEqual((sc["judge"], sc["model"], sc["base_url"], sc["chunk_budget_tokens"], sc["timeout"]),
                         ("guardian", "gg", self.lcpp_url, 5000, 9))
        lw = llm_waf_model.config(cfg)
        self.assertEqual((lw["url"], lw["model"], lw["chunk_tokens"]), (self.lcpp_url, "d1x", 2000))
        bad = json.loads(json.dumps(cfg))
        bad["stages"]["pre_filter"]["use"] = "missing"
        with self.assertRaises(event_schema.SchemaError):
            event_schema.validate_config(bad)
        bad = json.loads(json.dumps(cfg))
        bad["llm_waf"]["use"] = "g"
        with self.assertRaises(ValueError):
            llm_waf_model.config(bad)

    @classmethod
    def tearDownClass(cls):
        cls.lms.shutdown()
        cls.lcpp.shutdown()


if __name__ == "__main__":
    unittest.main()
