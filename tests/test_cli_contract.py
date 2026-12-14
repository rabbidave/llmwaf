"""CLI.md, enforced: help never fails, exit codes, errors with hints, explicit paths, --json documents, status."""

import http.server
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
sys.path.insert(0, SA)
spec = importlib.util.spec_from_file_location("llmwaf_cli_contract", os.path.join(SA, "__main__.py"))
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)

HEALTH = {
    "service": "safeagents",
    "pid": 4242,
    "port": 0,
    "posture": {"mode": "observe"},
    "phases": {"enabled": True, "judges": ["d1"], "phases": ["regex"], "calibrated_cells": []},
    "sla": {"calibration": {"state": "idle"}, "current": None},
    "counters": {"blocks": 3, "flags": 5},
    "bans": {"bans": {}, "events_last_hour": {"done": 7}},
    "gate": {"queued": 0, "shed": 0},
    "escalation": {"state": "armed"},
    "lm_studio_endpoint": "http://127.0.0.1:1234",
}


def _serve(payload, status=200):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps(payload).encode()
            self.send_response(status if self.path == "/health" else 404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1]


class Contract(unittest.TestCase):
    def run_cli(self, args, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        saved = {k: os.environ.get(k) for k in ("LLMWAF_HOME", "SAFEAGENTS_SLA_DIR", "LLMWAF_OUTPUT", "LLMWAF_URL")}
        try:
            with mock.patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err):
                rc = cli.main(args)
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        return rc, out.getvalue(), err.getvalue()

    # 2. help never fails, reads no state
    def test_help_works_without_any_state(self):
        missing = os.path.join(tempfile.mkdtemp(), "nope")
        for args in (
            [],
            ["--help"],
            ["help"],
            ["help", "judge"],
            ["status", "--help"],
            ["test", "-h"],
            ["bans", "--help"],
            ["commands", "--help"],
            ["--home", missing, "judge", "--help"],
        ):
            rc, out, err = self.run_cli(args)
            self.assertEqual(rc, 0, (args, err))
            self.assertTrue(out.strip(), args)
        self.assertFalse(os.path.exists(missing))

    def test_every_command_help_has_examples_and_exit_codes(self):
        for name in cli.COMMANDS:
            if name in cli.PASSTHROUGH:
                continue
            rc, out, _ = self.run_cli([name, "--help"])
            self.assertEqual(rc, 0)
            self.assertIn("examples:", out, name)
            self.assertIn("exit codes:", out, name)

    # 4/5. exit codes and errors with hints
    def test_usage_errors_are_64_with_a_hint(self):
        rc, _, err = self.run_cli(["stauts"])
        self.assertEqual(rc, 64)
        self.assertIn("did you mean: llmwaf status", err)
        rc, _, err = self.run_cli(["bans", "--bogus"])
        self.assertEqual(rc, 64)
        self.assertIn("hint:", err)

    def test_explicit_missing_config_is_78_never_a_fallback(self):
        rc, out, err = self.run_cli(["judge", "--config", "/nope/event_schema.json"], "hello")
        self.assertEqual(rc, 78)
        self.assertEqual(out, "")
        self.assertIn("does not exist", err)
        with mock.patch.dict(os.environ, {"LLMWAF_CONFIG": "/nope.json"}):
            self.assertEqual(self.run_cli(["judge"], "hello")[0], 78)
        self.assertEqual(self.run_cli(["--home", "/no/such/home", "judge"], "hi")[0], 78)

    def test_json_errors_go_to_stderr_as_a_document(self):
        rc, out, err = self.run_cli(["--json", "status", "http://127.0.0.1:9"])
        self.assertEqual(rc, 69)
        self.assertEqual(out, "")
        doc = json.loads(err.strip().splitlines()[-1])
        self.assertEqual(
            (doc["schema"], doc["error"]["code"], doc["error"]["exit"]), ("llmwaf.error/1", "unavailable", 69)
        )

    # 1. globals anywhere
    def test_global_flags_anywhere(self):
        srv, url = _serve(HEALTH)
        self.addCleanup(srv.shutdown)
        a = self.run_cli(["--json", "status", url])
        b = self.run_cli(["status", url, "--json"])
        self.assertEqual((a[0], b[0]), (0, 0))
        self.assertEqual(json.loads(a[1])["summary"], json.loads(b[1])["summary"])

    # 3. status: human and json
    def test_status_reads_health(self):
        srv, url = _serve(HEALTH)
        self.addCleanup(srv.shutdown)
        rc, out, _ = self.run_cli(["status", url])
        self.assertEqual(rc, 0)
        self.assertIn("observe", out)
        self.assertIn("3 blocks", out)
        self.assertNotIn("\033[", out)  # no ANSI off a terminal
        rc, out, _ = self.run_cli(["status", url, "--json"])
        doc = json.loads(out)
        self.assertEqual((doc["schema"], doc["state"], doc["source"]), ("llmwaf.status/1", "up", "argument"))
        with mock.patch.dict(os.environ, {"LLMWAF_OUTPUT": "json"}):
            self.assertEqual(json.loads(self.run_cli(["status", url])[1])["schema"], "llmwaf.status/1")

    def test_status_degraded_is_1_and_not_llmwaf_is_69(self):
        srv, url = _serve(dict(HEALTH, phases={"enabled": False, "judges": []}))
        self.addCleanup(srv.shutdown)
        self.assertEqual(self.run_cli(["status", url])[0], 1)
        srv2, url2 = _serve({"hello": "world"})
        self.addCleanup(srv2.shutdown)
        rc, _, err = self.run_cli(["status", url2])
        self.assertEqual(rc, 69)
        self.assertIn("not an llmwaf proxy", err)

    def test_bare_port_means_localhost(self):
        self.assertEqual(cli._url("8788")[0], "http://127.0.0.1:8788")
        with mock.patch.dict(os.environ, {"LLMWAF_URL": "10.0.0.5:9000"}):
            self.assertEqual(cli._url(None), ("http://10.0.0.5:9000", "LLMWAF_URL"))

    # agents: the catalog
    def test_commands_catalog(self):
        rc, out, _ = self.run_cli(["commands", "--json"])
        doc = json.loads(out)
        self.assertEqual(doc["schema"], "llmwaf.commands/1")
        self.assertEqual([c["name"] for c in doc["commands"]], cli.COMMANDS)
        self.assertEqual(doc["exit_codes"]["2"], "block (judge --enforce triggered)")
        judge = next(c for c in doc["commands"] if c["name"] == "judge")
        self.assertIn(["--enforce"], [a["flags"] for a in judge["arguments"]])

    # 7. never waits on a person
    def test_judge_from_a_terminal_refuses_instead_of_waiting(self):
        tty = io.StringIO()
        tty.isatty = lambda: True
        with mock.patch("sys.stdin", tty), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            rc = cli.main(["judge"])
        self.assertEqual(rc, 64)
        self.assertIn("stdin", err.getvalue())


if __name__ == "__main__":
    unittest.main()
