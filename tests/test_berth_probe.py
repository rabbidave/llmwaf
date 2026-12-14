# SPDX-License-Identifier: Apache-2.0
"""Offline tests for berth_probe: a fake berthd /metrics on loopback, no GPU, no berth binary."""

import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import berth_probe  # noqa: E402

# Line shapes copied from berth v0.3.4 internal/server/metrics.go / metrics_test.go.
METRICS = "\n".join([
    "# HELP berth_leases Leases by state.",
    "# TYPE berth_leases gauge",
    'berth_leases{state="active"} 1',
    'berth_leases{state="draining"} 0',
    "berth_waiting 2",
    "berth_squatters 3",
    "berth_squatter_bytes 23392008533",
    'berth_gpu_memory_used_bytes{gpu="0",name="NVIDIA Example GPU",scheduled="true"} 24257495040',
    'berth_gpu_memory_total_bytes{gpu="0",name="NVIDIA Example GPU",scheduled="true"} 25651314688',
    'berth_engine_up{engine="lm-studio",type="lmstudio"} 1',
    "berth_probe_up 1",
    "berth_refused_total 0",
    "berth_collisions_avoided_total 0",
    'berth_engine_decode_tokens_per_second{engine="lm-studio",type="lmstudio",source="engine"} 0',
]) + "\n"


class _Handler(BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self):
        _Handler.hits += 1
        body = METRICS.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _serve():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d/metrics" % srv.server_address[1]


def test_parse_keeps_only_known_gauges_with_labels():
    snap = berth_probe.parse_metrics(METRICS)
    assert snap["berth_waiting"] == 2
    assert snap["berth_squatter_bytes"] == 23392008533
    assert snap["berth_leases"] == {"state=active": 1, "state=draining": 0}
    assert snap["berth_engine_up"] == {"engine=lm-studio,type=lmstudio": 1}
    used = snap["berth_gpu_memory_used_bytes"]
    assert list(used.values()) == [24257495040]
    assert "berth_collisions_avoided_total" not in snap
    assert "berth_engine_decode_tokens_per_second" not in snap


def test_snapshot_live_and_cached_within_ttl():
    berth_probe.reset_cache()
    _Handler.hits = 0
    srv, url = _serve()
    try:
        a = berth_probe.snapshot(url=url, ttl=60, now=1000.0)
        b = berth_probe.snapshot(url=url, ttl=60, now=1001.0)
        c = berth_probe.snapshot(url=url, ttl=60, now=1100.0)
    finally:
        srv.shutdown()
    assert a["available"] is True and a["cached"] is False and a["ts"] == 1000.0
    assert b["cached"] is True and b["ts"] == 1000.0
    assert c["cached"] is False and c["ts"] == 1100.0
    assert _Handler.hits == 2


def test_snapshot_unavailable_is_reported_not_raised():
    berth_probe.reset_cache()
    snap = berth_probe.snapshot(url="http://127.0.0.1:9/metrics", timeout=0.2, ttl=0)
    assert snap["available"] is False
    assert snap["error"]


def test_disabled_by_env(monkeypatch):
    berth_probe.reset_cache()
    monkeypatch.setenv("SAFEAGENTS_BERTH", "0")
    assert berth_probe.snapshot()["available"] is False
