"""d1_transformers_server.py - LiquidAI d1-Omni-2B (bf16, Transformers) behind a /v1/systemone endpoint.

The reference implementation next to LM Studio's GGUF: same request shape as LM Studio / llama.cpp
(`{model, state, questions}` -> `{answers, usage}`), so bsp_baselines.py and systemone_client score
both with identical questions on identical pages:  bsp_baselines.py --detectors d1 --d1-url http://127.0.0.1:8899

Model card usage: AutoModel.from_pretrained(..., trust_remote_code=True, dtype=bf16) and
model.system_one(state, questions, media=None) -> {"answers": {...}, "usage": {...}}.
trust_remote_code EXECUTES the repo's Python: pin --revision to a commit you have reviewed.

Loopback only. One forward pass at a time (a lock), because the GPU is shared with LM Studio.
GPU: the first CUDA device whose name contains --gpu-name (default: any, i.e. cuda:0), else cuda:0, else CPU.

Run (PowerShell; CUDA wheels from the PyTorch index, transformers>=5.19 per the card):
  uv run --no-project --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match `
     --with torch --with torchvision --with "transformers>=5.19" --with pillow --with accelerate `
     python d1_transformers_server.py --revision <commit>
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = "LiquidAI/d1-Omni-2B"


def _jsonable(x):
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        np = None
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item") and callable(x.item):
        try:
            return x.item()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def _media(body):
    """Inline images as data URLs (LM Studio's rule): body["images"] = ["data:image/png;base64,..."]."""
    imgs = body.get("images") or []
    if not imgs:
        return None
    from PIL import Image
    out = []
    for u in imgs:
        if not (isinstance(u, str) and u.startswith("data:") and ";base64," in u):
            raise ValueError("images must be inline base64 data URLs")
        out.append(Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB"))
    return out


class Backend:
    def __init__(self, model_id, revision, gpu_name, compile_model, set_size):
        import torch
        from transformers import AutoModel
        self.torch = torch
        dev, dtype = "cpu", torch.float32
        if torch.cuda.is_available():
            idx = next((i for i in range(torch.cuda.device_count())
                        if gpu_name.lower() in torch.cuda.get_device_name(i).lower()), 0)
            dev, dtype = "cuda:%d" % idx, torch.bfloat16
        t0 = time.time()
        self.model = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=True, dtype=dtype)
        self.model.to(dev).eval()
        if compile_model and hasattr(self.model, "compile"):
            self.model.compile()
        self.set_size = set_size
        self.id = "%s@%s" % (model_id, "bf16" if dtype == torch.bfloat16 else "fp32")
        self.info = {"id": self.id, "device": dev,
                     "device_name": torch.cuda.get_device_name(int(dev.split(":")[1])) if dev != "cpu" else "cpu",
                     "revision": revision, "load_seconds": round(time.time() - t0, 1)}

    def system_one(self, state, questions, media):
        kw = {"set_size": self.set_size} if self.set_size else {}
        with self.torch.inference_mode():
            return self.model.system_one(state, questions, media=media, **kw)


class Handler(BaseHTTPRequestHandler):
    backend = None
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        data = json.dumps(_jsonable(obj)).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": self.backend.id, "type": "decision",
                                                               **self.backend.info}]})
        return self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/systemone":
            return self._send(404, {"error": {"message": "only POST /v1/systemone"}})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if body.get("model") not in (None, "", self.backend.id, MODEL_ID):
                return self._send(400, {"error": {"message": "unknown model %r; this server serves %r"
                                                             % (body.get("model"), self.backend.id)}})
            qs = body.get("questions")
            if not isinstance(qs, dict) or not qs:
                return self._send(400, {"error": {"message": "questions must be a non-empty object"}})
            media = _media(body)
            t0 = time.time()
            with self.lock:
                out = self.backend.system_one(body.get("state"), qs, media)
            out = dict(out) if isinstance(out, dict) else {"answers": out}
            out.setdefault("model", self.backend.id)
            out["latency_ms"] = round((time.time() - t0) * 1000.0, 2)
            return self._send(200, out)
        except ValueError as exc:
            return self._send(400, {"error": {"message": str(exc)[:400]}})
        except Exception as exc:  # noqa: BLE001
            return self._send(500, {"error": {"message": "%s: %s" % (type(exc).__name__, str(exc)[:400])}})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--revision", default=None, help="HF commit to pin (strongly recommended: remote code)")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--gpu-name", default="")
    ap.add_argument("--compile", action="store_true", help="model.compile() first (~1 min, per the card)")
    ap.add_argument("--set-size", type=int, default=0, help="questions per pass (card default 16)")
    args = ap.parse_args()
    if not args.revision:
        print("WARNING: no --revision: trust_remote_code will run whatever the repo's main branch holds today",
              file=sys.stderr)
    Handler.backend = Backend(args.model, args.revision, args.gpu_name, args.compile, args.set_size)
    print("serving %s on http://127.0.0.1:%d/v1/systemone  %s" % (
        Handler.backend.id, args.port, json.dumps(Handler.backend.info)), flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
