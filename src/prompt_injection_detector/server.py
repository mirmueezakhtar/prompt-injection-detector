"""Tiny HTTP API, standard library only.

POST /v1/scan       {"text": "..."} or {"texts": [...]}   -> scores
POST /v1/sanitize   {"text": "..."}                         -> cleaned text
GET  /health
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .detector import detect
from .sanitize import sanitize

MAX_BODY = 1_000_000
MAX_TEXTS = 200


def make_handler(threshold):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"prompt-injection-detector/{__version__}"

        def _send(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"status": "ok", "version": __version__, "threshold": threshold})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._send(413, {"error": "body too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._send(400, {"error": "body must be JSON"})
            if not isinstance(body, dict):
                return self._send(400, {"error": "body must be a JSON object"})

            if self.path == "/v1/sanitize":
                if not isinstance(body.get("text"), str):
                    return self._send(400, {"error": 'send {"text": "..."}'})
                return self._send(200, {"text": sanitize(body["text"])})

            if self.path != "/v1/scan":
                return self._send(404, {"error": "not found"})
            if isinstance(body.get("text"), str):
                return self._send(200, detect(body["text"], threshold).to_dict())
            texts = body.get("texts")
            if isinstance(texts, list) and all(isinstance(t, str) for t in texts):
                if len(texts) > MAX_TEXTS:
                    return self._send(413, {"error": f"max {MAX_TEXTS} texts per request"})
                return self._send(200, {"results": [detect(t, threshold).to_dict() for t in texts]})
            self._send(400, {"error": 'send {"text": "..."} or {"texts": [...]}'})

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} {fmt % args}")

    return Handler


def run(host="127.0.0.1", port=8085, threshold=0.5):
    from .model import default_model
    default_model()   # train once at startup, not on the first request
    srv = ThreadingHTTPServer((host, port), make_handler(threshold))
    print(f"Listening on http://{host}:{port}  (POST /v1/scan, POST /v1/sanitize, GET /health)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()
