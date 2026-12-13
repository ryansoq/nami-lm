#!/usr/bin/env python3
"""
Minimal OpenAI-compatible endpoint for nami-lm, on 127.0.0.1 only.

    python openai_server.py                 # http://127.0.0.1:18808/v1
    python openai_server.py --port 9000

    curl http://127.0.0.1:18808/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{"model":"nami-lm","messages":[{"role":"user","content":"Nami是誰？"}]}'

Implements GET /v1/models and POST /v1/chat/completions (plain JSON or
"stream": true as server-sent events). nami-lm is a single-turn Q&A model:
only the last user message is used, and sampling params (temperature,
max_tokens, tools, ...) are accepted and ignored. Model/checkpoint selection
follows web_chat.py ($NAMI_MODEL_DIR, else runs/best/, else repo root).
"""
import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import web_chat

MODEL_NAME = "nami-lm"
_LOCK = threading.Lock()  # numpy-grad model is not re-entrant


def answer(question: str) -> str:
    with _LOCK:
        return web_chat.chat(question).lstrip("？? ")


MAX_PROMPT_CHARS = 48  # nami-lm context is 64 tokens incl. the answer
_TAG_BLOCK = re.compile(r"<([A-Za-z_][\w-]*)[^>]*>.*?</\1>", re.S)


def _last_user_text(messages) -> str:
    """The question nami-lm should answer: the last user message only.

    Agent clients (OpenCode etc.) send a huge system prompt, tool schemas and
    wrap user turns in <system-reminder>-style blocks. nami-lm is a 64-token
    single-turn Q&A model, so drop system/assistant/tool messages, drop
    tagged blocks, keep the last non-empty line, and cap its length (keeping
    the end, where the question is). Previous turns are not prepended:
    multi-turn context scored worse than single-turn (journal, phase 9)."""
    for m in reversed(messages or []):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):  # [{"type":"text","text":...}, {"type":"image_url"...}]
            c = "\n".join(p.get("text", "") for p in c
                          if isinstance(p, dict) and p.get("type", "text") == "text")
        c = _TAG_BLOCK.sub("", c if isinstance(c, str) else "")
        lines = [ln.strip() for ln in c.splitlines() if ln.strip()]
        if not lines:
            continue
        return lines[-1][-MAX_PROMPT_CHARS:]
    return ""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}", file=sys.stderr)

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body if isinstance(body, bytes) else json.dumps(
            body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _err(self, code, msg):
        self._send(code, {"error": {"message": msg, "type": "invalid_request_error"}})

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/v1/models", "/models"):
            return self._send(200, {"object": "list", "data": [{
                "id": MODEL_NAME, "object": "model", "created": 0,
                "owned_by": "nami"}]})
        if path in ("", "/health", "/v1/health"):
            return self._send(200, {"ok": True, "model_dir": str(web_chat.MODEL_DIR)})
        self._err(404, f"no route {self.path}")

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            return self._err(404, f"no route {self.path}")
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
            req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError) as e:
            return self._err(400, f"bad JSON: {e}")
        q = _last_user_text(req.get("messages"))
        if not q:
            return self._err(400, "no user message")
        text = answer(q)
        cid, now = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        model = req.get("model") or MODEL_NAME
        if not req.get("stream"):
            return self._send(200, {
                "id": cid, "object": "chat.completion", "created": now,
                "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                          "total_tokens": 0}})
        # Streaming: whole answer in one delta, then stop + [DONE].
        def chunk(delta, finish=None):
            return ("data: " + json.dumps({
                "id": cid, "object": "chat.completion.chunk", "created": now,
                "model": model, "choices": [{"index": 0, "delta": delta,
                                             "finish_reason": finish}]},
                ensure_ascii=False) + "\n\n")
        body = (chunk({"role": "assistant", "content": text})
                + chunk({}, "stop") + "data: [DONE]\n\n").encode("utf-8")
        self._send(200, body, "text/event-stream; charset=utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18808)
    a = ap.parse_args()
    web_chat._load_model()  # fail fast if there is no checkpoint
    print(f"nami-lm OpenAI-compatible API on http://{a.host}:{a.port}/v1 "
          f"(model dir {web_chat.MODEL_DIR})", file=sys.stderr)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
