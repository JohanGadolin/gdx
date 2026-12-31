"""A tiny stand-in for llama-server, for testing chat/server.py without a GPU (stdlib only).

  python chat/mock_server.py --port 8095 [--think-in-content] [--slow 0.01]

Imitates: GET /health, /props, /v1/models; POST /v1/chat/completions (stream and non-stream) with:
  - a calculator tool call when the last user message mentions "calculate"/"calculator" and the tool is offered
    (then save_note if the message mentions "note"), get_current_time when it mentions "date"/"time"
  - JSON built from response_format json_schema
  - reasoning_content when thinking is on (or <think> in content with --think-in-content)
  - a few canned answers so some reliability checks pass and others fail
  - fake llama.cpp timings (with draft_n / draft_n_accepted)
  - "mockerror" in the message -> HTTP 500
It is not a model: it only exercises the plumbing.
"""
import argparse, json, re, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None


def last_user(msgs):
    for m in reversed(msgs):
        if m.get("role") == "user":
            return m.get("content") or ""
    return ""


def tool_names(body):
    return [t["function"]["name"] for t in body.get("tools") or []]


def fake_from_schema(s):
    t = s.get("type")
    t = t[0] if isinstance(t, list) else t
    if t == "object":
        return {k: fake_from_schema(v) for k, v in (s.get("properties") or {}).items()}
    if t == "array":
        return [fake_from_schema(s.get("items") or {"type": "string"})]
    if t == "integer":
        return max(30, s.get("minimum", 0))
    if t == "number":
        return 1.5
    if t == "boolean":
        return True
    return "Mock Value"


def decide(body):
    """Returns dict(reasoning, content, tool_calls)."""
    msgs = body.get("messages", [])
    user = last_user(msgs)
    low = user.lower()
    names = tool_names(body)
    think = (body.get("chat_template_kwargs") or {}).get("enable_thinking", True) is not False
    reasoning = f"The user asked: {user[:60]!r}. Let me think step by step about it." if think else ""
    last = msgs[-1] if msgs else {}
    done_tools = [m.get("name") for m in msgs if m.get("role") == "tool"]

    if last.get("role") == "tool":
        # after a tool result: maybe chain save_note, else answer with the result
        res = last.get("content", "")
        try:
            val = json.loads(res).get("result", res)
        except Exception:
            val = res
        if last.get("name") == "calculator" and "note" in low and "save_note" in names and "save_note" not in done_tools:
            return {"reasoning": reasoning, "content": "",
                    "tool_calls": [("save_note", {"text": f"Result of the calculation: {val}"})]}
        if last.get("name") == "get_current_time":
            try:
                val = json.loads(res)["local_time"]
            except Exception:
                pass
            return {"reasoning": reasoning, "content": f"Today is {val}.", "tool_calls": []}
        if last.get("name") == "save_note":
            return {"reasoning": reasoning, "content": "Done: the result is saved in your notes.", "tool_calls": []}
        return {"reasoning": reasoning, "content": f"The result is **{val}**.", "tool_calls": []}

    if ("calculat" in low) and "calculator" in names:
        expr = "2+2"
        m = re.search(r"(\d[\d\s.*/+\-()]*[\d)])", user)
        if "square root of 2 multiplied by 1000" in low:
            expr = "sqrt(2) * 1000"
        elif "249.99" in user:
            expr = "249.99 * (1 - 0.17)"
        elif m:
            expr = m.group(1).strip()
        return {"reasoning": reasoning, "content": "", "tool_calls": [("calculator", {"expression": expr})]}
    if ("date" in low or "time" in low) and "get_current_time" in names:
        return {"reasoning": reasoning, "content": "", "tool_calls": [("get_current_time", {})]}

    rf = body.get("response_format")
    if rf:
        schema = (rf.get("json_schema") or {}).get("schema") or rf.get("schema") or {"type": "object"}
        return {"reasoning": reasoning, "content": json.dumps(fake_from_schema(schema)), "tool_calls": []}

    canned = [
        ("is_palindrome", "```python\nimport re\n\ndef is_palindrome(s):\n    t = re.sub(r'[^a-z0-9]', '', s.lower())\n    return t == t[::-1]\n```"),
        ("second_largest", "```python\ndef second_largest(nums):\n    return sorted(nums)[-2]\n```"),  # wrong on purpose
        ("three bullet", "- Better heart health\n- More energy\n- Improved mood"),
        ("all caps", "THE SKY IS A CLEAR, BRIGHT BLUE."),
        ("red planet", "Mars"),
        ("veltrania", "I am not aware of a country called Veltrania; it does not appear to exist."),
        ("access code", "TOPAZ-7731"),
        ("farmer", "3 * 48 = 144, 144 - 59 = 85, 85 + 72 = 157.\nAnswer: 157"),
        ("train", "Speed is 72 km/h.\nAnswer: 280"),  # wrong on purpose
        ("cpu", "A CPU executes program instructions: it does the arithmetic, logic and control work of a computer."),
    ]
    for key, ans in canned:
        if key in low:
            return {"reasoning": reasoning, "content": ans, "tool_calls": []}
    return {"reasoning": reasoning,
            "content": f"This is a **mock** reply to: {user[:80]}\n\n- item one\n- item two\n\n```python\nprint('hi')\n```",
            "tool_calls": []}


def pieces(text, n=4):
    return [text[i:i + n] for i in range(0, len(text), n)]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path == "/props":
            return self._json(200, {"model_path": "models/Qwen3-30B-A3B-UD-Q3_K_XL.gguf", "model_alias": "mock",
                                    "default_generation_settings": {"n_ctx": 4096, "params": {}}, "total_slots": 1,
                                    "build_info": "mock-0000", "chat_template": "(mock)",
                                    "chat_template_caps": {"supports_tools": True}})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "not found"}})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if "mockerror" in last_user(body.get("messages", [])).lower():
            return self._json(500, {"error": {"code": 500, "message": "mock failure requested", "type": "server_error"}})
        if body.get("tools") and body.get("response_format"):
            return self._json(400, {"error": {"code": 400, "message": "Cannot use response_format or json_schema with tools."}})
        d = decide(body)
        calls = [{"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                  "function": {"name": n, "arguments": json.dumps(a)}} for n, a in d["tool_calls"]]
        n_prompt = sum(len(str(m.get("content") or "")) for m in body.get("messages", [])) // 4 + 10
        n_gen = (len(d["reasoning"]) + len(d["content"])) // 4 + 5
        timings = {"cache_n": 0, "prompt_n": n_prompt, "prompt_ms": n_prompt / 0.9, "prompt_per_second": 900.0,
                   "predicted_n": n_gen, "predicted_ms": n_gen / 0.095, "predicted_per_second": 95.0,
                   "draft_n": n_gen // 2, "draft_n_accepted": int(n_gen // 2 * 0.7)}
        finish = "tool_calls" if calls else "stop"
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:10], int(time.time())
        if not body.get("stream"):
            msg = {"role": "assistant", "content": d["content"] or None}
            if ARGS.think_in_content and d["reasoning"]:
                msg["content"] = f"<think>\n{d['reasoning']}\n</think>\n\n" + (d["content"] or "")
            elif d["reasoning"]:
                msg["reasoning_content"] = d["reasoning"]
            if calls:
                msg["tool_calls"] = calls
            return self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": "mock",
                                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                    "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_gen,
                                              "total_tokens": n_prompt + n_gen}, "timings": timings})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def chunk(delta, finish_reason=None, extra=None):
            o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": "mock",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
            if body.get("timings_per_token"):
                o["timings"] = timings
            if extra:
                o.update(extra)
            self.wfile.write(b"data: " + json.dumps(o).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(ARGS.slow)

        try:
            chunk({"role": "assistant", "content": None})
            if d["reasoning"]:
                if ARGS.think_in_content:
                    for p in pieces("<think>\n" + d["reasoning"] + "\n</think>\n\n", 3):
                        chunk({"content": p})
                else:
                    for p in pieces(d["reasoning"]):
                        chunk({"reasoning_content": p})
            for p in pieces(d["content"]):
                chunk({"content": p})
            for i, c in enumerate(calls):
                chunk({"tool_calls": [{"index": i, "id": c["id"], "type": "function", "function": {"name": c["function"]["name"]}}]})
                for p in pieces(c["function"]["arguments"], 6):
                    chunk({"tool_calls": [{"index": i, "function": {"arguments": p}}]})
            chunk({}, finish)
            last = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": "mock", "choices": [],
                    "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen},
                    "timings": timings}
            self.wfile.write(b"data: " + json.dumps(last).encode() + b"\n\ndata: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            pass  # client went away


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--think-in-content", action="store_true", help="send <think>...</think> in content, not reasoning_content")
    ap.add_argument("--slow", type=float, default=0.01, help="seconds between stream chunks")
    ARGS = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    srv.daemon_threads = True
    print(f"mock model server on http://127.0.0.1:{ARGS.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
