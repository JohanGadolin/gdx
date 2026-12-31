"""GDX chat: a local web UI with tools and a reliability suite for the model behind gdx.py.

  gdx chat                        # starts the model server and this UI, opens the browser

  or by hand:
  gdx serve                       # first: the model server on http://127.0.0.1:8089
  python chat/server.py           # then: this UI on http://127.0.0.1:8090

  --port N          UI port (default 8090)
  --model-url URL   model server (default http://127.0.0.1:8089)

Python stdlib only. Binds to 127.0.0.1. See chat/README.md.
"""
import argparse, datetime, json, math, os, random, re, subprocess, sys, threading, time
import urllib.error, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tools  # noqa: E402

TASKS_FILE = HERE / "tasks.json"
RESULTS_DIR = HERE / "results"
MAX_ROUNDS = 8
DOWN_MSG = "Model server is not reachable at {url}. Start it with: gdx serve"

CFG = {"model_url": "http://127.0.0.1:8089", "port": 8090}


class ModelDown(Exception):
    pass


class ModelError(Exception):
    pass


class Stopped(Exception):
    pass


# ---------- model server access ----------

def model_get(path, timeout=3):
    with urllib.request.urlopen(CFG["model_url"].rstrip("/") + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _http_error_text(e):
    try:
        body = e.read().decode("utf-8", "replace")
        j = json.loads(body)
        err = j.get("error", j)
        return err.get("message", body) if isinstance(err, dict) else str(err)
    except Exception:
        return f"HTTP {e.code} {e.reason}"


class ThinkSplitter:
    """Splits <think>...</think> out of streamed content (for servers that leave reasoning in content)."""

    def __init__(self):
        self.mode, self.buf = "detect", ""

    def feed(self, text):
        """Returns (reasoning, content) parts of this piece of text."""
        self.buf += text
        r, c = "", ""
        while self.buf:
            if self.mode == "detect":
                s = self.buf.lstrip()
                if s.startswith("<think>"):
                    self.buf, self.mode = s[len("<think>"):], "think"
                elif s and not "<think>".startswith(s):
                    self.mode = "content"
                else:
                    break  # not enough text yet
            elif self.mode == "think":
                i = self.buf.find("</think>")
                if i >= 0:
                    r += self.buf[:i]
                    self.buf, self.mode = self.buf[i + len("</think>"):].lstrip("\n"), "content"
                else:
                    keep = 0  # hold back a possible partial "</think>"
                    for k in range(1, len("</think>")):
                        if self.buf.endswith("</think>"[:k]):
                            keep = k
                    r += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                    break
            else:
                c += self.buf
                self.buf = ""
        return r, c

    def flush(self):
        b, self.buf = self.buf, ""
        return (b, "") if self.mode == "think" else ("", b)


def stream_completion(body, on_event, should_stop):
    """POST /v1/chat/completions with stream=true. Calls on_event for reasoning/content/timings.
    Returns dict(content, reasoning, tool_calls, finish_reason, timings, usage)."""
    url = CFG["model_url"].rstrip("/") + "/v1/chat/completions"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        raise ModelError(_http_error_text(e))
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        raise ModelDown(DOWN_MSG.format(url=CFG["model_url"]) + f" ({getattr(e, 'reason', e)})")
    out = {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": None, "timings": None, "usage": None}
    calls = {}  # index -> {id, name, arguments}
    split = ThinkSplitter()
    last_t = 0.0

    def emit_text(r, c):
        if r:
            out["reasoning"] += r
            on_event({"t": "reasoning", "text": r})
        if c and not out["content"]:
            c = c.lstrip()  # drop the blank lines after </think>
        if c:
            out["content"] += c
            on_event({"t": "content", "text": c})

    try:
        while True:
            if should_stop():
                raise Stopped()
            line = resp.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except ValueError:
                continue
            if "error" in obj:
                err = obj["error"]
                raise ModelError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or ch.get("message") or {}
                if d.get("reasoning_content"):
                    emit_text(d["reasoning_content"], "")
                if d.get("content"):
                    emit_text(*split.feed(d["content"]))
                for tc in d.get("tool_calls") or []:
                    i = tc.get("index", len(calls))
                    slot = calls.setdefault(i, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
                if ch.get("finish_reason"):
                    out["finish_reason"] = ch["finish_reason"]
            if obj.get("usage"):
                out["usage"] = obj["usage"]
            if obj.get("timings"):
                out["timings"] = obj["timings"]
                now = time.time()
                if now - last_t > 0.3:
                    last_t = now
                    on_event({"t": "timings", "timings": obj["timings"], "final": False})
    finally:
        resp.close()  # closing the connection makes llama-server stop generating
    emit_text(*split.flush())
    for i in sorted(calls):
        c = calls[i]
        out["tool_calls"].append({"id": c["id"] or f"call_{i}_{int(time.time() * 1000)}", "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}})
    if out["timings"]:
        on_event({"t": "timings", "timings": out["timings"], "final": True})
    return out


def run_agent(messages, fnames, opts, on_event, should_stop=lambda: False, notes=None):
    """The agent loop: call the model, run its tool calls, repeat (max MAX_ROUNDS model calls).
    messages: OpenAI messages (system included). Returns dict(new_messages, content, reasoning, tool_calls, rounds,
    finish_reason, timings_list)."""
    ctx = {"notes": notes or tools.NoteStore(tools.NOTES_FILE)}
    msgs = list(messages)
    new, trace, timings, reasoning = [], [], [], ""
    schemas = tools.schemas(fnames)
    res = None
    for rnd in range(1, MAX_ROUNDS + 1):
        on_event({"t": "round", "n": rnd})
        body = {"messages": msgs, "stream": True, "temperature": float(opts.get("temperature", 0.7)),
                "timings_per_token": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": bool(opts.get("thinking", False))}}
        if schemas:
            body["tools"] = schemas
        if opts.get("max_tokens"):
            body["max_tokens"] = int(opts["max_tokens"])
        if opts.get("response_format"):
            body["response_format"] = opts["response_format"]
        for k in ("top_p", "top_k", "min_p", "seed"):
            if opts.get(k) is not None:
                body[k] = opts[k]
        res = stream_completion(body, on_event, should_stop)
        if res["timings"]:
            timings.append(res["timings"])
        reasoning += res["reasoning"]
        am = {"role": "assistant", "content": res["content"]}
        if res["tool_calls"]:
            am["tool_calls"] = res["tool_calls"]
        msgs.append(am)
        new.append(am)
        on_event({"t": "message", "message": am})
        if not res["tool_calls"]:
            break
        if rnd == MAX_ROUNDS:
            on_event({"t": "notice", "text": f"Stopped: the model still wanted tools after {MAX_ROUNDS} rounds."})
            break
        for tc in res["tool_calls"]:
            if should_stop():
                raise Stopped()
            name, raw = tc["function"]["name"], tc["function"]["arguments"]
            on_event({"t": "tool_call", "id": tc["id"], "name": name, "arguments": raw})
            t0 = time.time()
            args, result = tools.execute(name, raw, fnames, ctx)
            ms = int((time.time() - t0) * 1000)
            trace.append({"name": name, "args": args, "result": result})
            on_event({"t": "tool_result", "id": tc["id"], "name": name, "result": result, "ms": ms})
            tm = {"role": "tool", "tool_call_id": tc["id"], "name": name, "content": result}
            msgs.append(tm)
            new.append(tm)
            on_event({"t": "message", "message": tm})
    return {"new_messages": new, "content": res["content"] if res else "", "reasoning": reasoning, "tool_calls": trace,
            "rounds": rnd, "finish_reason": res["finish_reason"] if res else None, "timings_list": timings}


# ---------- status and settings ----------

_settings_cache = {"t": 0.0, "v": None}


def _tokens(cmdline):
    return [t.strip('"') for t in re.findall(r'"[^"]*"|\S+', cmdline or "")]


def parse_server_cmdline(cmdline):
    tok = _tokens(cmdline)

    def val(*flags):
        for i, t in enumerate(tok):
            if t in flags and i + 1 < len(tok):
                return tok[i + 1]
        return None
    m = re.search(r"expert_used_count=int:(\d+)", cmdline or "")
    s = {"experts": int(m.group(1)) if m else None, "ctx": val("-c", "--ctx-size"), "draft": val("--spec-draft-n-max"),
         "leader": os.path.basename(val("-md", "--model-draft") or "") or None, "cache_mib": val("--moe-cache-mib"),
         "kv": val("-ctk", "--cache-type-k") or "f16", "spec_type": val("--spec-type"),
         "model": os.path.basename(val("-m", "--model") or "") or None}
    if s["experts"] is None and "-m" in tok:
        s["experts"] = "8 (model default)"  # gdx.py passes the override only when --experts != 8
    return s


def server_settings():
    """Best effort: read the running llama-server command line (finds --experts, draft, cache, ctx). Cached 30 s."""
    if time.time() - _settings_cache["t"] < 30:
        return _settings_cache["v"]
    port = urllib.parse.urlparse(CFG["model_url"]).port or 80
    lines = []
    try:
        if os.name == "nt":
            ps = ("Get-CimInstance Win32_Process -Filter \"Name like 'llama-server%'\" | "
                  "ForEach-Object { $_.CommandLine }")
            p = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                               capture_output=True, text=True, timeout=10,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            lines = [l for l in p.stdout.splitlines() if l.strip()]
        else:
            for d in Path("/proc").iterdir():
                if d.name.isdigit():
                    try:
                        c = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
                    except OSError:
                        continue
                    if "llama-server" in c:
                        lines.append(c)
    except Exception:
        lines = []
    v = None
    for l in lines:
        t = _tokens(l)
        p_ = None
        for i, x in enumerate(t):
            if x == "--port" and i + 1 < len(t):
                p_ = t[i + 1]
        if (p_ or "8080") == str(port):
            v = {"cmdline": l[:3000], **parse_server_cmdline(l)}
            break
    _settings_cache.update(t=time.time(), v=v)
    return v


def model_status(with_settings=True):
    st = {"up": False, "loading": False, "model_url": CFG["model_url"], "error": None}
    try:
        h = model_get("/health", timeout=2)
        st["up"] = h.get("status", "ok") == "ok"
    except urllib.error.HTTPError as e:
        if e.code == 503:
            st["loading"] = True
            st["error"] = "Model server is loading the model..."
        else:
            st["error"] = f"/health: HTTP {e.code}"
    except Exception:
        st["error"] = DOWN_MSG.format(url=CFG["model_url"])
        return st
    try:
        p = model_get("/props", timeout=3)
        dgs = p.get("default_generation_settings") or {}
        st["props"] = {"model_path": p.get("model_path"), "model": os.path.basename(p.get("model_path") or "") or p.get("model_alias"),
                       "model_alias": p.get("model_alias"), "n_ctx": dgs.get("n_ctx") or p.get("n_ctx"),
                       "build_info": p.get("build_info"), "total_slots": p.get("total_slots"),
                       "chat_template_caps": p.get("chat_template_caps")}
    except Exception as e:
        st["props"] = None
        st["props_error"] = str(e)
    if with_settings:
        st["settings"] = server_settings()
    st["fit"] = fit_info((st.get("props") or {}).get("model_path"))
    return st


_fit_cache = {}


def fit_info(model_path):
    """Model file size and GPU VRAM, for the "13.8 GB model on an 8 GB GPU" badge. Cached per model path."""
    if not model_path:
        return None
    if model_path in _fit_cache:
        return _fit_cache[model_path]
    v = None
    try:
        size = os.path.getsize(model_path)
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        name, total = [x.strip() for x in out[0].split(",")]
        v = {"model_gb": round(size / 1e9, 1), "vram_gb": round(int(total) / 1024), "gpu": name}
    except Exception:
        pass
    _fit_cache[model_path] = v
    return v


# ---------- reliability suite ----------

FILLER = [
    "The committee met on Tuesday to review the quarterly maintenance schedule for the east wing.",
    "Several members noted that the lighting in the main corridor had been replaced earlier in the year.",
    "A long discussion followed about the color of the new carpet in the reading room.",
    "The gardeners planted rows of lavender along the north path, which visitors seemed to enjoy.",
    "Rain delayed the delivery of new chairs by almost two weeks, but they arrived in good condition.",
    "The cafeteria introduced a soup of the day, and lentil soup quickly became the favorite.",
    "Someone suggested moving the notice board closer to the entrance so more people would read it.",
    "The heating system was inspected and found to be working within normal limits.",
    "A small group volunteered to sort the old magazines that had piled up in the basement.",
    "The parking lot was repainted, and the lines are now much easier to see at night.",
    "Visitors often ask for directions to the garden, so new signs were ordered.",
    "The annual photo of the staff was taken on the front steps on a bright and windy morning.",
    "Two printers on the second floor were replaced with a single faster machine.",
    "The library extended its opening hours on Thursdays until eight in the evening.",
    "A local school class visited and asked many questions about the history of the building.",
    "The roof gutters were cleaned after the autumn leaves had blocked them again.",
    "New recycling bins were placed next to each staircase with clear labels in three colors.",
    "The elevator was out of service for a day while a technician replaced a worn cable.",
    "Coffee consumption rose sharply during the winter months, according to the kitchen log.",
    "The fire drill went smoothly, and everyone left the building in under four minutes.",
]


def filler_text(words, seed=7):
    rnd, out, n = random.Random(seed), [], 0
    while n < words:
        s = rnd.choice(FILLER)
        out.append(s)
        n += len(s.split())
    return " ".join(out)


def load_tasks():
    return json.loads(TASKS_FILE.read_text(encoding="utf-8"))


def task_prompt(task):
    p = task["prompt"]
    if "{filler}" in p:
        p = p.replace("{filler}", filler_text(int(task.get("filler_words", 1500))))
    return p


NUM_RE = r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?"


def _to_float(s):
    return float(s.replace(",", ""))


def final_number(text):
    t = text.replace("**", "").replace("$", "")
    m = re.findall(r"(?i)answer\s*[:=]\s*(" + NUM_RE + ")", t)
    if m:
        return _to_float(m[-1])
    m = re.findall(NUM_RE, t)
    return _to_float(m[-1]) if m else None


def strip_fences(text):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def validate_schema(v, s, path="$"):
    """A small JSON Schema subset: type, required, properties, additionalProperties=false, items, enum, min/max."""
    errs = []
    types = s.get("type")
    if types:
        tl = types if isinstance(types, list) else [types]
        ok = any((t == "object" and isinstance(v, dict)) or (t == "array" and isinstance(v, list)) or
                 (t == "string" and isinstance(v, str)) or (t == "boolean" and isinstance(v, bool)) or
                 (t == "null" and v is None) or
                 (t == "integer" and isinstance(v, int) and not isinstance(v, bool)) or
                 (t == "integer" and isinstance(v, float) and v.is_integer()) or
                 (t == "number" and isinstance(v, (int, float)) and not isinstance(v, bool)) for t in tl)
        if not ok:
            return [f"{path}: expected {types}, got {type(v).__name__}"]
    if "enum" in s and v not in s["enum"]:
        errs.append(f"{path}: {v!r} not in {s['enum']}")
    if isinstance(v, dict):
        for k in s.get("required", []):
            if k not in v:
                errs.append(f"{path}: missing key '{k}'")
        props = s.get("properties", {})
        for k, sub in props.items():
            if k in v:
                errs += validate_schema(v[k], sub, f"{path}.{k}")
        if s.get("additionalProperties") is False:
            for k in v:
                if k not in props:
                    errs.append(f"{path}: extra key '{k}'")
    if isinstance(v, list):
        if "minItems" in s and len(v) < s["minItems"]:
            errs.append(f"{path}: fewer than {s['minItems']} items")
        if "maxItems" in s and len(v) > s["maxItems"]:
            errs.append(f"{path}: more than {s['maxItems']} items")
        if "items" in s:
            for i, it in enumerate(v):
                errs += validate_schema(it, s["items"], f"{path}[{i}]")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in s and v < s["minimum"]:
            errs.append(f"{path}: {v} < {s['minimum']}")
        if "maximum" in s and v > s["maximum"]:
            errs.append(f"{path}: {v} > {s['maximum']}")
    return errs


def _subst(s):
    now = datetime.datetime.now()
    return str(s).replace("{year}", str(now.year)).replace("{date}", now.strftime("%Y-%m-%d"))


def _words(text):
    return re.findall(r"[A-Za-z0-9\u00c0-\uffff][\w'.\-\u00c0-\uffff]*", text)


def check_one(c, task, tr):
    """Returns None when the check passes, else a short failure text."""
    text = tr["content"].strip()
    ic = c.get("ignore_case", True)
    norm = (lambda s: s.lower()) if ic else (lambda s: s)
    t = c["type"]
    if t == "contains":
        vals = c["value"] if isinstance(c["value"], list) else [c["value"]]
        miss = [v for v in vals if norm(_subst(v)) not in norm(text)]
        return f"does not contain {miss}" if miss else None
    if t == "contains_any":
        return None if any(norm(_subst(v)) in norm(text) for v in c["values"]) else "contains none of the accepted phrases"
    if t == "not_contains":
        bad = [v for v in c["values"] if norm(v) in norm(text)]
        return f"contains {bad}" if bad else None
    if t == "regex":
        return None if re.search(c["pattern"], text, (re.I if ic else 0) | re.M) else f"no match for /{c['pattern']}/"
    if t == "not_regex":
        return f"matches /{c['pattern']}/" if re.search(c["pattern"], text, (re.I if ic else 0) | re.M) else None
    if t == "final_number":
        tol = c.get("tol", 0.01)
        if c.get("mode") == "any":  # any number in the reply (for replies that restate inputs or rounding digits)
            nums = [_to_float(x) for x in re.findall(NUM_RE, text.replace("**", "").replace("$", ""))]
            return None if any(abs(x - c["value"]) <= tol for x in nums) else f"no number equal to {c['value']} in the reply"
        n = final_number(text)
        if n is None:
            return "no number in the answer"
        return None if abs(n - c["value"]) <= tol else f"final number {n:g}, expected {c['value']}"
    if t == "tool_called":
        calls = [x for x in tr["tool_calls"] if x["name"] == c["name"]]
        if len(calls) < c.get("min_count", 1):
            return f"{c['name']} not called" + (f" (called: {[x['name'] for x in tr['tool_calls']]})" if tr["tool_calls"] else "")
        if "value" in c:
            got = []
            for x in calls:
                try:
                    v = tools.calc((x["args"] or {}).get("expression", ""))
                    got.append(v)
                    if abs(v - c["value"]) <= c.get("tol", 1e-6) * max(1.0, abs(c["value"])):
                        return None
                except Exception:
                    got.append("error")
            return f"no {c['name']} call evaluates to {c['value']} (got {got})"
        return None
    if t == "tool_not_called":
        return f"{c['name']} was called" if any(x["name"] == c["name"] for x in tr["tool_calls"]) else None
    if t in ("json_schema", "json_fields"):
        try:
            v = json.loads(strip_fences(text))
        except ValueError as e:
            return f"not valid JSON ({e})"
        if t == "json_schema":
            schema = c.get("schema") or task["response_format"]["json_schema"]["schema"]
            errs = validate_schema(v, schema)
            return "; ".join(errs[:4]) if errs else None
        if not isinstance(v, dict):
            return "JSON is not an object"
        errs = []
        for k, want in c["fields"].items():
            got = v.get(k)
            if isinstance(want, (int, float)) and not isinstance(want, bool):
                try:
                    g = float(str(got).replace(",", "").replace("$", ""))
                    if abs(g - want) > c.get("tol", 0.01):
                        errs.append(f"{k}={got!r}, expected {want}")
                except (TypeError, ValueError):
                    errs.append(f"{k}={got!r}, expected {want}")
            elif norm(str(want)) not in norm(str(got if got is not None else "")):
                errs.append(f"{k}={got!r}, expected to contain {want!r}")
        return "; ".join(errs) if errs else None
    if t == "bullets":
        lines = [l for l in text.splitlines() if l.strip()]
        bl = [l for l in lines if re.match(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+\S", l)]
        if len(bl) != c["count"]:
            return f"{len(bl)} bullet points, expected {c['count']}"
        if c.get("only") and len(bl) != len(lines):
            return f"{len(lines) - len(bl)} non-bullet line(s) besides the bullets"
        return None
    if t == "all_caps":
        letters = [ch for ch in text if ch.isalpha()]
        if len(letters) < c.get("min_letters", 1):
            return "too short"
        low = sum(ch.islower() for ch in letters)
        return f"{low} lowercase letter(s)" if low else None
    if t == "max_words":
        n = len(_words(text))
        return f"{n} words, max {c['value']}" if n > c["value"] else None
    if t == "min_words":
        n = len(_words(text))
        return f"{n} words, min {c['value']}" if n < c["value"] else None
    if t == "python_asserts":
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
        code = next((b for b in reversed(blocks) if f"def {c['function']}" in b), None)
        if code is None:
            code = text if f"def {c['function']}" in text and "```" not in text else None
        if code is None:
            return f"no code defining {c['function']}()"
        prog = (code + "\n\n_asserts = " + repr(list(c["asserts"])) + "\n_failed = []\nfor _a in _asserts:\n"
                "    try:\n        exec(_a)\n    except Exception as _e:\n"
                "        _failed.append(_a + ' -> ' + type(_e).__name__ + (': ' + str(_e) if str(_e) else ''))\n"
                "print('ASSERTS_FAILED: ' + ' | '.join(_failed) if _failed else 'ALL_ASSERTS_PASSED')\n")
        r = tools.run_python(prog, timeout=10)
        if "ALL_ASSERTS_PASSED" in r["stdout"]:
            return None
        m = re.search(r"ASSERTS_FAILED: (.*)", r["stdout"])
        err = m.group(1) if m else (r.get("error") or (r["stderr"].strip().splitlines() or ["no output"])[-1])
        return "hidden asserts failed: " + err.strip()[:400]
    if t == "note_saved":
        notes = tr["notes"]
        if not notes:
            return "no note saved"
        return None if any(norm(_subst(c["contains"])) in norm(n["text"] + " " + n.get("title", "")) for n in notes) \
            else f"no saved note contains {c['contains']!r}"
    return f"unknown check type {t}"


def run_trial(task, temp, thinking, defaults):
    msgs = []
    if task.get("system"):
        msgs.append({"role": "system", "content": task["system"]})
    msgs.append({"role": "user", "content": task_prompt(task)})
    notes = tools.NoteStore(None)  # suite notes stay in memory
    mt = task.get("max_tokens_thinking", defaults.get("max_tokens_thinking", 3000)) if thinking \
        else task.get("max_tokens", defaults.get("max_tokens", 700))
    opts = {"temperature": temp, "thinking": thinking, "max_tokens": mt, "response_format": task.get("response_format")}
    t0 = time.time()
    tr = {"content": "", "reasoning": "", "tool_calls": [], "notes": [], "error": None, "finish_reason": None}
    try:
        r = run_agent(msgs, tools.functions_for(task.get("tools", [])), opts, lambda e: None,
                      should_stop=lambda: SUITE["stop"], notes=notes)
        tr.update(content=r["content"], reasoning=r["reasoning"], tool_calls=r["tool_calls"], finish_reason=r["finish_reason"])
        tl = r["timings_list"]
    except (ModelError, ModelDown) as e:
        tr["error"], tl = str(e), []
        if isinstance(e, ModelDown):
            raise
    tr["notes"] = notes.load()
    fails = [f"error: {tr['error']}"] if tr["error"] else []
    if not tr["error"]:
        for c in task.get("checks", []):
            try:
                f = check_one(c, task, tr)
            except Exception as e:
                f = f"check {c.get('type')} crashed: {type(e).__name__}: {e}"
            if f:
                fails.append(f"{c['type']}: {f}")
    pn = sum(t.get("predicted_n", 0) for t in tl)
    pms = sum(t.get("predicted_ms", 0) for t in tl)
    return {"pass": not fails, "failures": fails, "output": tr["content"][:4000], "reasoning": tr["reasoning"][:2000],
            "tool_calls": [{"name": x["name"], "args": x["args"], "result": str(x["result"])[:500]} for x in tr["tool_calls"]],
            "finish_reason": tr["finish_reason"], "predicted_n": pn, "predicted_ms": round(pms, 1),
            "tok_s": round(pn / pms * 1000, 2) if pms else None,
            "draft_n": sum(t.get("draft_n", 0) for t in tl), "draft_n_accepted": sum(t.get("draft_n_accepted", 0) for t in tl),
            "prompt_n": sum(t.get("prompt_n", 0) for t in tl), "prompt_ms": round(sum(t.get("prompt_ms", 0) for t in tl), 1),
            "elapsed_s": round(time.time() - t0, 2)}


SUITE = {"running": False, "stop": False, "done": 0, "total": 0, "current": "", "rows": [], "error": None,
         "file": None, "config": None, "started": None, "summary": None}
SUITE_LOCK = threading.Lock()


def tkey(temp):
    return f"{float(temp):g}"  # 0.0 -> "0", 0.7 -> "0.7" (same as JavaScript String())


def summarize(rows, temps):
    summ = {}
    for temp in temps:
        rs = [r for r in rows if r["temp"] == temp]
        trials = [t for r in rs for t in r["trials"]]
        pn = sum(t["predicted_n"] for t in trials)
        pms = sum(t["predicted_ms"] for t in trials)
        dn = sum(t["draft_n"] for t in trials)
        da = sum(t["draft_n_accepted"] for t in trials)
        summ[tkey(temp)] = {"trials": len(trials), "passed": sum(t["pass"] for t in trials),
                           "pass_rate": round(sum(t["pass"] for t in trials) / len(trials), 4) if trials else None,
                           "tasks_all_pass": sum(1 for r in rs if r["trials"] and r["passes"] == len(r["trials"])),
                           "tasks": len(rs), "tok_s": round(pn / pms * 1000, 2) if pms else None,
                           "draft_accept": round(da / dn, 4) if dn else None}
    return summ


def _row_view(r, full):
    v = {k: r[k] for k in ("id", "category", "temp", "n", "passes")}
    v["done"] = len(r["trials"])
    pn = sum(t["predicted_n"] for t in r["trials"])
    pms = sum(t["predicted_ms"] for t in r["trials"])
    v["tok_s"] = round(pn / pms * 1000, 2) if pms else None
    v["trials"] = r["trials"] if full else [t for t in r["trials"] if not t["pass"]]
    return v


def suite_view(full=False):
    with SUITE_LOCK:
        v = {k: SUITE[k] for k in ("running", "done", "total", "current", "error", "file", "config", "started", "summary")}
        v["rows"] = [_row_view(r, full) for r in SUITE["rows"]]
    return v


def suite_worker(cfg):
    try:
        data = load_tasks()
        tasks = [t for t in data["tasks"] if not t.get("disabled")]
        defaults = data.get("defaults", {})
        _settings_cache["t"] = 0.0  # re-read the llama-server flags: gdx.py may have been restarted
        status = model_status()
        if not status["up"]:
            raise ModelDown(status["error"] or DOWN_MSG.format(url=CFG["model_url"]))
        with SUITE_LOCK:
            SUITE["model"] = status
            SUITE["rows"] = [{"id": t["id"], "category": t.get("category", ""), "temp": temp, "n": cfg["n"], "passes": 0,
                              "trials": []} for temp in cfg["temps"] for t in tasks]
            SUITE["total"] = len(SUITE["rows"]) * cfg["n"]
        byid = {t["id"]: t for t in tasks}
        for row in SUITE["rows"]:
            for i in range(cfg["n"]):
                if SUITE["stop"]:
                    raise Stopped()
                with SUITE_LOCK:
                    SUITE["current"] = f"{row['id']} (temp {row['temp']}, run {i + 1}/{cfg['n']})"
                tr = run_trial(byid[row["id"]], row["temp"], cfg["thinking"], defaults)
                with SUITE_LOCK:
                    row["trials"].append(tr)
                    row["passes"] += tr["pass"]
                    SUITE["done"] += 1
    except Stopped:
        SUITE["error"] = "stopped by user"
    except ModelDown as e:
        SUITE["error"] = str(e)
    except Exception as e:
        SUITE["error"] = f"{type(e).__name__}: {e}"
    finally:
        with SUITE_LOCK:
            SUITE["summary"] = summarize(SUITE["rows"], cfg["temps"])
            SUITE["current"] = ""
            if SUITE["done"]:
                RESULTS_DIR.mkdir(exist_ok=True)
                name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json"
                out = {"timestamp": SUITE["started"], "finished": datetime.datetime.now().isoformat(timespec="seconds"),
                       "label": cfg.get("label", ""), "config": cfg, "complete": SUITE["error"] is None,
                       "error": SUITE["error"], "model": SUITE.get("model"), "summary": SUITE["summary"],
                       "tasks": SUITE["rows"]}
                (RESULTS_DIR / name).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
                SUITE["file"] = name
            SUITE["running"] = False


def suite_start(body):
    with SUITE_LOCK:
        if SUITE["running"]:
            return False, "a suite run is already in progress"
        n = max(1, min(50, int(body.get("n", 3))))
        temps = [0.0] + ([0.7] if body.get("also_07") else [])
        cfg = {"n": n, "temps": temps, "thinking": bool(body.get("thinking", False)),
               "label": str(body.get("label", ""))[:100]}
        SUITE.update(running=True, stop=False, done=0, total=0, current="starting", rows=[], error=None, file=None,
                     config=cfg, started=datetime.datetime.now().isoformat(timespec="seconds"), summary=None, model=None)
    threading.Thread(target=suite_worker, args=(cfg,), daemon=True).start()
    return True, "started"


def list_results():
    out = []
    if not RESULTS_DIR.exists():
        return out
    for f in sorted(RESULTS_DIR.glob("*.json"), reverse=True):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        m = d.get("model") or {}
        per_task = {}
        for r in d.get("tasks", []):
            if r.get("trials"):
                per_task.setdefault(r["id"], {})[tkey(r["temp"])] = round(r["passes"] / len(r["trials"]), 3)
        out.append({"file": f.name, "timestamp": d.get("timestamp"), "label": d.get("label"), "config": d.get("config"),
                    "complete": d.get("complete"), "summary": d.get("summary"),
                    "model": (m.get("props") or {}).get("model"), "n_ctx": (m.get("props") or {}).get("n_ctx"),
                    "settings": {k: v for k, v in (m.get("settings") or {}).items() if k != "cmdline"},
                    "per_task": per_task})
    return out


# ---------- HTTP ----------

class Handler(BaseHTTPRequestHandler):
    server_version = "GDXChat/1.0"

    def log_message(self, fmt, *args):
        pass  # quiet

    def _host_ok(self):
        """Refuse requests from other sites (DNS rebinding / cross-site POST): this server can run code."""
        port = CFG["port"]
        ok_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "") not in ok_hosts:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin in {f"http://{h}" for h in ok_hosts}

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 5_000_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "forbidden host/origin"})
        u = urllib.parse.urlparse(self.path)
        p = u.path
        if p in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/status":
            return self._send(200, model_status(with_settings="settings=1" in (u.query or "")))
        if p == "/api/tools":
            return self._send(200, [{"id": k, "label": v[0], "functions": v[1], "default": v[2], "warning": v[3]}
                                    for k, v in tools.SWITCHES.items()])
        if p == "/api/tasks":
            try:
                return self._send(200, load_tasks())
            except Exception as e:
                return self._send(500, {"error": f"tasks.json: {e}"})
        if p == "/api/suite":
            return self._send(200, suite_view(full="full=1" in (u.query or "")))
        if p == "/api/results":
            return self._send(200, list_results())
        if p.startswith("/api/results/"):
            name = os.path.basename(urllib.parse.unquote(p[len("/api/results/"):]))
            f = RESULTS_DIR / name
            if not name.endswith(".json") or not f.exists():
                return self._send(404, {"error": "not found"})
            return self._send(200, f.read_bytes())
        if p == "/api/notes":
            return self._send(200, tools.NoteStore(tools.NOTES_FILE).load())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._host_ok() or "application/json" not in self.headers.get("Content-Type", ""):
            return self._send(403, {"error": "forbidden"})
        p = urllib.parse.urlparse(self.path).path
        try:
            body = self._body()
        except Exception as e:
            return self._send(400, {"error": f"bad request: {e}"})
        if p == "/api/chat":
            return self.chat(body)
        if p == "/api/suite/start":
            ok, msg = suite_start(body)
            return self._send(200 if ok else 409, {"ok": ok, "message": msg})
        if p == "/api/suite/stop":
            SUITE["stop"] = True
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})

    def chat(self, body):
        """Streams newline-delimited JSON events (see run_agent) until the turn is done."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        gone = {"v": False}

        def emit(ev):
            if gone["v"]:
                return
            try:
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                gone["v"] = True  # browser closed the connection (Stop button)

        msgs = []
        if str(body.get("system", "")).strip():
            msgs.append({"role": "system", "content": body["system"]})
        for m in body.get("messages", []):
            if m.get("role") in ("user", "assistant", "tool"):
                mm = {k: m[k] for k in ("role", "content", "tool_calls", "tool_call_id", "name") if k in m}
                if mm.get("content") is None:
                    mm["content"] = ""
                msgs.append(mm)
        fnames = tools.functions_for(body.get("tools", []))
        opts = {"temperature": body.get("temperature", 0.7), "thinking": body.get("thinking", True),
                "max_tokens": body.get("max_tokens") or None}
        try:
            r = run_agent(msgs, fnames, opts, emit, should_stop=lambda: gone["v"])
            emit({"t": "done", "finish_reason": r["finish_reason"], "rounds": r["rounds"]})
        except Stopped:
            pass
        except ModelDown as e:
            emit({"t": "error", "down": True, "message": str(e)})
        except ModelError as e:
            emit({"t": "error", "message": f"Model server error: {e}"})
        except Exception as e:
            emit({"t": "error", "message": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model-url", default="http://127.0.0.1:8089")
    a = ap.parse_args()
    CFG.update(port=a.port, model_url=a.model_url.rstrip("/"))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"GDX chat: http://127.0.0.1:{a.port}  (model server: {CFG['model_url']})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
