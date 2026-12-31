"""Tools the GDX chat can hand to the model (stdlib only).

Each tool has an OpenAI function schema and a Python implementation. A UI "tool" (a switch) can expose one or
more functions: the "notes" switch exposes save_note and list_notes.
"""
import ast, datetime, html, json, math, operator, os, re, subprocess, sys, tempfile, threading, time
import urllib.error, urllib.parse, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTES_FILE = HERE / "notes.json"
OUT_CAP = 8192  # bytes of tool output returned to the model


# ---------- calculator ----------

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {name: getattr(math, name) for name in (
    "sqrt", "cbrt", "exp", "log", "log10", "log2", "log1p", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "degrees", "radians", "hypot", "floor", "ceil", "trunc",
    "factorial", "gcd", "lcm", "comb", "perm", "fabs", "isqrt", "copysign", "fmod", "exp2") if hasattr(math, name)}
_FUNCS.update({"abs": abs, "round": round, "min": min, "max": max, "pow": pow, "ln": math.log})
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf, "nan": math.nan}


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("only numbers are allowed")
    return x


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        return _num(node.value)
    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ValueError(f"unknown name: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            # keep 9**9**9 and friends from eating the CPU
            if abs(b) > 10000 or (abs(a) > 1 and abs(b) * math.log10(abs(a)) > 10000):
                raise ValueError("power too large")
        return _BIN[type(node.op)](a, b)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        args = [_eval(a) for a in node.args]
        if node.func.id in ("factorial", "comb", "perm") and any(abs(a) > 5000 for a in args):
            raise ValueError("argument too large")
        return _FUNCS[node.func.id](*args)
    raise ValueError(f"not allowed: {type(node).__name__}")


def calc(expression):
    """Evaluate an arithmetic expression safely. Returns a number; raises ValueError on bad input."""
    expr = str(expression).strip()
    expr = expr.replace("^", "**").replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-")
    if len(expr) > 500:
        raise ValueError("expression too long")
    tree = ast.parse(expr, mode="eval")
    v = _eval(tree)
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        v = int(v)
    return v


def tool_calculator(args, ctx):
    try:
        return json.dumps({"expression": args.get("expression"), "result": calc(args.get("expression", ""))})
    except ZeroDivisionError:
        return json.dumps({"error": "division by zero"})
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


# ---------- python ----------

def run_python(code, timeout=10):
    """Run code in a fresh interpreter (isolated mode) in a new temp dir. Returns dict(stdout, stderr, exit_code, timed_out)."""
    with tempfile.TemporaryDirectory(prefix="gdx_py_") as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", code], cwd=d, capture_output=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
            out = {"stdout": p.stdout, "stderr": p.stderr, "exit_code": p.returncode, "timed_out": False}
        except subprocess.TimeoutExpired as e:
            out = {"stdout": e.stdout or b"", "stderr": e.stderr or b"", "exit_code": None, "timed_out": True}
    res = {}
    for k in ("stdout", "stderr"):
        b = out[k]
        s = b[:OUT_CAP].decode("utf-8", "replace")
        if len(b) > OUT_CAP:
            s += f"\n... [truncated, {len(b)} bytes total]"
        res[k] = s
    res["exit_code"] = out["exit_code"]
    if out["timed_out"]:
        res["error"] = f"timed out after {timeout} s"
    return res


def tool_python(args, ctx):
    return json.dumps(run_python(str(args.get("code", ""))))


# ---------- time ----------

def tool_time(args, ctx):
    now = datetime.datetime.now().astimezone()
    return json.dumps({"local_time": now.strftime("%Y-%m-%d %H:%M:%S"), "weekday": now.strftime("%A"),
                       "timezone": now.tzname(), "utc_offset": now.strftime("%z"), "iso": now.isoformat(timespec="seconds")})


# ---------- web fetch ----------

def html_to_text(s):
    s = re.sub(r"(?is)<(script|style|noscript|svg|head)\b.*?</\1\s*>", " ", s)
    s = re.sub(r"(?is)<!--.*?-->", " ", s)
    s = re.sub(r"(?i)<(br|/p|/div|/li|/h[1-6]|/tr)\b[^>]*>", "\n", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()


def tool_web_fetch(args, ctx):
    url = str(args.get("url", "")).strip()
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        return json.dumps({"error": "only http:// and https:// URLs are allowed"})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; gdx-chat/1.0)",
                                               "Accept": "text/html,text/plain,application/json;q=0.9,*/*;q=0.5"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            final = r.geturl()
            if urllib.parse.urlparse(final).scheme not in ("http", "https"):
                return json.dumps({"error": "redirected to a non-http URL"})
            raw = r.read(2_000_000)
            ctype = r.headers.get("Content-Type", "")
            charset = r.headers.get_content_charset() or "utf-8"
            status = r.status
    except urllib.error.HTTPError as e:
        return json.dumps({"error": f"HTTP {e.code} {e.reason}", "url": url})
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}", "url": url})
    text = raw.decode(charset, "replace")
    if "html" in ctype or re.search(r"(?i)<html|<body|<div", text[:2000]):
        text = html_to_text(text)
    b = text.encode("utf-8")
    trunc = len(b) > OUT_CAP
    text = b[:OUT_CAP].decode("utf-8", "ignore")
    return json.dumps({"url": final, "status": status, "content_type": ctype, "truncated": trunc, "text": text})


# ---------- notes ----------

class NoteStore:
    """Notes in a JSON file (path) or only in memory (path=None, used by the reliability suite)."""
    _lock = threading.Lock()

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.mem = []

    def load(self):
        if self.path is None:
            return list(self.mem)
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def add(self, text, title=""):
        with self._lock:
            notes = self.load()
            note = {"id": len(notes) + 1, "title": title, "text": text,
                    "saved": datetime.datetime.now().isoformat(timespec="seconds")}
            notes.append(note)
            if self.path is None:
                self.mem = notes
            else:
                self.path.write_text(json.dumps(notes, indent=1, ensure_ascii=False), encoding="utf-8")
            return note


def tool_save_note(args, ctx):
    text = str(args.get("text", "")).strip()
    if not text:
        return json.dumps({"error": "empty note"})
    note = ctx["notes"].add(text[:4000], str(args.get("title", ""))[:200])
    return json.dumps({"saved": True, "id": note["id"]})


def tool_list_notes(args, ctx):
    notes = ctx["notes"].load()
    out = json.dumps({"count": len(notes), "notes": notes[-50:]}, ensure_ascii=False)
    return out[:OUT_CAP]


# ---------- registry ----------

def _fn(name, desc, props=None, required=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props or {}, "required": required or []}}}


FUNCTIONS = {
    "calculator": (_fn("calculator", "Evaluate an arithmetic expression exactly. Supports + - * / ** % //, parentheses, "
                       "math functions (sqrt, sin, cos, tan, log, log10, exp, factorial, ...) and constants pi, e, tau.",
                       {"expression": {"type": "string", "description": "for example: (12.5 * 4) / sqrt(2)"}}, ["expression"]),
                   tool_calculator),
    "python": (_fn("python", "Run Python 3 code in a fresh subprocess (10 s timeout) and return stdout and stderr. "
                   "Use print() to show results. No state is kept between calls.",
                   {"code": {"type": "string", "description": "the Python source code to run"}}, ["code"]),
               tool_python),
    "get_current_time": (_fn("get_current_time", "Get the current local date, time, weekday and timezone."), tool_time),
    "web_fetch": (_fn("web_fetch", "Fetch a web page with HTTP GET and return the first 8 KB of its text (HTML tags removed).",
                      {"url": {"type": "string", "description": "an http:// or https:// URL"}}, ["url"]),
                  tool_web_fetch),
    "save_note": (_fn("save_note", "Save a short note to persistent memory so it can be read in later conversations.",
                      {"text": {"type": "string", "description": "the note text"},
                       "title": {"type": "string", "description": "optional short title"}}, ["text"]),
                  tool_save_note),
    "list_notes": (_fn("list_notes", "List the notes saved in persistent memory."), tool_list_notes),
}

# UI switches: id -> (label, functions, enabled by default, warning)
SWITCHES = {
    "calculator": ("Calculator", ["calculator"], True, ""),
    "get_current_time": ("Current time", ["get_current_time"], True, ""),
    "notes": ("Notes (save_note / list_notes)", ["save_note", "list_notes"], True, ""),
    "python": ("Python", ["python"], False,
               "Runs model-written code on this PC with your user rights (temp dir, 10 s timeout, not a sandbox)."),
    "web_fetch": ("Web fetch", ["web_fetch"], False,
                  "The model can GET any URL, including local network addresses; page text can steer the model."),
}


def functions_for(names):
    """Expand switch ids and/or function names into a list of function names (order kept, no repeats)."""
    out = []
    for n in names or []:
        for f in (SWITCHES[n][1] if n in SWITCHES else [n] if n in FUNCTIONS else []):
            if f not in out:
                out.append(f)
    return out


def schemas(fnames):
    return [FUNCTIONS[f][0] for f in fnames if f in FUNCTIONS]


def execute(name, arguments, allowed, ctx):
    """Run one tool call. arguments is the raw JSON string from the model. Returns (parsed_args, result_text)."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except Exception as e:
        return arguments, json.dumps({"error": f"could not parse arguments as JSON: {e}"})
    if name not in allowed or name not in FUNCTIONS:
        return args, json.dumps({"error": f"tool '{name}' is not available"})
    t0 = time.time()
    try:
        res = FUNCTIONS[name][1](args, ctx)
    except Exception as e:
        res = json.dumps({"error": f"{type(e).__name__}: {e}"})
    ctx.setdefault("tool_ms", 0)
    ctx["tool_ms"] += int((time.time() - t0) * 1000)
    return args, res
