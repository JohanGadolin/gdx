"""GDX quality + speed evals: MMLU-Redux, ARC-Challenge, GSM8K, MATH-500, HumanEval on a gdx.py setup.

  gdx eval fetch                       # download the fixed samples to bench/evals/data
  gdx eval run LABEL -- <gdx flags>    # e.g. gdx eval run q3e6 -- --quant q3 --experts 6
  gdx eval report                      # table of all labels

`gdx eval ...` runs this script (python bench/evals/run_evals.py ... does the same).

Greedy (temperature 0), Qwen3 non-thinking chat format, one request at a time. Resumable: done items are skipped.
"""
import json, os, random, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

E = Path(__file__).resolve().parent
G = E.parents[1]
DATA = E / "data"
RES = E / "results"
PORT = 8093
PY = sys.executable
SEED = 1234
N = {"mmlu_redux": 7, "arc": 250, "gsm8k": 200, "math500": 120, "humaneval": 164, "ifeval": 541, "mmlu_redux_cot": 7}  # mmlu_redux: per subject
MAXTOK = {"mmlu_redux": 32, "arc": 32, "gsm8k": 768, "math500": 2048, "humaneval": 1024, "ifeval": 1280, "mmlu_redux_cot": 1024}


# ---------- data ----------

def rows(dataset, config, split, total=None):
    out, off = [], 0
    while True:
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={off}&length=100"
        for attempt in range(10):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    d = json.loads(r.read())
                break
            except Exception:
                time.sleep(15 + 15 * attempt)
        else:
            raise RuntimeError(f"fetch failed: {url}")
        out += [x["row"] for x in d["rows"]]
        off += 100
        if off >= d["num_rows_total"] or (total and off >= total):
            return out


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(SEED)
    if not (DATA / "mmlu_redux.json").exists():
        with urllib.request.urlopen("https://datasets-server.huggingface.co/splits?dataset=edinburgh-dawg/mmlu-redux-2.0") as r:
            subjects = sorted({s["config"] for s in json.loads(r.read())["splits"]})
        items = []
        for s in subjects:
            ok = [x for x in rows("edinburgh-dawg/mmlu-redux-2.0", s, "test") if x["error_type"] == "ok"]
            for i, x in enumerate(rnd.sample(ok, min(N["mmlu_redux"], len(ok)))):
                items.append({"id": f"{s}/{i}", "subject": s, "question": x["question"], "choices": x["choices"], "answer": "ABCD"[x["answer"]]})
            print("mmlu_redux", s, len(ok))
        (DATA / "mmlu_redux.json").write_text(json.dumps(items))
    if not (DATA / "arc.json").exists():
        r = rows("allenai/ai2_arc", "ARC-Challenge", "test")
        items = [{"id": x["id"], "question": x["question"], "labels": x["choices"]["label"], "choices": x["choices"]["text"], "answer": x["answerKey"]}
                 for x in rnd.sample(r, N["arc"])]
        (DATA / "arc.json").write_text(json.dumps(items))
    if not (DATA / "gsm8k.json").exists():
        r = rows("openai/gsm8k", "main", "test")
        items = [{"id": f"gsm{i}", "question": x["question"], "answer": x["answer"].split("####")[-1].strip().replace(",", "")}
                 for i, x in enumerate(rnd.sample(r, N["gsm8k"]))]
        (DATA / "gsm8k.json").write_text(json.dumps(items))
    if not (DATA / "math500.json").exists():
        r = rows("HuggingFaceH4/MATH-500", "default", "test")
        items = [{"id": x["unique_id"], "problem": x["problem"], "answer": x["answer"], "level": x["level"], "subject": x["subject"]}
                 for x in rnd.sample(r, N["math500"])]
        (DATA / "math500.json").write_text(json.dumps(items))
    if not (DATA / "humaneval.json").exists():
        r = rows("openai/openai_humaneval", "openai_humaneval", "test")
        (DATA / "humaneval.json").write_text(json.dumps([{"id": x["task_id"], **{k: x[k] for k in ("prompt", "test", "entry_point")}} for x in r]))
    if not (DATA / "ifeval.json").exists():  # all 541 IFEval prompts, from the vendored copy
        src = [json.loads(l) for l in open(E / "ifeval" / "input_data.jsonl", encoding="utf-8")]
        items = [{"id": str(x["key"]), "prompt": x["prompt"], "instruction_id_list": x["instruction_id_list"], "kwargs": x["kwargs"]}
                 for x in src]
        (DATA / "ifeval.json").write_text(json.dumps(items), encoding="utf-8")
    for f in sorted(DATA.glob("*.json")):
        print(f.name, len(json.loads(f.read_text(encoding="utf-8"))))


# ---------- prompts and grading ----------

def chat(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def mcq_prompt(question, labels, choices, subject=None):
    head = f"The following is a multiple choice question{' about ' + subject.replace('_', ' ') if subject else ''}. Answer with only the letter of the correct option.\n\n"
    return chat(head + question.strip() + "\n" + "\n".join(f"{l}. {c}" for l, c in zip(labels, choices)) + "\n\nAnswer:")


def mcq_grade(text, labels, answer):
    m = re.search(r"\b([" + "".join(labels) + r"])\b", text.strip())
    return bool(m) and m.group(1) == answer


def num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def gsm_grade(text, answer):
    text = text.replace("\u2212", "-")
    m = re.findall(r"answer is[^0-9\-]*(-?[\d,]*\.?\d+)", text, flags=re.I)
    cands = m or re.findall(r"-?[\d,]*\.?\d+", text)
    if not cands:
        return False
    v, a = num(cands[-1]), num(answer)
    return v is not None and a is not None and abs(v - a) < 1e-6


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        i = s.rfind("\\fbox")
        if i < 0:
            return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


def strip_math(s):
    # after the normalizer of the MATH paper (Hendrycks et al.), simplified
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\").replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "").replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "").replace(" .", " 0.").replace("{.", "{0.")
    s = s.replace(" ", "").rstrip(".")
    if s.startswith("."):
        s = "0" + s
    if "=" in s and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{([^}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    if re.fullmatch(r"(\d+)/(\d+)", s):
        a, b = s.split("/"); s = f"\\frac{{{a}}}{{{b}}}"
    s = re.sub(r"(\d),(\d\d\d)", r"\1\2", s)
    return s


def math_grade(text, answer):
    text = text.replace("\u2212", "-")
    b = last_boxed(text)
    if b is None:
        return False
    x, y = strip_math(b), strip_math(answer)
    if x == y:
        return True
    vx, vy = num(x), num(y)
    return vx is not None and vy is not None and abs(vx - vy) < 1e-6


def code_block(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return m[0] if m else text


def humaneval_grade(text, item):
    code = code_block(text)
    prog = (item["prompt"] + "\n\n" + code) if f"def {item['entry_point']}" in code else (item["prompt"] + code)
    prog += "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        f.write_text(prog, encoding="utf-8")
        try:
            p = subprocess.run([PY, "-I", str(f)], cwd=d, capture_output=True, timeout=15)
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def ifeval_grade(text, item):
    # official checker (google-research instruction_following_eval), prompt-level strict
    sys.path.insert(0, str(E / "ifeval"))
    from instruction_following_eval import evaluation_lib
    inp = evaluation_lib.InputExample(key=int(item["id"]), instruction_id_list=item["instruction_id_list"], prompt=item["prompt"], kwargs=item["kwargs"])
    return evaluation_lib.test_instruction_following_strict(inp, {item["prompt"]: text}).follow_all_instructions


def task_list():
    t = {}
    t["mmlu_redux"] = [(x["id"], mcq_prompt(x["question"], "ABCD", x["choices"], x["subject"]), lambda s, x=x: mcq_grade(s, "ABCD", x["answer"]))
                       for x in json.loads((DATA / "mmlu_redux.json").read_text())]
    t["arc"] = [(x["id"], mcq_prompt(x["question"], x["labels"], x["choices"]), lambda s, x=x: mcq_grade(s, x["labels"], x["answer"]))
                for x in json.loads((DATA / "arc.json").read_text())]
    t["gsm8k"] = [(x["id"], chat(x["question"] + "\n\nSolve this step by step. End with: The answer is <number>."), lambda s, x=x: gsm_grade(s, x["answer"]))
                  for x in json.loads((DATA / "gsm8k.json").read_text())]
    t["math500"] = [(x["id"], chat(x["problem"] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."), lambda s, x=x: math_grade(s, x["answer"]))
                    for x in json.loads((DATA / "math500.json").read_text())]
    t["humaneval"] = [(x["id"], chat("Complete the following Python function. Reply with the complete function in one ```python code block.\n\n```python\n" + x["prompt"] + "```"),
                       lambda s, x=x: humaneval_grade(s, x)) for x in json.loads((DATA / "humaneval.json").read_text())]
    if os.environ.get("GOLDI_EVAL_IFEVAL") == "1":  # opt-in: IFEval (541 prompts) and MMLU-Redux with reasoning, ~45 min
        t["mmlu_redux_cot"] = [(x["id"], chat(f"The following is a multiple choice question about {x['subject'].replace('_', ' ')}.\n\n" + x["question"].strip() + "\n"
                                + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", x["choices"])) + "\n\nThink step by step, then end with: Answer: <letter>"),
                                lambda s, x=x: (re.findall(r"Answer:\s*\**\s*\(?([ABCD])\b", s) or ["?"])[-1] == x["answer"])
                               for x in json.loads((DATA / "mmlu_redux.json").read_text())]
        t["ifeval"] = [(x["id"], chat(x["prompt"]), lambda s, x=x: ifeval_grade(s, x)) for x in json.loads((DATA / "ifeval.json").read_text(encoding="utf-8"))]
    return t


# ---------- server ----------

def post(body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def kill_port():
    if os.name == "nt":
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[1].endswith(f":{PORT}") and parts[3] == "LISTENING":
                subprocess.run(["taskkill", "/PID", parts[4], "/F"], capture_output=True)
    else:
        subprocess.run(["fuser", "-k", f"{PORT}/tcp"], capture_output=True)


def run(label, flags):
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f"{label}.jsonl"
    done = set()
    if out.exists():
        done = {(r["bench"], r["id"]) for r in map(json.loads, out.read_text().splitlines())}
    tasks = task_list()
    lim = int(os.environ.get("GOLDI_EVAL_LIMIT", "0"))
    if lim:
        tasks = {k: v[:lim] for k, v in tasks.items()}
    todo = sum(1 for b, v in tasks.items() for i, _, _ in v if (b, i) not in done)
    if todo == 0:
        print(label, "all done"); return
    kill_port()
    log = open(RES / f"{label}.server.log", "w")
    proc = subprocess.Popen([PY, str(G / "gdx.py"), "--port", str(PORT)] + flags, stdout=log, stderr=subprocess.STDOUT, cwd=str(G))
    try:
        t0 = time.time()
        while not healthy():
            if proc.poll() is not None:
                raise RuntimeError(f"server exited, see {log.name}")
            if time.time() - t0 > 600:
                raise RuntimeError("server not healthy after 600 s")
            time.sleep(1)
        post({"prompt": chat("Say hello."), "n_predict": 16, "temperature": 0})
        with open(out, "a", encoding="utf-8") as f:
            for bench, items in tasks.items():
                n_ok = n = 0
                for iid, prompt, grade in items:
                    if (bench, iid) in done:
                        continue
                    t = time.time()
                    r = post({"prompt": prompt, "n_predict": MAXTOK[bench], "temperature": 0, "cache_prompt": False})
                    text = r["content"]; tm = r.get("timings", {})
                    ok = bool(grade(text))
                    n += 1; n_ok += ok
                    f.write(json.dumps({"bench": bench, "id": iid, "ok": ok, "out": text, "wall_s": round(time.time() - t, 3),
                                        "n_gen": tm.get("predicted_n"), "tg": tm.get("predicted_per_second"), "pp": tm.get("prompt_per_second"),
                                        "n_prompt": tm.get("prompt_n"), "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted")}) + "\n")
                    f.flush()
                if n:
                    print(f"{label} {bench}: {n_ok}/{n} new", flush=True)
    finally:
        proc.terminate()
        kill_port()
        log.close()


# ---------- report ----------

def summarize(label):
    rs = [json.loads(l) for l in (RES / f"{label}.jsonl").read_text().splitlines()]
    s = {"label": label}
    for b in N:
        x = [r for r in rs if r["bench"] == b]
        if x:
            s[b] = (round(100 * sum(r["ok"] for r in x) / len(x), 1), len(x))
    long = [r for r in rs if (r.get("n_gen") or 0) >= 64 and r.get("tg")]
    if long:
        gen = sum(r["n_gen"] for r in long); sec = sum(r["n_gen"] / r["tg"] for r in long)
        s["tok_s"] = round(gen / sec, 2)
        s["tok_s_by_bench"] = {b: round(sum(r["n_gen"] for r in long if r["bench"] == b) / max(1e-9, sum(r["n_gen"] / r["tg"] for r in long if r["bench"] == b)), 1)
                               for b in N if any(r["bench"] == b for r in long)}
    d = [r for r in rs if r.get("draft_n")]
    if d:
        s["accept"] = round(sum(r["draft_acc"] for r in d) / sum(r["draft_n"] for r in d), 3)
    s["wall_min"] = round(sum(r["wall_s"] for r in rs) / 60, 1)
    return s


def report():
    for f in sorted(RES.glob("*.jsonl")):
        print(json.dumps(summarize(f.stem)))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "fetch":
        fetch()
    elif cmd == "run":
        rest = sys.argv[3:]
        run(sys.argv[2], rest[1:] if rest[:1] == ["--"] else rest)
    else:
        report()
