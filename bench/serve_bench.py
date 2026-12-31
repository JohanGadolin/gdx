"""GDX baseline driver: start llama-server with a config, time real generations, record VRAM.

Usage: python serve_bench.py <label> -- <extra llama-server args...>
Appends one JSON line per run to bench/serve_results.jsonl.
"""
import json, os, subprocess, sys, time, threading, urllib.request
from pathlib import Path

G = Path(__file__).resolve().parents[1]
EXE = ".exe" if os.name == "nt" else ""
# patched build from tools/setup_llama.*; env GOLDI_SERVER / GOLDI_MODEL override (gdx bench sets both)
SERVER = Path(os.environ["GOLDI_SERVER"]) if os.environ.get("GOLDI_SERVER") else G / "llama.cpp" / "build" / "bin" / f"llama-server{EXE}"
MODEL = Path(os.environ["GOLDI_MODEL"]) if os.environ.get("GOLDI_MODEL") else G / "models" / "Qwen3-30B-A3B-UD-Q3_K_XL.gguf"
PORT = 8089
N_PREDICT = 512

# No-think Qwen3 chat format, written out so the template cannot change between runs.
THINK = os.environ.get("GOLDI_THINK") == "1"

def fmt(user):
    if THINK:  # thinking mode: the model writes its own <think> block
        return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

PROMPTS = {
    "code": "Write a Python module that implements an LRU cache class with get, put and a capacity, plus pytest unit tests for it.",
    "prose": "Explain to a new engineer why the sky is blue and why sunsets are red. Use plain language and three paragraphs.",
    "list": "List twenty countries in Europe with their capital cities, one per line, in the form Country - Capital.",
}

def post(path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def healthy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False

def vram_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])

def main():
    label = sys.argv[1]
    extra = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = [str(SERVER), "-m", str(MODEL), "--port", str(PORT), "-c", "4096", "-np", "1",
            "-t", "8", "-fa", "on", "--no-webui"] + extra
    log = open(G / "bench" / f"server_{label}.log", "w")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    peak = [0]; stop = [False]
    def watch():
        while not stop[0]:
            try: peak[0] = max(peak[0], vram_used())
            except Exception: pass
            time.sleep(0.5)
    threading.Thread(target=watch, daemon=True).start()
    try:
        t0 = time.time()
        while not healthy():
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode}, see server_{label}.log")
            if time.time() - t0 > 600:
                raise RuntimeError("server did not become healthy in 600 s")
            time.sleep(1)
        load_s = time.time() - t0
        # warm-up (fills caches, JIT, etc.)
        post("/completion", {"prompt": fmt("Say hello."), "n_predict": 32, "temperature": 0, "cache_prompt": False})
        rows = {}
        for name, p in PROMPTS.items():
            res = []
            for rep in range(2):
                r = post("/completion", {"prompt": fmt(p), "n_predict": N_PREDICT, "temperature": 0,
                                         "cache_prompt": False})
                t = r["timings"]
                row = {k: t.get(k) for k in ("predicted_n", "predicted_per_second", "prompt_per_second",
                                                    "draft_n", "draft_n_accepted")}
                if rep == 0:
                    row["text_head"] = r["content"][:160]; row["text_tail"] = r["content"][-160:]
                res.append(row)
            rows[name] = res
        tg = [x["predicted_per_second"] for v in rows.values() for x in v]
        summary = {"label": label, "think": THINK, "args": extra, "load_s": round(load_s, 1), "peak_vram_mib": peak[0],
                   "tg_mean": round(sum(tg) / len(tg), 2),
                   "tg_by_prompt": {k: round(sum(x["predicted_per_second"] for x in v) / len(v), 2) for k, v in rows.items()},
                   "runs": rows}
        acc = [(x["draft_n"], x["draft_n_accepted"]) for v in rows.values() for x in v if x.get("draft_n")]
        if acc:
            summary["draft_accept_rate"] = round(sum(a for _, a in acc) / max(1, sum(d for d, _ in acc)), 3)
        with open(G / "bench" / "serve_results.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        print(json.dumps({k: summary[k] for k in summary if k != "runs"}))
    finally:
        stop[0] = True
        proc.terminate()
        try: proc.wait(30)
        except Exception: proc.kill()
        log.close()

if __name__ == "__main__":
    main()
