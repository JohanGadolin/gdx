"""Speed comparison: stock llama.cpp and Ollama with the same prompts and output length as `gdx bench`.

Same GGUF file, same 3 prompts (code, prose, list) from bench/serve_bench.py, same no-think Qwen3 chat format,
2 runs per prompt, up to 512 generated tokens, greedy (temperature 0), prompt cache off, one warm-up request first.
The number is decode speed (generated tokens / generation time, as reported by the engine). Prompt time is not included.

  # stock llama.cpp (any llama-server binary); flags after -- go to llama-server
  python bench/compare/compare.py llamacpp LABEL --server PATH/llama-server --model PATH/model.gguf -- -ngl 99 --n-cpu-moe 30 -fa on -t 8

  # Ollama (must be running; the model must exist, see README.md in this folder)
  python bench/compare/compare.py ollama LABEL --ollama-model gdx-compare-q3 [--num-gpu N] [--num-thread N]

Appends one JSON line per run to bench/compare/results.jsonl and prints a summary line.
"""
import argparse, json, os, subprocess, sys, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from serve_bench import PROMPTS, N_PREDICT, fmt  # noqa: E402  (the exact gdx bench prompts)

RESULTS = HERE / "results.jsonl"
REPS = 2


def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def vram_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


class PeakVram:
    def __init__(self):
        self.peak, self.stop = 0, False
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop:
            try:
                self.peak = max(self.peak, vram_used())
            except Exception:
                pass
            time.sleep(0.5)


def summarize(engine, label, rows, extra):
    tg = [x["tok_s"] for v in rows.values() for x in v]
    s = {"engine": engine, "label": label, "tok_s_avg": round(sum(tg) / len(tg), 2),
         "tok_s": {k: round(sum(x["tok_s"] for x in v) / len(v), 2) for k, v in rows.items()},
         "tokens": {k: [x["n"] for x in v] for k, v in rows.items()},
         "date": time.strftime("%Y-%m-%d %H:%M"), **extra}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(s) + "\n")
    print(json.dumps(s))
    return s


def run_llamacpp(a, flags):
    port = a.port
    url = f"http://127.0.0.1:{port}"
    args = [a.server, "-m", a.model, "--port", str(port), "-c", "4096", "-np", "1", "--no-webui"] + flags
    log = open(HERE / f"server_{a.label}.log", "w")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    peak = PeakVram()
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {proc.returncode}, see {log.name}")
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() - t0 > 900:
                raise RuntimeError("llama-server did not start in 900 s")
            time.sleep(1)
        load_s = time.time() - t0
        post(url + "/completion", {"prompt": fmt("Say hello."), "n_predict": 32, "temperature": 0, "cache_prompt": False})
        rows = {}
        for name, p in PROMPTS.items():
            rows[name] = []
            for _ in range(REPS):
                r = post(url + "/completion", {"prompt": fmt(p), "n_predict": N_PREDICT, "temperature": 0,
                                               "cache_prompt": False})
                t = r["timings"]
                rows[name].append({"tok_s": t["predicted_per_second"], "n": t["predicted_n"]})
        flags_out = [Path(x).name if os.path.exists(x) else x for x in flags]  # file names only, no local paths
        return summarize("llama.cpp", a.label, rows, {"model_file": Path(a.model).name, "flags": flags_out,
                                                     "load_s": round(load_s, 1), "peak_vram_mib": peak.peak})
    finally:
        peak.stop = True
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
        log.close()


def run_ollama(a):
    url = a.ollama_url.rstrip("/")
    opts = {"temperature": 0, "top_k": 1, "seed": 0, "num_predict": N_PREDICT, "num_ctx": 4096}
    if a.num_gpu is not None:
        opts["num_gpu"] = a.num_gpu
    if a.num_thread is not None:
        opts["num_thread"] = a.num_thread

    def gen(prompt, n=None):
        o = dict(opts, num_predict=n or N_PREDICT)
        # raw: the prompt goes in as written (same chat format as gdx bench), no Ollama template
        return post(url + "/api/generate", {"model": a.ollama_model, "prompt": prompt, "raw": True, "stream": False,
                                            "options": o, "keep_alive": "10m"})

    peak = PeakVram()
    try:
        t0 = time.time()
        gen(fmt("Say hello."), 32)  # loads the model, then warm-up
        load_s = time.time() - t0
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout.strip()
        rows = {}
        for name, p in PROMPTS.items():
            rows[name] = []
            for _ in range(REPS):
                r = gen(fmt(p))
                rows[name].append({"tok_s": r["eval_count"] / (r["eval_duration"] / 1e9), "n": r["eval_count"]})
        return summarize("ollama", a.label, rows, {"model": a.ollama_model, "options": opts, "ollama_ps": ps,
                                                  "load_s": round(load_s, 1), "peak_vram_mib": peak.peak})
    finally:
        peak.stop = True
        try:  # unload the model so the next run starts with free VRAM
            post(url + "/api/generate", {"model": a.ollama_model, "keep_alive": 0}, timeout=60)
        except Exception:
            pass


def main():
    argv = sys.argv[1:]
    flags = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", choices=["llamacpp", "ollama"])
    ap.add_argument("label")
    ap.add_argument("--server", help="llama-server binary (llamacpp)")
    ap.add_argument("--model", default=str(HERE.parents[1] / "models" / "Qwen3-30B-A3B-UD-Q3_K_XL.gguf"))
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ollama-model", default="gdx-compare-q3")
    ap.add_argument("--ollama-url", default=os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--num-gpu", type=int, default=None, help="Ollama: layers on the GPU (default: Ollama decides)")
    ap.add_argument("--num-thread", type=int, default=None, help="Ollama: CPU threads (default: Ollama decides)")
    a = ap.parse_args(argv)
    if a.engine == "llamacpp":
        if not a.server:
            sys.exit("--server is required for llamacpp")
        run_llamacpp(a, flags)
    else:
        run_ollama(a)


if __name__ == "__main__":
    main()
