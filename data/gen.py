"""Generate Leader training data: the Trailer's own greedy answers to the training prompts.

Starts llama-server (release build) with N parallel slots, sends prompts concurrently, and appends one JSON line per
prompt to data/gen/gen.jsonl: {i, kind, think, prompt_tokens, gen_tokens, stop}. Resumable: done ids are skipped.

Usage: python data/gen.py [--prompts data/prompts_train.jsonl] [--limit N] [--np 4] -- <extra llama-server args>
Prompt file: one JSON object per line, {"prompt": str, "kind": str, "think": bool}. Not shipped: bring your own.
Env: GOLDI_SERVER (llama-server binary), GOLDI_MODEL (Trailer GGUF), GOLDI_GEN_OUT (output file).
"""
import json, os, subprocess, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

G = Path(__file__).resolve().parents[1]
EXE = ".exe" if os.name == "nt" else ""
# any llama-server works here (no GDX kernels needed); env GOLDI_SERVER overrides
SERVER = Path(os.environ["GOLDI_SERVER"]) if os.environ.get("GOLDI_SERVER") else G / "llama.cpp" / "build" / "bin" / f"llama-server{EXE}"
MODEL = Path(os.environ["GOLDI_MODEL"]) if os.environ.get("GOLDI_MODEL") else G / "models" / "Qwen3-30B-A3B-Q4_K_M.gguf"
PORT = 8091
OUT = Path(os.environ["GOLDI_GEN_OUT"]) if os.environ.get("GOLDI_GEN_OUT") else G / "data" / "gen" / "gen.jsonl"


def fmt(user, think):
    if think:
        return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def post(path, body, timeout=1800):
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


def main():
    argv = sys.argv[1:sys.argv.index("--")] if "--" in sys.argv else sys.argv[1:]
    extra = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    limit = None; n_par = 4; prompts_path = G / "data" / "prompts_train.jsonl"
    for i, a in enumerate(argv):
        if a == "--limit": limit = int(argv[i + 1])
        if a == "--np": n_par = int(argv[i + 1])
        if a == "--prompts": prompts_path = Path(argv[i + 1])
    prompts = [json.loads(l) for l in open(prompts_path, encoding="utf-8")]
    if limit: prompts = prompts[:limit]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        for l in open(OUT, encoding="utf-8"):
            try: done.add(json.loads(l)["i"])
            except Exception: pass
    todo = [(i, p) for i, p in enumerate(prompts) if i not in done]
    print(f"prompts {len(prompts)}, done {len(done)}, todo {len(todo)}", flush=True)
    if not todo: return

    args = [str(SERVER), "-m", str(MODEL), "--port", str(PORT), "-c", str(3072 * n_par), "-np", str(n_par),
            "-t", "8", "-fa", "on", "--no-webui", "--cache-ram", "0"] + extra
    log = open(OUT.parent / "server.log", "w")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    lock = threading.Lock(); stats = {"n": 0, "tok": 0, "t0": time.time()}
    try:
        while not healthy():
            if proc.poll() is not None: raise RuntimeError(f"server exited, see {OUT.parent / 'server.log'}")
            time.sleep(1)
        out = open(OUT, "a", encoding="utf-8")

        def work(item):
            i, p = item
            text = fmt(p["prompt"], p["think"])
            n_pred = 1536 if p["think"] else 1024
            r = post("/completion", {"prompt": text, "n_predict": n_pred, "temperature": 0, "cache_prompt": False,
                                     "return_tokens": True})
            ptoks = post("/tokenize", {"content": text, "parse_special": True})["tokens"]
            rec = {"i": i, "kind": p["kind"], "think": p["think"], "prompt_tokens": ptoks,
                   "gen_tokens": r.get("tokens") or [], "stop": r.get("stop_type") or r.get("stopped_eos")}
            with lock:
                out.write(json.dumps(rec) + "\n"); out.flush()
                stats["n"] += 1; stats["tok"] += len(rec["gen_tokens"])
                if stats["n"] % 20 == 0:
                    el = time.time() - stats["t0"]
                    print(f"{stats['n']}/{len(todo)} done, {stats['tok']} tokens, {stats['tok']/el:.1f} tok/s aggregate", flush=True)

        with ThreadPoolExecutor(n_par) as ex:
            list(ex.map(work, todo))
        out.close()
    finally:
        proc.terminate()
        try: proc.wait(30)
        except Exception: proc.kill()
        log.close()


if __name__ == "__main__":
    main()
