"""Multi-user throughput: N requests at the same time against one gdx.py server with N slots.

For each setup (Leader on / off) the server starts once with 8 slots, then 1, 2, 4 and 8 requests run at once.
Reports aggregate tok/s (all tokens / wall time) and the mean speed each user sees.

Usage: python bench/multiuser.py [--tokens 300] [--ctx 8192] [--out bench/multiuser_results.jsonl]
"""
import argparse, json, os, subprocess, sys, threading, time, urllib.request
from pathlib import Path

G = Path(__file__).resolve().parents[1]
PORT = 8094
PROMPTS = [
    "Write a Python function that parses a CSV file and returns the average of each numeric column.",
    "Explain how a hash map works and when its lookups get slow.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "List ten practical tips for learning a new language as an adult, with one sentence each.",
    "Explain the difference between TCP and UDP for a beginner.",
    "Write a C function that reverses a singly linked list, and explain each step.",
    "Describe the water cycle in detail.",
    "Give a step-by-step plan to train for a first 10 km run in eight weeks.",
]


def post(path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            return b"ok" in r.read()
    except Exception:
        return False


def prompt(text):
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def run_round(n, tokens):
    res = [None] * n
    def one(i):
        try:
            r = post("/completion", {"prompt": prompt(PROMPTS[i % len(PROMPTS)]), "n_predict": tokens,
                                     "temperature": 0, "ignore_eos": True, "cache_prompt": False})
            t = r.get("timings", {})
            res[i] = {"n": t.get("predicted_n", 0), "tps": t.get("predicted_per_second", 0),
                      "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted")}
        except Exception as e:
            res[i] = {"error": str(e)}
    th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    t0 = time.time()
    for t in th: t.start()
    for t in th: t.join()
    wall = time.time() - t0
    ok = [r for r in res if r and "error" not in r]
    total = sum(r["n"] for r in ok)
    return {"users": n, "ok": len(ok), "wall_s": round(wall, 2), "aggregate_tok_s": round(total / wall, 2),
            "per_user_tok_s": round(sum(r["tps"] for r in ok) / max(1, len(ok)), 2),
            "errors": [r["error"] for r in res if r and "error" in r][:2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--out", default=str(G / "bench" / "multiuser_results.jsonl"))
    a = ap.parse_args()
    for label, flags in [("leader", []), ("no_leader", ["--leader", "none"])]:
        cmd = [sys.executable, str(G / "gdx.py"), "--ctx", str(a.ctx), "--port", str(PORT)] + flags + ["-np", "8"]
        log = open(G / "bench" / f"multiuser_{label}.log", "w")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if healthy() or p.poll() is not None: break
                time.sleep(1)
            if not healthy():
                print(json.dumps({"setup": label, "error": "server did not start"})); continue
            run_round(1, 32)  # warm-up
            for n in (1, 2, 4, 8):
                r = run_round(n, a.tokens); r["setup"] = label
                print(json.dumps(r), flush=True)
                with open(a.out, "a") as f: f.write(json.dumps(r) + "\n")
        finally:
            # stop the server this script started (gdx.py and its llama-server child)
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"] if os.name == "nt" else ["kill", str(p.pid)],
                           capture_output=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
