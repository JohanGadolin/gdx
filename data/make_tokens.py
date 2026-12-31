"""Build the goldi-dump input (GDT1): chat-formatted token sequences for Leader training.

Sources:
  - data/gen/gen.jsonl      the Trailer's own greedy answers (prompt_tokens + gen_tokens), thinking or not
  - UltraChat / Magicoder   reference answers, formatted as no-think Qwen3 chat turns
The Leader's targets are not these tokens: goldi-dump records the Trailer's own greedy next token at every position.

Usage: python data/make_tokens.py <out.bin> [--n-ext 1200] [--max-len 1536] [--skip-ext K] [--gen data/gen/gen.jsonl]
                                [--tokenizer DIR_OR_HF_ID] [--ultrachat FILE.parquet] [--magicoder FILE.jsonl]
                                [--eval-prompts data/prompts_eval.jsonl]
Defaults are relative to the repo root. Missing optional inputs are skipped with a note.
  --tokenizer     models/hf/Qwen3-30B-A3B-config if present, else the Hugging Face id Qwen/Qwen3-30B-A3B
  --ultrachat     data/raw/ultrachat_test_gen.parquet (HuggingFaceH4/ultrachat_200k, test_gen split)
  --magicoder     data/raw/magicoder_head.jsonl (ise-uiuc/Magicoder-Evol-Instruct-110K, first 25 MB)
  --eval-prompts  prompts held out from training (their exact text is excluded)
"""
import json, random, struct, sys
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer

G = Path(__file__).resolve().parents[1]
tok = None  # set in main()


def fmt_nothink(user, answer):
    return (f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", f"{answer}<|im_end|>\n")


def enc(s):
    return tok(s, add_special_tokens=False)["input_ids"]


def main():
    out = Path(sys.argv[1]); args = sys.argv[2:]
    global tok
    n_ext = 1200; max_len = 1536; skip_ext = 0; gen_path = G / "data" / "gen" / "gen.jsonl"
    local_tok = G / "models" / "hf" / "Qwen3-30B-A3B-config"
    tok_src = str(local_tok) if local_tok.exists() else "Qwen/Qwen3-30B-A3B"
    uc_path = G / "data" / "raw" / "ultrachat_test_gen.parquet"
    mc_path = G / "data" / "raw" / "magicoder_head.jsonl"
    ev_path = G / "data" / "prompts_eval.jsonl"
    for i, a in enumerate(args):
        if a == "--n-ext": n_ext = int(args[i + 1])
        if a == "--max-len": max_len = int(args[i + 1])
        if a == "--skip-ext": skip_ext = int(args[i + 1])
        if a == "--gen": gen_path = Path(args[i + 1])
        if a == "--tokenizer": tok_src = args[i + 1]
        if a == "--ultrachat": uc_path = Path(args[i + 1])
        if a == "--magicoder": mc_path = Path(args[i + 1])
        if a == "--eval-prompts": ev_path = Path(args[i + 1])
    tok = AutoTokenizer.from_pretrained(tok_src)
    eval_prompts = set()
    if ev_path.exists():
        eval_prompts = {json.loads(l)["prompt"] for l in open(ev_path, encoding="utf-8")}
    else:
        print(f"note: {ev_path} not found, no prompts excluded")
    seqs = []  # (id, tokens, resp_start)

    gen = gen_path
    if gen.exists():
        for l in open(gen, encoding="utf-8"):
            d = json.loads(l)
            t = d["prompt_tokens"] + d["gen_tokens"]
            seqs.append((100000 + d["i"], t[:max_len], len(d["prompt_tokens"])))

    random.seed(1)
    ext = []
    t = pq.read_table(uc_path, columns=["prompt", "messages"]).to_pylist() if uc_path.exists() else []
    if not t:
        print(f"note: {uc_path} not found, no UltraChat answers")
    for r in t:
        m = r["messages"]
        if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant" and r["prompt"] not in eval_prompts:
            ext.append(("chat", m[0]["content"], m[1]["content"]))
    code = []
    for line in (open(mc_path, encoding="utf-8") if mc_path.exists() else []):
        try: d = json.loads(line)
        except Exception: continue
        if d.get("instruction") and d.get("response") and d["instruction"].strip() not in eval_prompts:
            code.append(("code", d["instruction"], d["response"]))
    random.shuffle(ext); random.shuffle(code)
    n_code = n_ext // 3
    pick = ext[skip_ext:skip_ext + n_ext - n_code] + code[skip_ext:skip_ext + n_code]
    random.shuffle(pick)
    for j, (kind, u, a) in enumerate(pick):
        p, r = fmt_nothink(u, a)
        pt, rt = enc(p), enc(r)
        seqs.append((200000 + skip_ext + j, (pt + rt)[:max_len], len(pt)))

    with open(out, "wb") as f:
        f.write(b"GDT1"); f.write(struct.pack("<I", len(seqs)))
        for sid, t, rs in seqs:
            f.write(struct.pack("<III", sid, len(t), rs)); f.write(struct.pack(f"<{len(t)}i", *t))
    n_tok = sum(len(t) for _, t, _ in seqs)
    print(f"wrote {out}: {len(seqs)} sequences, {n_tok} tokens ({n_tok*12288/1e9:.1f} GB of features)")


if __name__ == "__main__":
    main()
