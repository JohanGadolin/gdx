"""Top-k reduction what-if (like our 8 -> 6 on Qwen3-30B). Run after model.py; prints a table.
Quality is NOT modelled here; see SCALING.md for published top-k reduction results."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

R = json.load(open(os.path.join(M.HERE, "results.json")))
P = R["params"]; ueff = R["unified_eff"]; cpu = R["cpu_eff"]
NEW_K = {"gpt-oss-120b": 3, "Qwen3-Next-80B-A3B": 8, "GLM-4.5-Air": 6, "Qwen3.5-122B-A10B": 6, "MiniMax-M2": 6,
         "Qwen3-235B-A22B": 6, "DeepSeek-V4-Flash": 5, "GLM-4.5": 6, "Qwen3.5-397B-A17B": 8,
         "Qwen3-Coder-480B-A35B": 6, "DeepSeek-V3/R1": 6, "Kimi-K2": 6}
print("| Model | top-k | GDX as built >=100 | best 1-GPU <= $25k (incl. CPU miss path) | normal way >=100 (drafter) |")
print("|---|---|---|---|---|")
for m in M.MODELS:
    if m["key"] not in NEW_K:
        continue                      # Llama 4 Maverick is top-1: nothing to cut
    for k in (m["topk"], NEW_K[m["key"]]):
        mm = dict(m, topk=k)
        gold, base = M.search(P, ueff, cpu, mm, m["main"], 4096, M.DRAFT_BASE, P["beta"], M.ALPHA_TOP6)
        g = M.cheapest(gold, 100, M.BUILT)
        f = M.fastest(gold, lambda r: M.ONE_GPU(r) and r["cost"] <= 25000)
        b = M.cheapest(base, 100, M.WITH_D)
        cell = lambda r: "not reachable" if r is None else f"{M.fmt_cost(r['cost'])}, {r['tps']:.0f} tok/s"
        print(f"| {m['key']} | {k}{' (trained)' if k == m['topk'] else ''} | {cell(g)} | "
              f"{'-' if f is None else f'{f['tps']:.0f} tok/s ({M.fmt_cost(f['cost'])})'} | {cell(b)} |")
