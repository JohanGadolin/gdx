"""GDX Leader: fine-tune an EAGLE-3 head on the quantized Trailer's own features and greedy choices.

Matches llama.cpp's EAGLE-3 graph (src/models/eagle3.cpp) and draft loop (common/speculative.cpp):
  g0[q]     = fc(feats[q])                          feats = inputs of Trailer layers 2, 24, 45 (goldi-dump)
  step 0    : at index q the input is (token[q+1], g0[q]); output h0[q] predicts the Trailer's argmax[q+1]
  step j>=1 : at index q the input is (token[q+1], h_{j-1}[q-1]); it attends to base keys at indices <= q-j and to
              the keys of steps 1..j at indices q-j+1..q (the draft chain); it predicts argmax[q+1]
  decoder   : x = cat(rms(emb), rms(g)); attn (GQA 32/4, RoPE theta 1e6); + g; rms; SwiGLU MLP; + residual
  logits    = lm_head(rms(h)) over the 32k draft vocab, d2t maps draft ids to Trailer ids (d2t = offsets)

Data: GDF1 files from llama-goldi-dump. Targets are the Trailer's argmax, so the head learns the Q4 Trailer itself.
Eval: mean accepted tokens per verify pass (tau) for greedy verification, from the teacher-forced chain.

Usage: python leader/train_eagle3.py --data feats/train_feats.bin [more.bin ...] --out leader/out [--steps 5] [--epochs 2]
         [--head-dir models/hf/Qwen3-a3B_eagle3] [--trailer models/Qwen3-30B-A3B-Q4_K_M.gguf]
         [--emb-cache leader/cache/token_embd_bf16.pt]
--head-dir: the starting EAGLE-3 head in Hugging Face format (model.safetensors + config.json), e.g. AngelSlim/Qwen3-a3B_eagle3.
--trailer: GGUF the token embeddings are read from (once; then cached in --emb-cache).
Feature files are large (~12 KB per token): keep them on a disk with space. Needs a CUDA GPU and PyTorch.
"""
import argparse, json, math, os, struct, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

G = Path(__file__).resolve().parents[1]
# defaults, relative to the repo root; main() replaces them with the CLI values
HEAD_DIR = G / "models" / "hf" / "Qwen3-a3B_eagle3"
TRAILER = G / "models" / "Qwen3-30B-A3B-Q4_K_M.gguf"
EMB_CACHE = Path(os.environ.get("GOLDI_EMB_CACHE", str(G / "leader" / "cache" / "token_embd_bf16.pt")))

H, HKV, D, NE, NFF = 32, 4, 128, 2048, 6144
EPS, THETA = 1e-6, 1e6


# ---------------------------------------------------------------- data

class GDF:
    """index of a GDF1 feature file: per sequence the byte offsets of tokens, argmax and features"""
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            assert f.read(4) == b"GDF1"
            nl, ne = struct.unpack("<II", f.read(8))
            self.layers = struct.unpack(f"<{nl}i", f.read(4 * nl))
            self.nf = nl * ne
            self.items = []
            size = os.path.getsize(path)
            pos = f.tell()
            while pos + 12 <= size:
                f.seek(pos)
                sid, n, rs = struct.unpack("<III", f.read(12))
                end = pos + 12 + 8 * n + 2 * n * self.nf
                if end > size: break  # partial record (dump still running)
                self.items.append((sid, n, rs, pos + 12))
                pos = end
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, i):
        sid, n, rs, off = self.items[i]
        toks = np.frombuffer(self.mm, dtype=np.int32, count=n, offset=off)
        amax = np.frombuffer(self.mm, dtype=np.int32, count=n, offset=off + 4 * n)
        feats = np.frombuffer(self.mm, dtype=np.float16, count=n * self.nf, offset=off + 8 * n).reshape(n, self.nf)
        return sid, toks, amax, feats, rs


def load_token_embd():
    if EMB_CACHE.exists():
        return torch.load(EMB_CACHE)
    sys.path.insert(0, str(G / "llama.cpp" / "gguf-py"))  # pip package "gguf" also works
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(str(TRAILER))
    t = next(t for t in r.tensors if t.name == "token_embd.weight")
    print(f"dequantizing token_embd ({t.tensor_type.name}) ...", flush=True)
    w = dequantize(t.data, t.tensor_type).reshape(-1, NE)
    emb = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
    EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, EMB_CACHE)
    return emb


# ---------------------------------------------------------------- model

def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w


def rope_tables(T, device):
    inv = 1.0 / (THETA ** (torch.arange(0, D, 2, device=device).float() / D))
    t = torch.arange(T, device=device).float()
    fr = torch.outer(t, inv)
    emb = torch.cat([fr, fr], -1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):  # x [heads, T, D], HF rotate_half convention
    x1, x2 = x[..., : D // 2], x[..., D // 2:]
    rot = torch.cat([-x2, x1], -1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class Eagle3(nn.Module):
    def __init__(self, sd):
        super().__init__()
        P = lambda k: nn.Parameter(sd[k].float().clone())
        self.fc = P("fc.weight")
        self.hidden_norm = P("midlayer.hidden_norm.weight")
        self.input_layernorm = P("midlayer.input_layernorm.weight")
        self.post_attention_layernorm = P("midlayer.post_attention_layernorm.weight")
        self.q = P("midlayer.self_attn.q_proj.weight")
        self.k = P("midlayer.self_attn.k_proj.weight")
        self.v = P("midlayer.self_attn.v_proj.weight")
        self.o = P("midlayer.self_attn.o_proj.weight")
        self.gate = P("midlayer.mlp.gate_proj.weight")
        self.up = P("midlayer.mlp.up_proj.weight")
        self.down = P("midlayer.mlp.down_proj.weight")
        self.norm = P("norm.weight")
        self.lm_head = P("lm_head.weight")

    def state(self):
        m = {
            "fc.weight": self.fc, "midlayer.hidden_norm.weight": self.hidden_norm,
            "midlayer.input_layernorm.weight": self.input_layernorm,
            "midlayer.post_attention_layernorm.weight": self.post_attention_layernorm,
            "midlayer.self_attn.q_proj.weight": self.q, "midlayer.self_attn.k_proj.weight": self.k,
            "midlayer.self_attn.v_proj.weight": self.v, "midlayer.self_attn.o_proj.weight": self.o,
            "midlayer.mlp.gate_proj.weight": self.gate, "midlayer.mlp.up_proj.weight": self.up,
            "midlayer.mlp.down_proj.weight": self.down, "norm.weight": self.norm, "lm_head.weight": self.lm_head,
        }
        return {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in m.items()}

    def forward(self, feats, emb_in, n_steps, cos, sin):
        """feats [T, 6144], emb_in [T, 2048] = emb(token[q+1]); returns logits per step [n_steps][T, Vd]"""
        T = feats.shape[0]
        g = F.linear(feats, self.fc)
        e_n = rms(emb_in, self.input_layernorm)
        keys, vals, outs = [], [], []
        scale = 1.0 / math.sqrt(D)
        idx = torch.arange(T, device=feats.device)
        for j in range(n_steps):
            if j > 0:  # previous step's output at index q-1
                g = torch.cat([torch.zeros_like(g[:1]), outs[-1][:-1]], 0)
            x = torch.cat([e_n, rms(g, self.hidden_norm)], -1)
            q = F.linear(x, self.q).view(T, H, D).transpose(0, 1)
            k = F.linear(x, self.k).view(T, HKV, D).transpose(0, 1)
            v = F.linear(x, self.v).view(T, HKV, D).transpose(0, 1)
            q = apply_rope(q, cos, sin); k = apply_rope(k, cos, sin)
            keys.append(k); vals.append(v)
            # base part: keys of step 0 at indices <= q - j
            k0 = keys[0].repeat_interleave(H // HKV, 0); v0 = vals[0].repeat_interleave(H // HKV, 0)
            s_base = torch.matmul(q, k0.transpose(1, 2)).float() * scale            # [H, T, T]
            allowed = idx[None, :] <= (idx[:, None] - j)
            allowed[:j, 0] = True  # rows with no valid chain get a dummy key; they are masked out of the loss
            s_base = s_base.masked_fill(~allowed, float("-inf"))
            parts = [s_base]; vs = []
            for i in range(1, j + 1):  # chain keys of step i at index q - j + i
                sh = j - i
                ki = keys[i].repeat_interleave(H // HKV, 0); vi = vals[i].repeat_interleave(H // HKV, 0)
                if sh > 0:
                    ki = torch.cat([torch.zeros_like(ki[:, :sh]), ki[:, :-sh]], 1)
                    vi = torch.cat([torch.zeros_like(vi[:, :sh]), vi[:, :-sh]], 1)
                parts.append(((q.float() * ki.float()).sum(-1, keepdim=True)) * scale)  # [H, T, 1]
                vs.append(vi)
            w = torch.softmax(torch.cat(parts, -1), -1)
            att = torch.matmul(w[..., :T].to(v0.dtype), v0)
            for i, vi in enumerate(vs):
                att = att + w[..., T + i: T + i + 1].to(vi.dtype) * vi
            att = att.transpose(0, 1).reshape(T, H * D)
            h = g + F.linear(att, self.o)
            hn = rms(h, self.post_attention_layernorm)
            h = h + F.linear(F.silu(F.linear(hn, self.gate)) * F.linear(hn, self.up), self.down)
            outs.append(h)
        return [F.linear(rms(h, self.norm), self.lm_head) for h in outs]


# ---------------------------------------------------------------- train / eval

def batch_tensors(ds, i, emb, t2d_map, max_len, device):
    sid, toks, amax, feats, rs = ds.get(i)
    n = min(len(toks), max_len)
    toks = torch.from_numpy(toks[:n].astype(np.int64)); amax = torch.from_numpy(amax[:n].astype(np.int64))
    feats = torch.from_numpy(np.array(feats[:n])).to(device, torch.bfloat16)
    T = n - 1
    tok_next = toks[1:n]                          # token[q+1]
    target = t2d_map[amax[1:n]]                   # draft id of argmax[q+1], -1 if not in the draft vocab
    valid = torch.arange(T) + 1 >= max(rs - 1, 1)  # predict from the first response token on
    emb_in = emb[tok_next].to(device)
    return feats[:T], emb_in, target.to(device), valid.to(device), T


def run_eval(model, ds, idxs, emb, t2d_map, n_steps, max_len, device):
    model.eval(); acc_len = []; step_acc = [0] * n_steps; step_n = [0] * n_steps
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in idxs:
            feats, emb_in, target, valid, T = batch_tensors(ds, i, emb, t2d_map, max_len, device)
            cos, sin = rope_tables(T, device)
            logits = model(feats, emb_in, n_steps, cos, sin)
            ok = [(lg.argmax(-1) == target) & (target >= 0) for lg in logits]  # [T] per step
            # chain from boundary P: step j is checked at index P + j
            for P in torch.nonzero(valid).flatten().tolist():
                a = 0
                for j in range(n_steps):
                    if P + j >= T or not ok[j][P + j]: break
                    a += 1
                acc_len.append(a)
            for j in range(n_steps):
                m = valid.clone(); m[:j] = False
                step_acc[j] += int((ok[j] & m).sum()); step_n[j] += int(m.sum())
    model.train()
    tau = {k: 1 + float(np.mean([min(a, k) for a in acc_len])) for k in range(1, n_steps + 1)}
    return tau, [a / max(1, n) for a, n in zip(step_acc, step_n)]


def main():
    global HEAD_DIR, TRAILER, EMB_CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default=str(G / "leader" / "out"))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--head-dir", default=str(HEAD_DIR), help="base EAGLE-3 head (HF format): d2t/t2d maps and config.json")
    ap.add_argument("--trailer", default=str(TRAILER), help="Trailer GGUF for the token embeddings")
    ap.add_argument("--emb-cache", default=str(EMB_CACHE), help="cache file for the dequantized token embeddings")
    ap.add_argument("--init", default=None, help="weights to start from (default: <head-dir>/model.safetensors)")
    ap.add_argument("--select-k", type=int, default=4, help="keep the checkpoint with the best tau at this many drafts")
    args = ap.parse_args()
    HEAD_DIR, TRAILER, EMB_CACHE = Path(args.head_dir), Path(args.trailer), Path(args.emb_cache)
    if args.init is None:
        args.init = str(HEAD_DIR / "model.safetensors")
    device = "cuda"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    sd = load_file(args.init)
    base = load_file(str(HEAD_DIR / "model.safetensors"))
    d2t = base["d2t"]; t2d = base["t2d"]
    d2t_abs = d2t + torch.arange(d2t.numel())
    t2d_map = torch.full((t2d.numel(),), -1, dtype=torch.long); t2d_map[d2t_abs] = torch.arange(d2t.numel())
    emb = load_token_embd()
    model = Eagle3(sd).to(device)

    dss = [GDF(p) for p in args.data]
    items = [(d, i) for d in dss for i in range(len(d.items))]
    rng = np.random.default_rng(0); order = rng.permutation(len(items))
    # eval sequences come from the first data file only (the Trailer that runs live)
    ev_k = [k for k in order if items[k][0] is dss[0]][: args.n_eval]
    ev = [items[k] for k in ev_k]; ev_set = set(ev_k); tr = [items[k] for k in order if k not in ev_set]
    print(f"sequences: train {len(tr)}, eval {len(ev)}; steps {args.steps}", flush=True)

    def evaluate(tag):
        taus = []; accs = []
        by_ds = {}
        for d, i in ev: by_ds.setdefault(id(d), (d, []))[1].append(i)
        all_tau = {}; all_acc = []
        for d, idxs in by_ds.values():
            tau, acc = run_eval(model, d, idxs, emb, t2d_map, args.steps, args.max_len, device)
            all_tau = tau; all_acc = acc
        print(f"[eval {tag}] tau(k drafts) " + " ".join(f"k={k}:{v:.2f}" for k, v in all_tau.items()) +
              " | step acc " + " ".join(f"{a:.3f}" for a in all_acc), flush=True)
        return all_tau

    t0 = evaluate("init")
    if args.eval_only: return

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    total = int(len(tr) * args.epochs / args.accum); warm = max(10, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    sel = min(args.select_k, args.steps)
    step = 0; t_start = time.time(); run_loss = []; best = t0[sel]
    n_items = int(len(tr) * args.epochs)
    for it in range(n_items):
        if it % len(tr) == 0: rng.shuffle(tr)
        d, i = tr[it % len(tr)]
        feats, emb_in, target, valid, T = batch_tensors(d, i, emb, t2d_map, args.max_len, device)
        cos, sin = rope_tables(T, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(feats, emb_in, args.steps, cos, sin)
        loss = 0.0
        for j, lg in enumerate(logits):
            m = valid.clone(); m[:j] = False; m &= target >= 0
            if m.any():
                loss = loss + (0.8 ** j) * F.cross_entropy(lg[m].float(), target[m])
        if torch.is_tensor(loss):  # a sequence with no response positions gives no loss
            (loss / args.accum).backward()
            run_loss.append(float(loss))
        if (it + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 25 == 0:
                el = time.time() - t_start
                print(f"step {step}/{total} loss {np.mean(run_loss[-100:]):.3f} lr {sched.get_last_lr()[0]:.2e} {el/60:.1f} min", flush=True)
            if step % 150 == 0 or step == total:
                tau = evaluate(f"step {step}")
                if tau[sel] > best:
                    best = tau[sel]
                    st = model.state(); st["d2t"] = d2t; st["t2d"] = t2d
                    save_file(st, str(out / "model.safetensors"))
                    json.dump(json.load(open(HEAD_DIR / "config.json")), open(out / "config.json", "w"), indent=2)
                    print(f"  saved (tau@{sel} {best:.3f})", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
