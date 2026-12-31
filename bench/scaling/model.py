"""GDX scaling model (CPU only, stdlib only).

Predicts batch-1 decode speed for MoE models on
  (a) the "normal way": all weights in fast memory (one GPU, N GPUs with
      tensor parallel, or a unified-memory box), and
  (b) GDX: dense weights + a hot-expert cache in VRAM, all experts
      pinned in host RAM, misses copied over PCIe, a draft head proposing
      tokens that one verify pass checks.

Per verify step of k = d+1 tokens (d = drafts per step):
  u(k)      = min(topk * k**alpha, n_experts)     experts per MoE layer
  B_exp     = n_moe * u(k) * expert_bytes          expert bytes touched
  B_miss    = (1 - hit(f)) * B_exp                 copied over PCIe
  t_gpu     = T0 * L/48 + T_tok*(k-1) + allreduce
              + (B_dense + B_exp + B_kv) / (eff * BW_vram)
  t_bus     = B_miss / (link_peak * link_eff(copy size))
  t_step    = max(t_gpu + (1-ov)*t_bus, t_bus) + d * t_draft
  tok/s     = tokens_per_step(d) / t_step
  hit(f)    = 1 - (1-f)**beta,  f = expert cache bytes / all expert bytes

eff, ov, T0, T_tok, beta are fitted on measured RTX 3050 runs (docs/RESEARCH_LOG.md
Part 6, 7, 11).  alpha comes from measured expert sharing in verify
batches (Part 6: 3 tokens top-6 -> 30% repeats, 4 tokens -> 37%).

Run:  python model.py            (writes results.json and results.md here)
"""
import json, math, os, itertools

HERE = os.path.dirname(os.path.abspath(__file__))
GB = 1e9
MiB = 1048576.0

# ---------------------------------------------------------------------------
# 1. Calibration data (RTX 3050 8 GB, Qwen3-30B-A3B UD-Q3_K_XL)
# ---------------------------------------------------------------------------
Q30 = dict(
    name="Qwen3-30B-A3B UD-Q3_K_XL", L=48, n_moe=48, n_exp=128, hidden=2048,
    expert_bytes=12.2e9 / (48 * 128),   # 1.99 MB average (Part 3: 2.08 MB)
    dense_read=0.82e9,                  # attention+router+head read per token (docs/RESEARCH_LOG.md)
    kv_tok=96 * 1024,                   # f16 KV per token
    draft_bytes=95e6,                   # Leader ~95 MB (Q5 + Q4 head)
)
GPU3050 = dict(bw=224.0, link=12.2)     # spec 224 GB/s (measured copy 198); pinned PCIe 4.0 x8 12.2 GB/s at >=2.5 MB
ALPHA_TOP6 = 0.67                       # u(k) = topk*k^alpha: 3 tok -> 12.6 of 18 (30% repeats), 4 tok -> 15.1 of 24
ALPHA_TOP8_TRACE = 0.58                 # trace: k=2 12.0, k=4 18.0, k=8 26.3 (top-8)
DRAFT_FIXED_MS = 0.44                   # CPU/launch part of one Leader draft (Part 8: 2.16 ms/step at d=2)
CTX_BENCH = 400                         # mean context in serve_bench runs (short prompts, 400-token answers)

# (label, topk, drafts d, tokens/step, cache MiB, measured tok/s, source)
CAL = [
    ("k1 top8 no draft",   8, 0, 1.00, 4900, 67.0,  "Part 6 warp kernel, Q3 top-8 no Leader"),
    ("d1 c5347",           6, 1, 1.71, 5347, 93.54, "Part 11 draft 1 (95.04/92.94/92.64)"),
    ("d2 c5347",           6, 2, 2.10, 5347, 89.53, "Part 11 draft 2 (90.49/89.22/88.87)"),
    ("d2 c4579 tune",      6, 2, 2.10, 4579, 83.7,  "Part 11 --tune sweep"),
    ("d2 c4835 tune",      6, 2, 2.10, 4835, 85.6,  "Part 11 --tune sweep"),
    ("d2 c5091 tune",      6, 2, 2.10, 5091, 88.1,  "Part 11 --tune sweep"),
    ("d2 c4900 p7",        6, 2, 2.08, 4900, 85.4,  "Part 7 cache sweep (accept 0.54)"),
    ("d2 c5150 p7",        6, 2, 2.08, 5150, 87.5,  "Part 7 cache sweep"),
    ("d2 c5400 p7",        6, 2, 2.08, 5400, 89.4,  "Part 7 cache sweep"),
    ("d2 c5600 p7",        6, 2, 2.08, 5600, 90.5,  "Part 7 cache sweep"),
    ("d2 c5800 p7",        6, 2, 2.08, 5800, 91.7,  "Part 7 cache sweep"),
    ("d2 c6000 p7",        6, 2, 2.08, 6000, 92.6,  "Part 7 cache sweep"),
]

# LRU hit rate vs fraction of experts resident (routing traces in docs/RESEARCH_LOG.md, Q4 top-8)
TRACE_MAIN = [(0.125, .636), (0.195, .777), (0.258, .882), (0.328, .944), (0.391, .971)]      # 9,204 tokens
TRACE_DIVERSE = [(0.125, .560), (0.195, .707), (0.258, .794), (0.328, .863), (0.391, .900)]   # trace_stats.json, 1,680 tokens


def link_eff(copy_mb, s0=0.3):
    """PCIe efficiency vs copy size; 1.0 at 2.5 MB. 0.5 MB -> 0.70 (measured 8.4/12.2 = 0.69)."""
    return (copy_mb / (copy_mb + s0)) / (2.5 / (2.5 + s0))


def hit_rate(f, beta):
    f = max(0.0, min(1.0, f))
    return 1.0 - (1.0 - f) ** beta


def union(topk, k, alpha, n_exp):
    return min(topk * k ** alpha, n_exp)


# ---------------------------------------------------------------------------
# 2. Core step-time model
# ---------------------------------------------------------------------------
def step_ms(P, *, L, n_moe, n_exp, topk, expert_bytes, dense_read, kv_read,
            bw, link, cache_frac, d, alpha, beta, draft_bytes, n_gpu=1,
            allreduce_us=0.0, eff=None, offload=True, draft_fixed_ms=DRAFT_FIXED_MS):
    """Return (step ms, dict of parts). bw, link in GB/s (totals over n_gpu)."""
    eff = P["eff"] if eff is None else eff
    k = d + 1
    u = union(topk, k, alpha, n_exp)
    b_exp = n_moe * u * expert_bytes
    h = hit_rate(cache_frac, beta) if offload else 1.0
    b_miss = (1 - h) * b_exp
    t_mem = (dense_read + b_exp + kv_read) / (eff * bw * GB) * 1e3
    t_fix = (P["T0"] + P["Ttok"] * (k - 1)) * L / 48.0
    if n_gpu > 1:
        per = allreduce_us if allreduce_us <= ALLREDUCE_US_NVLINK else allreduce_us + 10.0 * (n_gpu - 2)
        t_ar = 2 * L * per / 1e3
    else:
        t_ar = 0.0
    t_gpu = t_mem + t_fix + t_ar
    copy_mb = expert_bytes / 3 / n_gpu / 1e6
    t_bus = b_miss / (link * link_eff(copy_mb) * GB) * 1e3 if offload else 0.0
    t_core = max(t_gpu + (1 - P["ov"]) * t_bus, t_bus)
    t_draft = d * (draft_fixed_ms + draft_bytes / (eff * bw * GB) * 1e3)
    return t_core + t_draft, dict(u=u, hit=h, b_exp=b_exp, b_miss=b_miss, t_mem=t_mem,
                                  t_fix=t_fix, t_ar=t_ar, t_bus=t_bus, t_draft=t_draft)


def cal_predict(P, row):
    _, topk, d, tps, cache_mib, _, _ = row
    f = cache_mib * MiB / (Q30["expert_bytes"] * 48 * 128)
    t, _ = step_ms(P, L=48, n_moe=48, n_exp=128, topk=topk, expert_bytes=Q30["expert_bytes"],
                   dense_read=Q30["dense_read"], kv_read=Q30["kv_tok"] * CTX_BENCH,
                   bw=GPU3050["bw"], link=GPU3050["link"], cache_frac=f, d=d,
                   alpha=ALPHA_TOP6 if topk == 6 else ALPHA_TOP8_TRACE, beta=P["beta"],
                   draft_bytes=Q30["draft_bytes"])
    return tps / t * 1e3


# ---------------------------------------------------------------------------
# 3. Fitting (Nelder-Mead, bounded by clamping)
# ---------------------------------------------------------------------------
BOUNDS = dict(eff=(0.3, 1.0), ov=(0.0, 0.95), T0=(0.0, 12.0), Ttok=(0.0, 6.0), beta=(1.5, 12.0))
KEYS = list(BOUNDS)


def clampP(x):
    return {k: min(max(v, BOUNDS[k][0]), BOUNDS[k][1]) for k, v in zip(KEYS, x)}


def nelder_mead(fun, x0, step, iters=4000, tol=1e-12):
    n = len(x0)
    pts = [list(x0)] + [[x0[j] + (step[j] if i == j else 0) for j in range(n)] for i in range(n)]
    vals = [fun(p) for p in pts]
    for _ in range(iters):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]; vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        c = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        xr = [c[j] + (c[j] - pts[-1][j]) for j in range(n)]; fr = fun(xr)
        if fr < vals[0]:
            xe = [c[j] + 2 * (c[j] - pts[-1][j]) for j in range(n)]; fe = fun(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [c[j] + 0.5 * (pts[-1][j] - c[j]) for j in range(n)]; fc = fun(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = [pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)]
                    vals[i] = fun(pts[i])
    i = min(range(n + 1), key=lambda i: vals[i])
    return pts[i], vals[i]


def fit_calibration(rows=CAL):
    def loss(x):
        P = clampP(x)
        return sum(((cal_predict(P, r) - r[5]) / r[5]) ** 2 for r in rows)
    best = None
    for x0 in itertools.product([0.5, 0.75], [0.3, 0.7], [2.0, 6.0], [0.5, 2.5], [3.0, 7.0]):
        x, v = nelder_mead(loss, list(x0), [0.1, 0.15, 1.0, 0.5, 1.0])
        if best is None or v < best[1]:
            best = (x, v)
    return clampP(best[0])


def fit_beta(points):
    def loss(b):
        return sum((hit_rate(f, b) - h) ** 2 for f, h in points)
    lo, hi = 1.0, 20.0
    for _ in range(200):                       # golden section
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if loss(m1) < loss(m2): hi = m2
        else: lo = m1
    b = (lo + hi) / 2
    rmse = math.sqrt(loss(b) / len(points))
    return b, rmse


# ---------------------------------------------------------------------------
# 4. Models (official configs; see SCALING.md for URLs)
#    routed params = n_moe * n_exp * 3 * hidden * moe_inter
#    dense = non-routed params (attention, shared experts, dense FFN layers, embed, head), excl. MTP
#    emb = vocab*hidden (embedding table stays in host RAM in llama.cpp; head is read each step)
#    kv_tok = f16 KV bytes/token of full-attention layers; kv_fixed = per-sequence state (SWA/linear/chunked)
#    quants: file size GB (decimal) from HF listings; dense_bits = bits of non-routed weights
# ---------------------------------------------------------------------------
M = lambda **kw: kw
MODELS = [
    M(key="gpt-oss-120b", L=36, n_moe=36, n_exp=128, topk=4, hidden=2880, inter=2880, dense=2.2, emb=0.579,
      vocab=201088, kv_tok=36864, kv_fixed=4.7e6, ctx=131072, mtp=False,
      quants={"MXFP4 (native)": (65.2, 16.0)}, main="MXFP4 (native)"),
    M(key="Qwen3-Next-80B-A3B", L=48, n_moe=48, n_exp=512, topk=10, hidden=2048, inter=512, dense=4.0, emb=0.311,
      vocab=151936, kv_tok=24576, kv_fixed=37.7e6, ctx=262144, mtp=True,
      quants={"UD-Q4_K_XL": (46.1, 5.5), "UD-Q3_K_XL": (35.6, 5.5), "UD-Q2_K_XL": (30.1, 5.5)}, main="UD-Q4_K_XL"),
    M(key="GLM-4.5-Air", L=46, n_moe=45, n_exp=128, topk=8, hidden=4096, inter=1408, dense=8.2, emb=0.621,
      vocab=151552, kv_tok=188416, kv_fixed=0, ctx=131072, mtp=True,
      quants={"UD-Q4_K_XL": (67.7, 5.5), "UD-Q3_K_XL": (54.8, 5.5), "UD-Q2_K_XL": (47.4, 5.5)}, main="UD-Q4_K_XL"),
    M(key="Qwen3.5-122B-A10B", L=48, n_moe=48, n_exp=256, topk=8, hidden=3072, inter=1024, dense=6.0, emb=0.763,
      vocab=248320, kv_tok=24576, kv_fixed=75e6, ctx=262144, mtp=True,
      quants={"UD-Q4_K_XL": (77.0, 5.5), "UD-Q3_K_XL": (57.0, 5.5), "UD-Q2_K_XL": (41.8, 5.5)}, main="UD-Q4_K_XL"),
    M(key="MiniMax-M2", L=62, n_moe=62, n_exp=256, topk=8, hidden=3072, inter=1536, dense=4.3, emb=0.615,
      vocab=200064, kv_tok=253952, kv_fixed=0, ctx=196608, mtp=False,
      quants={"UD-Q4_K_XL": (131.6, 5.5), "UD-Q3_K_XL": (101.5, 5.5), "UD-Q2_K_XL": (85.8, 5.5)}, main="UD-Q4_K_XL"),
    M(key="Qwen3-235B-A22B", L=94, n_moe=94, n_exp=128, topk=8, hidden=4096, inter=1536, dense=8.0, emb=0.622,
      vocab=151936, kv_tok=192512, kv_fixed=0, ctx=262144, mtp=False,
      quants={"UD-Q4_K_XL": (134.3, 5.5), "UD-Q3_K_XL": (104.2, 5.5), "UD-Q2_K_XL": (88.8, 5.5)}, main="UD-Q4_K_XL"),
    M(key="DeepSeek-V4-Flash", L=43, n_moe=43, n_exp=256, topk=6, hidden=4096, inter=2048, dense=7.0, emb=0.53,
      vocab=129280, kv_tok=6900, kv_fixed=43 * 128 * 1024, ctx=1048576, mtp=True,
      quants={"FP4+FP8 (native)": (159.6, 8.0), "UD-Q3_K_XL": (129.4, 5.5), "UD-Q2_K_XL": (96.8, 5.5)}, main="FP4+FP8 (native)"),
    M(key="GLM-4.5", L=92, n_moe=89, n_exp=160, topk=8, hidden=5120, inter=1536, dense=18.0, emb=0.776,
      vocab=151552, kv_tok=376832, kv_fixed=0, ctx=131072, mtp=True,
      quants={"UD-Q4_K_XL": (204.4, 5.5), "UD-Q3_K_XL": (158.7, 5.5), "UD-Q2_K_XL": (135.2, 5.5)}, main="UD-Q4_K_XL"),
    M(key="Llama-4-Maverick", L=48, n_moe=24, n_exp=128, topk=1, hidden=5120, inter=8192, dense=15.0, emb=1.034,
      vocab=202048, kv_tok=49152, kv_fixed=1.2e9, ctx=1048576, mtp=False,
      quants={"UD-Q4_K_XL": (232.1, 5.5), "UD-Q3_K_XL": (179.6, 5.5), "UD-Q2_K_XL": (152.7, 5.5)}, main="UD-Q4_K_XL"),
    M(key="Qwen3.5-397B-A17B", L=60, n_moe=60, n_exp=512, topk=10, hidden=4096, inter=1024, dense=10.5, emb=1.017,
      vocab=248320, kv_tok=30720, kv_fixed=94e6, ctx=262144, mtp=True,
      quants={"UD-Q4_K_XL": (245.3, 5.5), "UD-Q3_K_XL": (178.7, 5.5)}, main="UD-Q4_K_XL"),
    M(key="Qwen3-Coder-480B-A35B", L=62, n_moe=62, n_exp=160, topk=8, hidden=6144, inter=2560, dense=12.1, emb=0.934,
      vocab=151936, kv_tok=253952, kv_fixed=0, ctx=262144, mtp=False,
      quants={"UD-Q4_K_XL": (275.6, 5.5), "UD-Q3_K_XL": (212.7, 5.5), "UD-Q2_K_XL": (180.3, 5.5)}, main="UD-Q4_K_XL"),
    M(key="DeepSeek-V3/R1", L=61, n_moe=58, n_exp=256, topk=8, hidden=7168, inter=2048, dense=17.1, emb=0.927,
      vocab=129280, kv_tok=70272, kv_fixed=0, ctx=131072, mtp=True,
      quants={"UD-Q4_K_XL": (386.9, 5.5), "UD-Q3_K_XL": (300.0, 5.5), "UD-Q2_K_XL": (255.7, 5.5), "UD-IQ1_S": (192.3, 5.0)},
      main="UD-Q4_K_XL"),
    M(key="Kimi-K2", L=61, n_moe=60, n_exp=384, topk=8, hidden=7168, inter=2048, dense=11.7, emb=1.174,
      vocab=163840, kv_tok=70272, kv_fixed=0, ctx=131072, mtp=False,
      quants={"INT4 (K2-Thinking native)": (594.2, 16.0), "UD-Q3_K_XL": (452.1, 5.5), "UD-Q2_K_XL": (381.9, 5.5)},
      main="INT4 (K2-Thinking native)"),
]


def derive(m, qname):
    file_gb, dense_bits = m["quants"][qname]
    routed = m["n_moe"] * m["n_exp"] * 3 * m["hidden"] * m["inter"]
    dense_total = m["dense"] * 1e9
    dense_bytes = dense_total * dense_bits / 8
    exp_total = file_gb * GB - dense_bytes
    e_bytes = exp_total / (m["n_moe"] * m["n_exp"])
    exp_bits = exp_total * 8 / routed
    vram_dense = (dense_total - m["emb"] * 1e9) * dense_bits / 8          # embedding table stays in RAM
    dense_read = vram_dense                                               # head + attention + shared read each step
    layer_dense = (dense_total - 2 * m["emb"] * 1e9) / m["L"] * dense_bits / 8
    head_bytes = m["vocab"] * m["hidden"] * 6.5 / 8
    # draft layer: one transformer layer (+ topk experts) + head.  EAGLE-3: 32k draft vocab; MTP: full head (shared)
    eagle = layer_dense + m["topk"] * e_bytes + 3 * m["hidden"] ** 2 * 5.5 / 8 + 32000 * m["hidden"] * 4.5 / 8
    mtp = layer_dense + m["topk"] * e_bytes + head_bytes
    return dict(file=file_gb * GB, routed=routed, exp_total=exp_total, e_bytes=e_bytes, exp_bits=exp_bits,
                vram_dense=vram_dense, dense_read=dense_read, draft_eagle=eagle, draft_mtp=mtp,
                active_bytes=dense_read + m["n_moe"] * m["topk"] * e_bytes)


def kv_bytes(m, ctx):
    return m["kv_tok"] * ctx + m["kv_fixed"]


# ---------------------------------------------------------------------------
# 5. Hardware and prices (USD, late Dec 2026; see SCALING.md "Sources")
# ---------------------------------------------------------------------------
# bw: spec GB/s. link: measured-equivalent pinned H2D GB/s (0.78 x theoretical).  gen: PCIe gen x lanes
GPUS = {
    "RTX 3060 12GB (used)":   dict(vram=12, bw=360,  pcie=(4, 16), price=340,   cuda=True),
    "RTX 4060 Ti 16GB (used)": dict(vram=16, bw=288, pcie=(4, 8),  price=480,   cuda=True),
    "RTX 5060 Ti 16GB":       dict(vram=16, bw=448,  pcie=(5, 8),  price=840,   cuda=True),
    "RTX 3090 24GB (used)":   dict(vram=24, bw=936,  pcie=(4, 16), price=1600,  cuda=True),
    "RTX 5070 Ti 16GB":       dict(vram=16, bw=896,  pcie=(5, 16), price=1600,  cuda=True),
    "RTX 5080 16GB":          dict(vram=16, bw=960,  pcie=(5, 16), price=2100,  cuda=True),
    "RTX 4090 24GB (used)":   dict(vram=24, bw=1008, pcie=(4, 16), price=3200,  cuda=True),
    "RTX 5090 32GB (used)":   dict(vram=32, bw=1792, pcie=(5, 16), price=5600,  cuda=True),
    "RTX 5090 32GB":          dict(vram=32, bw=1792, pcie=(5, 16), price=6800,  cuda=True),
    "RTX PRO 6000 96GB":      dict(vram=96, bw=1792, pcie=(5, 16), price=15000, cuda=True),
    "H200 NVL 141GB":         dict(vram=141, bw=4800, pcie=(5, 16), price=35000, cuda=True, sys_extra=5000),  # passive card: server chassis (assumption)
}
LINK_THEORY = {(4, 8): 15.75, (4, 16): 31.5, (5, 8): 31.5, (5, 16): 63.0}
LINK_MEASURED_FRAC = 0.78        # 3050: 12.2 of 15.75; 4.0 x16 ~25 of 31.5; 5.0 x16 ~52 of 63


def gpu_link(g, platform_gen):
    gen, lanes = g["pcie"]
    gen = min(gen, platform_gen)
    return LINK_THEORY[(gen, lanes)] * LINK_MEASURED_FRAC


# Host platforms for GDX / multi-GPU.  cost = CPU + board.  ram_bw theoretical GB/s
PLATFORMS = {
    "AM5 (Ryzen 9 9950X)":        dict(cost=900,  ram_max=256,  ram_usd_gb=17.0, ram_bw=96,  gen=5, max_gpu=2, x16=1),
    "EPYC 7003 (used, DDR4)":     dict(cost=2100, ram_max=1024, ram_usd_gb=4.75, ram_bw=205, gen=4, max_gpu=5, x16=5),
    "Threadripper 9960X (TRX50)": dict(cost=2250, ram_max=512,  ram_usd_gb=40.0, ram_bw=205, gen=5, max_gpu=4, x16=3),
    "EPYC 9175F (SP5)":           dict(cost=4000, ram_max=3072, ram_usd_gb=40.0, ram_bw=576, gen=5, max_gpu=6, x16=6),
}
OTHER_PARTS = 800        # PSU, case, cooler, 2 TB NVMe (assumption; NVMe $380 sourced)
OTHER_PER_GPU = 300      # extra PSU/risers per additional GPU (assumption)
GPU_RESERVE_GB = 1.6     # CUDA context + compute buffers per GPU (3050: 8192 MiB - 7179 free - ~0.5 buffers)
ALLREDUCE_US_PCIE = 20.0       # per all-reduce at 2 GPUs; +10 us per extra GPU (assumption, PCIe without NVLink)
ALLREDUCE_US_NVLINK = 8.0

# Unified-memory boxes: (memory GB usable for model, bw, price, platform efficiency key)
UNIFIED = {
    "Framework Desktop 395 128GB": dict(mem=128, usable=110, bw=256,  price=3449,  eff_key="strix"),
    "DGX Spark 128GB":             dict(mem=128, usable=115, bw=273,  price=6950,  eff_key="spark"),
    "Mac Studio M5 Ultra 96GB":    dict(mem=96,  usable=80,  bw=1200, price=6799,  eff_key="apple"),
    "Mac Studio M5 Ultra 256GB":   dict(mem=256, usable=230, bw=1200, price=10800, eff_key="apple"),
    "Mac Studio M5 Ultra 512GB":   dict(mem=512, usable=470, bw=1200, price=22300, eff_key="apple"),
}
H200_SERVER = dict(name="8x H200 server", n=8, vram=141, bw=4800, price=315000)

# Drafter cases: tokens per step for d drafts
DRAFT_BASE = {0: 1.0, 1: 1.71, 2: 2.10}                 # measured Leader (Part 11)
DRAFT_OPT = {0: 1.0, 1: 1.87, 2: 2.55, 3: 3.05}         # MTP-class: DeepSeek-V3 2nd-token accept 85-90%


# ---------------------------------------------------------------------------
# 6. Published batch-1 points used to set unified-memory efficiency and to validate
# ---------------------------------------------------------------------------
def gptoss_llamacpp_active():
    """gpt-oss-120b in llama.cpp (ggml-org MXFP4 GGUF 63.4 GB): dense ~2.5 GB, experts 4.25 bit."""
    m = MODELS[0]
    e = 3 * 2880 * 2880 * 4.25 / 8
    return 36 * 4 * e, (2.2 - 0.579) * 1e9 * 9.0 / 8      # experts read, dense read (~q8-ish)


PUBLISHED = [
    # (label, kind, tok/s, details)
    ("gpt-oss-120b, RTX PRO 6000, llama.cpp tg128", "gpu", 196.3, dict(model="gpt-oss", bw=1792)),
    ("gpt-oss-120b, DGX Spark, llama.cpp", "spark", 53.0, dict(model="gpt-oss", bw=273)),
    ("gpt-oss-120b, Strix Halo, llama.cpp Vulkan", "strix", 33.7, dict(model="gpt-oss", bw=256)),
    ("DeepSeek-R1 Q4_K_M, M3 Ultra, llama.cpp", "apple", 17.5, dict(model="r1q4", bw=819)),
]


def published_bytes(tag):
    if tag == "gpt-oss":
        ex, de = gptoss_llamacpp_active()
        return dict(L=36, bytes=ex + de)
    if tag == "r1q4":                                     # Q4_K_M 404.4 GB, 4.82 bit avg
        return dict(L=61, bytes=37e9 * 404.4 / 671 - 0.927e9 * 4.82 / 8 * 0)
    raise KeyError(tag)


def fit_unified_eff(P):
    """eff per platform so that T0*L/48 + bytes/(eff*bw) matches the published tok/s."""
    out = {}
    for label, kind, tps, det in PUBLISHED:
        pb = published_bytes(det["model"])
        t_ms = 1e3 / tps - P["T0"] * pb["L"] / 48
        out[kind] = pb["bytes"] / (t_ms / 1e3) / (det["bw"] * GB)
    return out


# ---------------------------------------------------------------------------
# 7. Configuration search
# ---------------------------------------------------------------------------
def ram_needed_gb(file_gb):
    need = file_gb + 16
    for size in (32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072):
        if size >= need:
            return size
    return None


def fit_cpu_eff(P):
    """CPU expert-compute efficiency from a published point: DeepSeek-R1 Q4_K_S, EPYC 9374F
    (12ch DDR5-4800, 460.8 GB/s) + RTX 4090, ktransformers, 14.2 tok/s.  GPU does dense, CPU all
    routed experts, run one after the other (ktransformers per-layer flow)."""
    m = next(x for x in MODELS if x["key"] == "DeepSeek-V3/R1")
    dense_read = (m["dense"] - m["emb"]) * 1e9 * 5.0 / 8          # Q4_K_S dense ~5 bit
    routed = m["n_moe"] * m["topk"] * 3 * m["hidden"] * m["inter"] * 4.6 / 8
    t = 1e3 / 14.2 - P["T0"] * m["L"] / 48 - dense_read / (P["eff"] * 1008 * GB) * 1e3
    return routed / (t / 1e3) / (460.8 * GB)


def gdx_eval(P, m, q, gpu_name, n_gpu, plat_name, ctx, draft, d, beta, alpha, hybrid=False, cpu_eff=0.0):
    g, pl = GPUS[gpu_name], PLATFORMS[plat_name]
    D = derive(m, q)
    if n_gpu > pl["max_gpu"] or (n_gpu > 1 and not plat_name.startswith("AM5") and n_gpu > pl["x16"]):
        return None
    ram = ram_needed_gb(D["file"] / GB)
    if ram is None or ram > pl["ram_max"]:
        return None
    link1 = gpu_link(g, pl["gen"])
    if plat_name.startswith("AM5") and n_gpu == 2:
        link1 = LINK_THEORY[(min(g["pcie"][0], 5), 8)] * LINK_MEASURED_FRAC     # x8/x8
    link = min(link1 * n_gpu, 0.7 * pl["ram_bw"])
    draft_bytes = D["draft_mtp"] if draft is DRAFT_OPT else D["draft_eagle"]
    vram = n_gpu * (g["vram"] - GPU_RESERVE_GB)
    kv = kv_bytes(m, ctx)
    cache = vram * GB - D["vram_dense"] - kv - (draft_bytes if d else 0)
    if cache <= 0.02 * D["exp_total"]:
        return None
    frac = min(1.0, cache / D["exp_total"])
    cache32 = vram * GB - D["vram_dense"] - kv_bytes(m, max(ctx, 32768)) - (draft_bytes if d else 0)
    if cache32 >= D["exp_total"]:
        return None                     # everything fits at 32k context: that box is a baseline, not GDX
    kw = dict(L=m["L"], n_moe=m["n_moe"], n_exp=m["n_exp"], topk=m["topk"],
              expert_bytes=D["e_bytes"], dense_read=D["dense_read"], kv_read=kv,
              bw=g["bw"] * n_gpu, link=link, cache_frac=frac, d=d, alpha=alpha, beta=beta,
              draft_bytes=draft_bytes if d else 0, n_gpu=n_gpu, allreduce_us=ALLREDUCE_US_PCIE)
    t, parts = step_ms(P, **kw, offload=frac < 1.0)
    if hybrid:
        # misses split between PCIe copy and CPU compute (both stream from host RAM), not overlapped with GPU
        cpu_rate = cpu_eff * pl["ram_bw"]
        t_gpu_only, p0 = step_ms(P, **dict(kw, cache_frac=1.0), offload=False)
        b_miss = parts["b_miss"]
        lk = link * link_eff(D["e_bytes"] / 3 / n_gpu / 1e6)
        t_h = t_gpu_only + b_miss / ((lk + cpu_rate) * GB) * 1e3 + 2 * m["n_moe"] * 0.015   # 15 us sync per layer x2
        if t_h < t:
            t = t_h
            parts = dict(parts, path="hybrid")
    cost = (n_gpu * g["price"] + pl["cost"] + ram * pl["ram_usd_gb"] + OTHER_PARTS + OTHER_PER_GPU * (n_gpu - 1)
            + g.get("sys_extra", 0))
    return dict(kind="gdx", gpu=gpu_name, n_gpu=n_gpu, platform=plat_name, ram_gb=ram, cost=cost,
                tps=draft[d] / t * 1e3, step_ms=t, d=d, cache_gb=cache / GB, frac=frac, hit=parts["hit"],
                parts=parts, ctx=ctx, quant=q, built=(n_gpu == 1 and not parts.get("path")),
                path=parts.get("path", "pcie"))


def baseline_host(n_gpu):
    if n_gpu == 1:
        return 900 + 64 * 17.0, "AM5, 64 GB DDR5"
    if n_gpu == 2:
        return 900 + 96 * 17.0, "AM5 x8/x8, 96 GB DDR5"
    if n_gpu <= 5:
        return 2100 + 256 * 4.75, "used EPYC 7003, 256 GB DDR4"
    return 2100 + 256 * 4.75 + 100 * n_gpu, "used EPYC 7003, 256 GB DDR4, x8 risers"


def baseline_gpu_eval(P, m, q, gpu_name, n_gpu, ctx, draft, d, alpha):
    g = GPUS[gpu_name]
    D = derive(m, q)
    draft_bytes = D["draft_mtp"] if draft is DRAFT_OPT else D["draft_eagle"]
    need = D["vram_dense"] + D["exp_total"] + kv_bytes(m, max(ctx, 32768)) + (draft_bytes if d else 0)
    if n_gpu * (g["vram"] - GPU_RESERVE_GB) * GB < need:
        return None
    kv = kv_bytes(m, ctx)
    t, parts = step_ms(P, L=m["L"], n_moe=m["n_moe"], n_exp=m["n_exp"], topk=m["topk"],
                       expert_bytes=D["e_bytes"], dense_read=D["dense_read"], kv_read=kv,
                       bw=g["bw"] * n_gpu, link=1, cache_frac=1.0, d=d, alpha=alpha, beta=1,
                       draft_bytes=draft_bytes if d else 0, n_gpu=n_gpu, allreduce_us=ALLREDUCE_US_PCIE,
                       offload=False)
    host, hname = baseline_host(n_gpu)
    cost = n_gpu * g["price"] + host + OTHER_PARTS + OTHER_PER_GPU * (n_gpu - 1) + g.get("sys_extra", 0)
    return dict(kind="baseline", hw=f"{n_gpu}x {gpu_name}", host=hname, cost=cost, tps=draft[d] / t * 1e3,
                step_ms=t, d=d, parts=parts, ctx=ctx, quant=q)


def baseline_unified_eval(P, ueff, m, q, uname, ctx, draft, d, alpha):
    u = UNIFIED[uname]
    D = derive(m, q)
    draft_bytes = D["draft_mtp"] if draft is DRAFT_OPT else D["draft_eagle"]
    if u["usable"] * GB < D["file"] + kv_bytes(m, max(ctx, 32768)):
        return None
    kv = kv_bytes(m, ctx)
    t, parts = step_ms(P, L=m["L"], n_moe=m["n_moe"], n_exp=m["n_exp"], topk=m["topk"],
                       expert_bytes=D["e_bytes"], dense_read=D["dense_read"], kv_read=kv,
                       bw=u["bw"], link=1, cache_frac=1.0, d=d, alpha=alpha, beta=1,
                       draft_bytes=draft_bytes if d else 0, eff=ueff[u["eff_key"]], offload=False)
    return dict(kind="baseline", hw=uname, host="-", cost=u["price"], tps=draft[d] / t * 1e3, step_ms=t, d=d,
                parts=parts, ctx=ctx, quant=q)


def baseline_h200(P, m, q, ctx, draft, d, alpha):
    D = derive(m, q)
    draft_bytes = D["draft_mtp"] if draft is DRAFT_OPT else D["draft_eagle"]
    if 8 * (141 - GPU_RESERVE_GB) * GB < D["vram_dense"] + D["exp_total"] + kv_bytes(m, 32768):
        return None
    kv = kv_bytes(m, ctx)
    t, parts = step_ms(P, L=m["L"], n_moe=m["n_moe"], n_exp=m["n_exp"], topk=m["topk"],
                       expert_bytes=D["e_bytes"], dense_read=D["dense_read"], kv_read=kv,
                       bw=4800 * 8, link=1, cache_frac=1.0, d=d, alpha=alpha, beta=1,
                       draft_bytes=draft_bytes if d else 0, n_gpu=8, allreduce_us=ALLREDUCE_US_NVLINK,
                       offload=False)
    return dict(kind="baseline", hw="8x H200 (NVLink)", host="server", cost=H200_SERVER["price"],
                tps=draft[d] / t * 1e3, step_ms=t, d=d, parts=parts, ctx=ctx, quant=q)


def best_over_d(fn, draft):
    best = None
    for d in draft:
        r = fn(d)
        if r and (best is None or r["tps"] > best["tps"]):
            best = r
    return best


def search(P, ueff, cpu_eff, m, q, ctx, draft, beta, alpha):
    gold, base = [], []
    for gname in GPUS:
        for n in (1, 2, 4):
            for pname in PLATFORMS:
                for hyb in (False, True):
                    r = best_over_d(lambda d: gdx_eval(P, m, q, gname, n, pname, ctx, draft, d, beta, alpha,
                                                              hybrid=hyb, cpu_eff=cpu_eff), draft)
                    if r:
                        gold.append(r)
        for n in (1, 2, 4, 8):
            r = best_over_d(lambda d: baseline_gpu_eval(P, m, q, gname, n, ctx, draft, d, alpha), draft)
            if r:
                base.append(r)
                base.append(dict(baseline_gpu_eval(P, m, q, gname, n, ctx, draft, 0, alpha), nodraft=True))
    for uname in UNIFIED:
        r = best_over_d(lambda d: baseline_unified_eval(P, ueff, m, q, uname, ctx, draft, d, alpha), draft)
        if r:
            base.append(r)
            base.append(dict(baseline_unified_eval(P, ueff, m, q, uname, ctx, draft, 0, alpha), nodraft=True))
    r = best_over_d(lambda d: baseline_h200(P, m, q, ctx, draft, d, alpha), draft)
    if r:
        base.append(r)
        base.append(dict(baseline_h200(P, m, q, ctx, draft, 0, alpha), nodraft=True))
    return gold, base


def cheapest(rows, target, pred=lambda r: True):
    ok = [r for r in rows if r["tps"] >= target and pred(r)]
    return min(ok, key=lambda r: (r["cost"], -r["tps"])) if ok else None


def fastest(rows, pred=lambda r: True):
    ok = [r for r in rows if pred(r)]
    return max(ok, key=lambda r: r["tps"]) if ok else None


def best_under(rows, budget, pred=lambda r: True):
    ok = [r for r in rows if r["cost"] <= budget and pred(r)]
    return max(ok, key=lambda r: r["tps"]) if ok else None


BUILT = lambda r: r["n_gpu"] == 1 and r["path"] == "pcie"      # what gdx.py does today
ONE_GPU = lambda r: r["n_gpu"] == 1                             # + CPU miss path (extension)
WITH_D = lambda r: not r.get("nodraft")
NO_D = lambda r: bool(r.get("nodraft"))


# ---------------------------------------------------------------------------
# 8. Main
# ---------------------------------------------------------------------------
def fmt_cost(c):
    return "-" if c is None else f"${c:,.0f}"


def describe(r):
    if r is None:
        return "none"
    if r["kind"] == "gdx":
        n = f"{r['n_gpu']}x " if r["n_gpu"] > 1 else ""
        tags = []
        if r["n_gpu"] > 1:
            tags.append("multi-GPU, not built")
        if r["path"] == "hybrid":
            tags.append("CPU miss path, not built")
        t = f" [{'; '.join(tags)}]" if tags else ""
        return f"{n}{r['gpu']} + {r['platform']} + {r['ram_gb']} GB RAM{t}"
    return r["hw"] + (f" + {r['host']}" if r["host"] not in ("-", "server") else "")


def short(r):
    if r is None:
        return "not reachable"
    extra = f", hit {r['hit']*100:.0f}%" if r["kind"] == "gdx" else ""
    return f"{describe(r)}: {fmt_cost(r['cost'])}, {r['tps']:.0f} tok/s (d={r['d']}{extra})"


def main():
    P = fit_calibration()
    rows = []
    for r in CAL:
        p = cal_predict(P, r)
        rows.append(dict(label=r[0], measured=r[5], predicted=round(p, 2), err_pct=round((p - r[5]) / r[5] * 100, 2), src=r[6]))
    errs = [abs(x["err_pct"]) for x in rows]
    rms = math.sqrt(sum(e * e for e in errs) / len(errs))
    b_main, rm_main = fit_beta(TRACE_MAIN)
    b_div, rm_div = fit_beta(TRACE_DIVERSE)
    beta_base = P["beta"]
    beta_pess = beta_base * b_div / b_main
    alpha_base, alpha_pess = ALPHA_TOP6, 0.85
    P11 = fit_calibration([r for r in CAL if "p7" not in r[0]])
    loo = [((cal_predict(P11, r) - r[5]) / r[5] * 100) for r in CAL if "p7" in r[0]]
    # sensitivity: refit with T_tok forced to 0 and with ov forced to 0 / 0.9 (how well-determined are they?)
    sens = {}
    for name, fix in (("Ttok=0", ("Ttok", 0.0)), ("ov=0", ("ov", 0.0)), ("ov=0.9", ("ov", 0.9))):
        old = BOUNDS[fix[0]]
        BOUNDS[fix[0]] = (fix[1], fix[1])
        Pf = fit_calibration()
        BOUNDS[fix[0]] = old
        e = [(cal_predict(Pf, r) - r[5]) / r[5] * 100 for r in CAL]
        sens[name] = dict(P=Pf, rms=math.sqrt(sum(x * x for x in e) / len(e)))

    ueff = fit_unified_eff(P)
    cpu_eff = fit_cpu_eff(P)
    ex, de = gptoss_llamacpp_active()
    pred_pro6000 = 1e3 / (P["T0"] * 36 / 48 + (ex + de) / (P["eff"] * 1792 * GB) * 1e3)
    dsm = next(x for x in MODELS if x["key"] == "DeepSeek-V3/R1")
    ds_fp8 = dict(dsm, quants={"FP8": (688.6, 8.0)})
    h200_ds = baseline_h200(P, ds_fp8, "FP8", 8192, DRAFT_BASE, 0, alpha_base)

    out = dict(params=P, cal=rows, cal_rms_pct=rms, cal_max_pct=max(errs), sensitivity=sens,
               beta_trace_main=b_main, beta_trace_main_rmse=rm_main, beta_trace_diverse=b_div,
               beta_trace_diverse_rmse=rm_div, beta_base=beta_base, beta_pess=beta_pess, alpha_base=alpha_base,
               alpha_pess=alpha_pess, loo_part7_err_pct=loo, P_part11_only=P11, unified_eff=ueff, cpu_eff=cpu_eff,
               pred_pro6000_gptoss=pred_pro6000, pred_8xh200_ds_fp8_ms=h200_ds["step_ms"], models=[])

    L_ = []
    W = L_.append
    W("# model.py output (generated)\n")
    W(f"Fitted: eff={P['eff']:.3f} (of spec VRAM BW), ov={P['ov']:.3f}, T0={P['T0']:.2f} ms/step at 48 layers, "
      f"Ttok={P['Ttok']:.2f} ms per extra verify token (at 48 layers), beta_live={P['beta']:.2f}")
    W(f"Calibration error: RMS {rms:.2f}%, max {max(errs):.2f}% over {len(rows)} runs (5 free parameters)")
    W("Part-11-only fit predicting Part 7: " + ", ".join(f"{e:+.1f}%" for e in loo))
    for k, v in sens.items():
        W(f"Sensitivity refit {k}: RMS {v['rms']:.2f}% (eff {v['P']['eff']:.3f}, ov {v['P']['ov']:.2f}, T0 {v['P']['T0']:.2f}, "
          f"Ttok {v['P']['Ttok']:.2f}, beta {v['P']['beta']:.2f})")
    W(f"Hit curve 1-(1-f)^beta: trace main beta={b_main:.2f} (RMSE {rm_main*100:.1f} pt), diverse beta={b_div:.2f} "
      f"(RMSE {rm_div*100:.1f} pt); live fit beta={beta_base:.2f} -> hit at f=0.42: {hit_rate(0.42, beta_base)*100:.1f}% "
      f"(measured live lookup hit 89.9%)")
    W(f"beta base {beta_base:.2f}; pessimistic {beta_pess:.2f}; alpha base {alpha_base}, pessimistic {alpha_pess}")
    W("Unified-memory eff from published points: " + ", ".join(f"{k} {v:.2f}" for k, v in ueff.items()))
    W(f"CPU expert-compute eff (ktransformers R1 point): {cpu_eff:.2f} of theoretical RAM BW")
    W(f"Check: PRO 6000 gpt-oss-120b predicted {pred_pro6000:.0f} tok/s with 3050-fitted eff/T0 (published 196.3)")
    W(f"Check: 8x H200 DeepSeek-R1 FP8 no-spec step {h200_ds['step_ms']:.1f} ms ({1e3/h200_ds['step_ms']:.0f} tok/s); "
      f"InferenceX best per-token latency 5.7 ms\n")
    W("| run | measured | predicted | err % |")
    W("|---|---:|---:|---:|")
    for x in rows:
        W(f"| {x['label']} | {x['measured']:.1f} | {x['predicted']:.1f} | {x['err_pct']:+.1f} |")
    W("")

    CTXS = (4096, 32768, 131072)
    summary = []
    for m in MODELS:
        mo = dict(key=m["key"], quants={})
        for q in m["quants"]:
            D = derive(m, q)
            qo = dict(file_gb=D["file"] / GB, exp_bits=D["exp_bits"], e_mb=D["e_bytes"] / 1e6,
                      vram_dense_gb=D["vram_dense"] / GB, active_gb=D["active_bytes"] / GB,
                      exp_total_gb=D["exp_total"] / GB, kv_gb={c: kv_bytes(m, c) / GB for c in CTXS}, cases={})
            Palt = sens["ov=0"]["P"]
            for case, draft, beta, alpha, PP in (("base", DRAFT_BASE, beta_base, alpha_base, P),
                                                 ("opt", DRAFT_OPT, beta_base, alpha_base, P),
                                                 ("pess", DRAFT_BASE, beta_pess, alpha_pess, P),
                                                 ("altfit", DRAFT_BASE, Palt["beta"], alpha_base, Palt)):
                if case != "base" and q != m["main"]:
                    continue
                gold, base = search(PP, ueff, cpu_eff, m, q, 4096, draft, beta, alpha)
                c = dict(
                    gold_built=cheapest(gold, 100, BUILT), gold_1gpu=cheapest(gold, 100, ONE_GPU),
                    gold_any=cheapest(gold, 100),
                    gold_built_fast=fastest(gold, lambda r: BUILT(r) and r["cost"] <= 25000),
                    gold_1gpu_fast=fastest(gold, lambda r: ONE_GPU(r) and r["cost"] <= 25000),
                    base_d=cheapest(base, 100, WITH_D), base_nod=cheapest(base, 100, NO_D),
                    base_fast=fastest(base, WITH_D),
                    gold_budget={b: best_under(gold, b, ONE_GPU) for b in (5000, 10000, 20000, 40000)},
                    base_budget={b: best_under(base, b, WITH_D) for b in (5000, 10000, 20000, 40000)},
                )
                ref = c["gold_built"] or c["gold_1gpu"] or c["gold_built_fast"] or c["gold_1gpu_fast"]
                if ref:
                    sw = {}
                    for ctx in CTXS:
                        r = best_over_d(lambda d: gdx_eval(PP, m, q, ref["gpu"], ref["n_gpu"], ref["platform"], ctx,
                                                                  draft, d, beta, alpha, hybrid=ref["path"] == "hybrid",
                                                                  cpu_eff=cpu_eff), draft)
                        sw[ctx] = None if r is None else dict(tps=r["tps"], cache_gb=r["cache_gb"], hit=r["hit"])
                    c["gold_ctx"] = sw
                    r0 = gdx_eval(PP, m, q, ref["gpu"], ref["n_gpu"], ref["platform"], 4096, draft, 0, beta,
                                         alpha, hybrid=ref["path"] == "hybrid", cpu_eff=cpu_eff)
                    c["gold_ref_nodraft_tps"] = None if r0 is None else r0["tps"]
                qo["cases"][case] = c
            mo["quants"][q] = qo
        out["models"].append(mo)

    # ---- markdown
    W("## Per model and quant (4k context; base = measured Leader accept, beta live, alpha 0.67)\n")
    for m, mo in zip(MODELS, out["models"]):
        for q, qo in mo["quants"].items():
            W(f"### {mo['key']} / {q}: {qo['file_gb']:.1f} GB, experts {qo['exp_total_gb']:.0f} GB at {qo['exp_bits']:.2f} bit "
              f"({qo['e_mb']:.1f} MB each), dense in VRAM {qo['vram_dense_gb']:.1f} GB, read/token {qo['active_gb']:.1f} GB")
            W("KV GB at 4k/32k/128k: " + " / ".join(f"{qo['kv_gb'][c]:.2f}" for c in CTXS))
            for case, c in qo["cases"].items():
                W(f"- [{case}] GDX as built (1 GPU, PCIe misses) >=100: {short(c['gold_built'])}")
                W(f"- [{case}] GDX 1 GPU incl. CPU miss path >=100: {short(c['gold_1gpu'])}")
                W(f"- [{case}] GDX any (incl. multi-GPU) >=100: {short(c['gold_any'])}")
                W(f"- [{case}] GDX as built, fastest <= $25k: {short(c['gold_built_fast'])}")
                W(f"- [{case}] GDX 1 GPU incl. CPU path, fastest <= $25k: {short(c['gold_1gpu_fast'])}")
                W(f"- [{case}] Baseline >=100 with drafter: {short(c['base_d'])}")
                W(f"- [{case}] Baseline >=100 no drafter: {short(c['base_nod'])}")
                W(f"- [{case}] Baseline fastest: {short(c['base_fast'])}")
                W(f"- [{case}] best tok/s by budget, GDX(1 GPU) | baseline: " + "; ".join(
                    f"${b//1000}k {('-' if c['gold_budget'][b] is None else f'{c['gold_budget'][b]['tps']:.0f}')} | "
                    f"{('-' if c['base_budget'][b] is None else f'{c['base_budget'][b]['tps']:.0f}')}" for b in c["gold_budget"]))
                if c.get("gold_ctx"):
                    W(f"- [{case}] context on that GDX box (no drafter at 4k: "
                      f"{c['gold_ref_nodraft_tps'] and round(c['gold_ref_nodraft_tps'])} tok/s): " + "; ".join(
                        f"{k//1024}k " + ("no fit" if v is None else f"{v['tps']:.0f} tok/s, cache {v['cache_gb']:.1f} GB, hit {v['hit']*100:.0f}%")
                        for k, v in c["gold_ctx"].items()))
            W("")

    # ---- summary table (main quant)
    S = []
    S.append("| Model (quant, file) | GB read/token | KV f16 @32k | Normal way: cheapest >=100 tok/s (with drafter) | "
             "Normal way, no drafter | GDX: cheapest >=100 tok/s | GDX tok/s pess / base / opt | Savings |")
    S.append("|---|---:|---:|---|---|---|---|---|")
    Palt = sens["ov=0"]["P"]
    for m, mo in zip(MODELS, out["models"]):
        q = m["main"]; qo = mo["quants"][q]; c = qo["cases"]["base"]
        g = c["gold_built"] or c["gold_1gpu"]
        label = "as built" if c["gold_built"] else ("1 GPU + CPU miss path" if c["gold_1gpu"] else "")
        if g is None:
            g = c["gold_1gpu_fast"]; label = "100 not reachable; best 1-GPU box <= $25k"
        b = c["base_d"]; bn = c["base_nod"]
        tri = "-"
        if g:
            vals = []
            for draft, beta, alpha, PP in ((DRAFT_BASE, beta_pess, alpha_pess, P), (DRAFT_BASE, beta_base, alpha_base, P),
                                           (DRAFT_OPT, beta_base, alpha_base, P)):
                r = best_over_d(lambda d: gdx_eval(PP, m, q, g["gpu"], g["n_gpu"], g["platform"], 4096, draft, d,
                                                          beta, alpha, hybrid=g["path"] == "hybrid", cpu_eff=cpu_eff), draft)
                vals.append("-" if r is None else f"{r['tps']:.0f}")
            tri = " / ".join(vals)
        sav = "-"
        if g and b and g["tps"] >= 100:
            sav = f"${b['cost'] - g['cost']:,.0f} ({(b['cost'] - g['cost']) / b['cost'] * 100:.0f}%)"
        S.append(f"| {m['key']} ({q}, {qo['file_gb']:.0f} GB) | {qo['active_gb']:.1f} | {qo['kv_gb'][32768]:.1f} | "
                 f"{short(b) if b else 'none'} | {fmt_cost(bn['cost']) + ', ' + bn['hw'] if bn else 'none'} | "
                 f"{(label + ': ') if label else ''}{short(g)} | {tri} | {sav} |")
    S.append("")
    S.append("| Model | Quant (file GB, expert bits) | Normal way >=100 (drafter) | GDX as built >=100 | GDX best 1-GPU <= $25k (incl. CPU miss path) | Savings |")
    S.append("|---|---|---|---|---|---|")
    for m, mo in zip(MODELS, out["models"]):
        for q, qo in mo["quants"].items():
            c = qo["cases"]["base"]
            b, g, f = c["base_d"], c["gold_built"], c["gold_1gpu_fast"]
            cell = lambda r: "not reachable" if r is None else f"{fmt_cost(r['cost'])}, {r['tps']:.0f} tok/s, {describe(r)}"
            sav = "-" if not (b and g) else f"{(b['cost'] - g['cost']) / b['cost'] * 100:.0f}%"
            S.append(f"| {m['key']} | {q} ({qo['file_gb']:.0f}, {qo['exp_bits']:.1f}) | {cell(b)} | {cell(g)} | "
                     f"{'-' if f is None else f'{f['tps']:.0f} tok/s ({fmt_cost(f['cost'])})'} | {sav} |")
    with open(os.path.join(HERE, "summary.md"), "w", encoding="ascii", errors="replace") as fh:
        fh.write("\n".join(S) + "\n")

    with open(os.path.join(HERE, "results.md"), "w", encoding="ascii", errors="replace") as fh:
        fh.write("\n".join(L_) + "\n")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float):
            return round(o, 4)
        return o
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(clean(out), fh, indent=1)
    print("\n".join(L_[:16]))


if __name__ == "__main__":
    main()
