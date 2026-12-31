# GDX (Goldilox) on larger MoE models and larger machines (scaling study, 2026-12-30)

Status: this is a model-based prediction. No new GPU runs were made (the GPU was busy).
Every tok/s number below is predicted unless it says "measured" or "published".
The model is `bench/scaling/model.py` (stdlib only). Run `python model.py` to regenerate
`results.md`, `results.json` and `summary.md`. `topk_variant.py` gives the top-k what-if.

Target: one user, batch 1, about 100 tok/s, at 4k context, hardware sized to hold 32k context.

## 1. The answer in short

- **GDX generalizes, but only to models whose per-token reads are small.**
  Speed is set by bytes read per verify step divided by VRAM bandwidth, plus PCIe misses.
  A big total size is fine. A big *active* size is not.
- **100+ tok/s on one consumer GPU (predicted):** Qwen3-Next-80B-A3B (used RTX 3090 box, $4.4k, 141 tok/s),
  gpt-oss-120b (used RTX 5090 box, $8.9k, 172 tok/s), Qwen3.5-122B-A10B (5090 box, $8.9k, 127 tok/s),
  GLM-4.5-Air at Q3 (5090 box, $8.9k, 117 tok/s), MiniMax-M2 and DeepSeek-V4-Flash at Q2 (5090 box, $9.5k, 104-110 tok/s).
- **100+ tok/s on one RTX PRO 6000 96 GB box (~$19-21k):** MiniMax-M2 Q4 (124), DeepSeek-V4-Flash native (111),
  Llama 4 Maverick Q3 (107), Qwen3.5-397B Q3 (103).
- **100+ tok/s needs one H200 NVL 141 GB box (~$44-46k):** Qwen3-235B Q4 (128), GLM-4.5 Q4 (101, fails in the pessimistic case),
  Maverick Q4 (190), Qwen3.5-397B Q4 (147), Qwen3-Coder-480B Q3 (116), DeepSeek-R1 Q2_K_XL (115) / IQ1_S (148).
- **Not reachable on any single GPU:** DeepSeek-V3/R1 at Q4, Kimi K2 (any quant), Qwen3-Coder-480B at Q4.
  One RTX PRO 6000 box gives 5-13 tok/s as built, or 14-29 tok/s if misses are computed on the CPU (not built).
  These need 4-8 big GPUs either way.
- **Money saved at equal tok/s** versus the cheapest machine that holds all weights in fast memory
  and uses the same drafter: **0-47%**. For the 130-250 GB models at Q4 it is 5-44% (about 30% in the middle);
  lower quants reach 37-47%. For models under 80 GB it is small or negative, because a Mac Studio M5 Ultra 96 GB
  ($6,799) is a strong baseline there.
- **Versus what people run today on the same card** (stock llama.cpp offload) the gain is large:
  published gpt-oss-120b on an RTX 5090 with CPU offload is ~30 tok/s; GDX predicts ~149 tok/s without a drafter, 172 with.
  On our own 3050 we measured 24 (static split) -> 47.5 (llama.cpp MoE cache) -> 93-95 tok/s (GDX).
- **Biggest risks:** the drafter accept rate on other models (we only measured ours), the hit-rate curve for
  models with 256-512 experts, and DRAM prices (DDR5 RDIMM ~$40/GB makes big-RAM hosts expensive; used DDR4 hosts fix that).

## 2. Summary table (base case, main quant, 4k context)

"Normal way" = all weights in fast memory: one or more GPUs (tensor parallel, ideal engine) or a unified-memory box,
with the same drafter as GDX. "GDX" = one GPU with the hot-expert cache, all experts pinned in host RAM,
misses over PCIe, as `gdx.py` works today. Costs are full boxes (GPU + CPU/board + RAM + PSU/case/SSD).
tok/s columns: pessimistic / base / optimistic (Section 5.4). KV is f16, per sequence.

| Model (quant, file) | GB read per token | KV at 32k | Normal way: cheapest >=100 tok/s | GDX: cheapest >=100 tok/s | GDX tok/s pess / base / opt | Savings | Quality risk |
|---|---:|---:|---|---|---|---|---|
| Qwen3-Next-80B-A3B (UD-Q4_K_XL, 46 GB) | 3.4 | 0.8 GB | Mac Studio M5 Ultra 96GB, $6,799, 157 tok/s | used RTX 3090 + AM5 + 64 GB, $4,388, 141 tok/s | 121 / 141 / 158 | $2,411 (35%) | Low (Q4) |
| gpt-oss-120b (MXFP4 native, 65 GB) | 5.1 | 1.2 GB | Mac Studio M5 Ultra 96GB, $6,799, 121 tok/s | used RTX 5090 + AM5 + 96 GB, $8,932, 172 tok/s | 145 / 172 / 187 | none (-31%), but 42% faster. A used-3090 box ($4,932) gives ~90 tok/s | None (native format) |
| Qwen3.5-122B-A10B (UD-Q4_K_XL, 77 GB) | 5.9 | 0.9 GB | Mac Studio M5 Ultra 96GB, $6,799, 103 tok/s | used RTX 5090 + AM5 + 96 GB, $8,932, 127 tok/s | 98 / 127 / 137 | none (-31%). At UD-Q2_K_XL: 3090 box $4,388, 117 tok/s vs Mac 125 tok/s: 35% | Low at Q4; Q2 moderate |
| GLM-4.5-Air (UD-Q4_K_XL, 68 GB) | 9.1 | 6.2 GB | 8x used RTX 3060 (TP), $9,736, 101 tok/s; 4x used 3090, $11,416, 142 tok/s | Q4: not reachable (5090 box 93 tok/s). Q3_K_XL: 5090 box, $8,932, 117 tok/s | 86 / 98 / 113 (Q4) | Q3: 8% | Q3 low-moderate. Big KV (184 KiB/token) |
| MiniMax-M2 (UD-Q4_K_XL, 132 GB) | 6.6 | 8.3 GB | 8x used RTX 3090 (TP), $19,816, 106 tok/s | RTX PRO 6000 + used EPYC 7003 + 192 GB DDR4, $18,812, 124 tok/s | 111 / 124 / 135 | 5%. At Q2_K_XL: 5090 box $9,476 104 tok/s vs 1x PRO 6000 $17,788: 47% | Low (Q4); Q2 moderate |
| DeepSeek-V4-Flash (FP4+FP8 native, 160 GB) | 10.0 | 0.2 GB | 8x used RTX 3090 (TP), $19,816, 137 tok/s | RTX PRO 6000 + used EPYC 7003 + 192 GB, $18,812, 111 tok/s | 91 / 111 / 127 | 5%. At Q2_K_XL: 5090 box $9,476, 110 tok/s: 13% | None (native) / Q2 moderate |
| Qwen3-235B-A22B (UD-Q4_K_XL, 134 GB) | 13.1 | 6.3 GB | 2x H200 NVL, $78,632, 121 tok/s | H200 NVL + used EPYC 7003 + 192 GB, $43,812, 128 tok/s | 124 / 128 / 139 | $34,820 (44%). One PRO 6000 box: 72 tok/s | Low (Q4) |
| Llama 4 Maverick (UD-Q4_K_XL, 232 GB) | 11.3 | 2.8 GB | 8x used RTX 5090 (TP), $51,816, 137 tok/s | H200 NVL + used EPYC 7003 + 256 GB, $44,116, 190 tok/s | 166 / 190 / 211 | 15%. At Q3: PRO 6000 box $19,116, 107 tok/s vs 2x PRO 6000 $33,632: 43% | Low (Q4); top-1 routing makes misses large (72 MB experts) |
| Qwen3.5-397B-A17B (UD-Q4_K_XL, 245 GB) | 11.2 | 1.1 GB | 4x RTX PRO 6000, $65,016, 135 tok/s | H200 NVL + used EPYC 7003 + 384 GB, $44,724, 147 tok/s | 100 / 147 / 159 | 31%. At Q3: PRO 6000 + AM5 + 256 GB $21,052, 103 tok/s vs 2x PRO 6000 $33,632: 37% | Low (Q4) |
| GLM-4.5 (UD-Q4_K_XL, 204 GB) | 21.4 | 12.3 GB | 2x H200 NVL, $78,632, 111 tok/s | H200 NVL + AM5 + 256 GB, $46,052, 101 tok/s | 88 / 101 / 113 | 41% (fails in pessimistic case). One PRO 6000 box: 44 tok/s | Low (Q4). KV 368 KiB/token eats the cache |
| Qwen3-Coder-480B-A35B (UD-Q4_K_XL, 276 GB) | 21.0 | 8.3 GB | 4x RTX PRO 6000, $65,016, 104 tok/s | Q4: not reachable on one GPU (PRO 6000 box: 13 tok/s; 29 with CPU miss path). Q3: H200 box $44,116, 116 tok/s | 21 / 29 / 32 (Q4, PRO 6000 + CPU path) | Q3: 15% vs 8x 5090 | Q3 moderate for code |
| DeepSeek-V3/R1 (UD-Q4_K_XL, 387 GB) | 22.8 | 2.3 GB | 4x H200 NVL, $150,016, 140 tok/s | Q4: not reachable on one GPU (PRO 6000 box: 8 tok/s; 22 with CPU path). Q2_K_XL: H200 + TRX50 + 384 GB, $58,410, 115 tok/s. IQ1_S: H200 box $44,116, 148 tok/s | 17 / 22 / 25 (Q4, PRO 6000 + CPU path) | Q2: 10% vs 4x PRO 6000; IQ1_S: 15% vs 8x 5090 | Q2 moderate (Aider 65.8 vs 71.6 full); 1-bit high (55.7) |
| Kimi K2 (INT4 native, 594 GB) | 32.9 | 2.3 GB | 8x H200 NVL, $292,016, 110 tok/s (8x PRO 6000 at Q2/Q3: $127,016, ~105 tok/s) | not reachable on one GPU (PRO 6000 box: 5 tok/s; 14 with CPU path). 4x PRO 6000 multi-GPU GDX (not built): $67k, 113 tok/s (opt drafter) | 12 / 14 / 16 (PRO 6000 + CPU path) | - | None at INT4 (native QAT) |

Read the savings column with care. The normal-way baseline is idealized (perfect tensor parallel over PCIe,
same drafter). That makes the savings conservative. Against a no-drafter normal setup, savings are larger
(for example Qwen3-235B: no-drafter normal way needs 2x H200 too; GLM-4.5 needs an 8x H200 server).

Full per-quant table: `summary.md`. Per-case detail (opt, pess, alt fit, budgets, context): `results.md`.

## 3. The physics (why some models cannot reach 100 tok/s)

Batch-1 decode reads every active weight once per step. With a drafter, one step verifies k tokens.
Each extra token in the step adds new experts (union grows as topk x k^0.67) but no new dense weights.
At draft 1 (1.71 tokens per step, measured) the bytes per step and the bandwidth needed for 100 tok/s are:

| Model (main quant) | GB read per token | GB per 2-token step | Effective GB/s for 100 tok/s | Spec GB/s at our 67% efficiency |
|---|---:|---:|---:|---:|
| Qwen3-Next-80B-A3B Q4 | 3.4 | 3.9 | 227 | 340 |
| gpt-oss-120b MXFP4 | 5.1 | 6.3 | 366 | 549 |
| Qwen3.5-122B-A10B Q4 | 5.9 | 7.2 | 422 | 633 |
| MiniMax-M2 Q4 | 6.6 | 8.9 | 522 | 783 |
| GLM-4.5-Air Q4 | 9.1 | 11.4 | 666 | 998 |
| DeepSeek-V4-Flash native | 10.0 | 12.2 | 711 | 1,066 |
| Llama 4 Maverick Q4 | 11.3 | 12.4 | 723 | 1,084 |
| Qwen3.5-397B-A17B Q4 | 11.2 | 13.9 | 814 | 1,220 |
| Qwen3-235B-A22B Q4 | 13.1 | 17.9 | 1,046 | 1,568 |
| GLM-4.5 Q4 | 21.4 | 27.1 | 1,586 | 2,378 |
| Qwen3-Coder-480B Q4 | 21.0 | 28.9 | 1,692 | 2,537 |
| DeepSeek-V3/R1 Q4 | 22.8 | 29.8 | 1,741 | 2,610 |
| Kimi K2 INT4 | 32.9 | 40.0 | 2,338 | 3,505 |

GPU bandwidth (spec): RTX 3090 936 GB/s, RTX 4090 1,008, RTX 5090 and RTX PRO 6000 1,792, H200 4,800.
Fixed per-step overhead (about 2 ms per 48 layers, measured) comes on top.
So a 37B-active model at ~4.6 bits reads ~23 GB per token. Even with speculation it needs ~1.7 TB/s effective.
No single consumer or workstation card has that. This is a hard floor, not a software problem.

The second floor is PCIe. A miss moves a whole expert (2-72 MB) over the link.
At PCIe 5.0 x16 (~49 GB/s pinned) and a 17 ms step, the link can move ~0.8 GB per step.
That only works if the hit rate is ~90%+. With our fitted hit curve, 90% needs ~40% of expert bytes in VRAM,
and 96% needs ~50%. Rule of thumb for the GDX GPU:

    VRAM >= dense weights + KV + draft head + 0.4 x (all expert bytes)

DeepSeek-V3 at Q4 has 375 GB of experts: the rule asks for ~165 GB of VRAM. Kimi K2 asks for ~250 GB.
That is why one 96-141 GB card falls short for them, and why the CPU-compute miss path or more GPUs are needed.

## 4. Method

### 4.1 Step-time model

For a verify step of k = d + 1 tokens (d = drafts per step):

    u(k)    = min(topk x k^alpha, n_experts)              experts touched per MoE layer
    B_exp   = n_moe_layers x u(k) x expert_bytes
    hit     = 1 - (1 - f)^beta,  f = expert cache bytes / all expert bytes
    B_miss  = (1 - hit) x B_exp
    t_gpu   = (T0 + Ttok x (k-1)) x L/48 + allreduce + (B_dense + B_exp + B_kv) / (eff x BW_vram)
    t_bus   = B_miss / (link x link_eff(copy size))
    t_step  = max(t_gpu + (1 - ov) x t_bus, t_bus) + d x t_draft
    tok/s   = tokens_per_step(d) / t_step

- B_dense: attention, router, shared experts, dense FFN layers and output head, read every step.
  The embedding table stays in host RAM (llama.cpp does this).
- B_kv: KV bytes read per step = KV bytes per token x context (+ fixed state of sliding-window or linear layers).
- Copied experts are counted in B_exp too: the kernel reads them from VRAM after the copy.
- link_eff: copy-size efficiency, 1.0 at 2.5 MB, 0.70 at 0.5 MB (measured 8.4 vs 12.2 GB/s on the 3050).
- t_draft = 0.44 ms + draft-layer bytes / (eff x BW). Draft layer = one transformer layer + topk experts + head
  (32k-vocab head for an EAGLE-3 head; full shared head for MTP).
- Tensor parallel (normal way and multi-GPU GDX): bandwidth and links add up; 2 all-reduces per layer
  at 20 us (2 GPUs) + 10 us per extra GPU over PCIe, 8 us over NVLink.
- CPU miss path (extension, not built): misses split between PCIe copy and CPU compute,
  t = t_gpu(all hits) + B_miss / (link + 0.48 x RAM BW) + 30 us per layer of sync. Used only where it is faster.
- Unified-memory boxes: same formula with no misses and a per-platform efficiency fitted from a published point.

### 4.2 Calibration on our RTX 3050 (measured data from docs/RESEARCH_LOG.md)

Fixed inputs: Qwen3-30B-A3B UD-Q3_K_XL, 48 MoE layers x 128 experts, 1.99 MB per expert (12.2 GB of experts),
0.82 GB dense read per token, KV 96 KiB/token, 3050 spec 224 GB/s, pinned PCIe 12.2 GB/s, Leader 95 MB.
alpha = 0.67 from measured verify-batch sharing (Part 6: 3 tokens top-6 -> 30% repeats, 4 tokens -> 37%);
0.58 for top-8 from the trace (k=2 12.0, k=4 18.0, k=8 26.3 experts/layer).
Tokens per step: 1.71 at draft 1, 2.10 at draft 2 (Part 11), 2.08 for the Part 7 runs (accept 0.54).

Fitted (Nelder-Mead on relative error, 12 runs, 5 free parameters):

| Parameter | Value | Meaning |
|---|---:|---|
| eff | 0.667 | fraction of spec VRAM bandwidth reached on weight reads (0.75 of measured 198 GB/s) |
| ov | 0.656 | fraction of PCIe copy time hidden under compute |
| T0 | 1.97 ms | fixed time per step at 48 layers (launches, small kernels, sync) |
| Ttok | 1.58 ms | extra fixed time per extra token in the verify batch at 48 layers |
| beta | 4.73 | live hit-rate curve exponent |

| Run (docs/RESEARCH_LOG.md) | Measured tok/s | Predicted | Error |
|---|---:|---:|---:|
| Part 6, top-8, no Leader, cache 4900 MiB | 67.0 | 67.0 | 0.0% |
| Part 11, draft 1, cache 5347 | 93.5 | 93.5 | 0.0% |
| Part 11, draft 2, cache 5347 | 89.5 | 89.7 | +0.2% |
| Part 11 tune, draft 2, cache 4579 / 4835 / 5091 | 83.7 / 85.6 / 88.1 | 83.6 / 85.8 / 87.9 | -0.1 / +0.2 / -0.3% |
| Part 7, draft 2, cache 4900 / 5150 / 5400 | 85.4 / 87.5 / 89.4 | 85.5 / 87.5 / 89.2 | +0.2 / 0.0 / -0.2% |
| Part 7, draft 2, cache 5600 / 5800 / 6000 | 90.5 / 91.7 / 92.6 | 90.5 / 91.6 / 92.7 | 0.0 / -0.1 / +0.1% |

**Fit error: RMS 0.15%, max 0.26%.** Fitting on Part 11 only and predicting Part 7 gives errors within 0.3%.
This is an in-sample fit on one machine and one model, so it says little about transfer. Honest notes:

- ov and beta trade off. A fit with ov forced to 0 is almost as good (RMS 0.30%, beta 7.25, eff 0.648).
  I ran every scenario with that alternative fit too ("altfit" in results.md). Conclusions do not change;
  GLM-4.5 Q4 drops below 100 in that case.
- Ttok is needed. Without it the fit error is 2.85%. It captures the measured ~5 ms cost of the third verify token.
  I scale it with layer count and keep it GPU-independent, which is pessimistic on fast GPUs.
- The live hit curve (beta 4.73) is flatter than the offline LRU trace (beta 7.25, RMSE 1.0 pt).
  It predicts 92.4% hits at 42% resident; the live lookup hit rate was 89.9% (Part 5). Close.
- Untested prediction you can check when the GPU is free: top-6 with no Leader on today's build at cache 5347
  should give ~79 tok/s (the old 58.6 figure was before pinned experts and the warp kernel).

Out-of-sample checks against published numbers:

| Check | Predicted | Published |
|---|---:|---:|
| gpt-oss-120b on RTX PRO 6000, all in VRAM, llama.cpp tg128 (3050-fitted eff and T0) | 217 tok/s | 196.3 tok/s (+11%) |
| DeepSeek-R1 FP8 on 8x H200, no speculation, step time | 5.0 ms | best per-token latency 5.7 ms (InferenceX) |
| Live hit rate at 42% of experts resident | 92.4% | 89.9% |

Efficiencies fitted from one published point each (used for the normal-way baselines):
Apple 0.50 (M3 Ultra, DeepSeek-R1 Q4_K_M ~17.5 tok/s), DGX Spark 0.79 (gpt-oss-120b ~53 tok/s),
Strix Halo 0.52 (gpt-oss-120b 33.7 tok/s), CPU expert compute 0.48 of theoretical RAM bandwidth
(ktransformers DeepSeek-R1 Q4 on EPYC 9374F + RTX 4090, 14.2 tok/s).

### 4.3 Hit rate for other models

Hit rate depends on the fraction of expert bytes in VRAM, with the live curve 1 - (1-f)^4.73.
Pessimistic variant for flatter routing (models with 256-512 experts, or more varied text):
beta scaled by the diverse trace (5.52 / 7.25) to 3.61, and alpha 0.85 (less expert sharing inside a verify batch).
Our traces show the diverse text set has 7-9 points lower hit rates at the same cache size.

### 4.4 Search

For each model and quant, `model.py` tries every GPU (1, 2 or 4) on four host platforms
(AM5, used EPYC 7003 with DDR4, Threadripper TRX50, EPYC 9005), with and without the CPU miss path,
and every draft depth. Host RAM = file size + 16 GB, rounded up to a DIMM size.
A GDX box that already holds all experts at 32k context is counted as a normal-way box instead.
The normal way tries 1/2/4/8 GPUs of each type, the unified-memory boxes and an 8x H200 server.
It needs all weights + 32k KV + draft head in memory.

## 5. Assumptions

### 5.1 Models (official configs; KV at f16)

| Model | Total / active | Layers (MoE) | Experts / top-k / shared | Expert FFN, hidden | Attention | KV bytes/token | Context | MTP / draft |
|---|---|---|---|---|---|---:|---|---|
| DeepSeek-V3 / R1 / V3.1 | 671B / 37B | 61 (58) | 256 / 8 / 1 | 2048, 7168 | MLA, kv_lora 512 + rope 64 | 70,272 | 128K | 1 MTP layer; 2nd-token accept 85-90%, 1.8x TPS (tech report) |
| Kimi K2 (K2-Thinking INT4) | 1T / 32B | 61 (60) | 384 / 8 / 1 | 2048, 7168 | MLA, 64 heads | 70,272 | 128K (Thinking 256K) | none |
| Qwen3-235B-A22B | 235B / 22B | 94 (94) | 128 / 8 / 0 | 1536, 4096 | GQA 64q/4kv, d128 | 192,512 | 32K native (2507: 256K) | none |
| Qwen3-Coder-480B-A35B | 480B / 35B | 62 (62) | 160 / 8 / 0 | 2560, 6144 | GQA 96q/8kv | 253,952 | 256K | none |
| Qwen3-Next-80B-A3B | 80B / 3B | 48 (48) | 512 / 10 / 1 | 512, 2048 | 12 gated-attention layers (2 kv, d256) + 36 Gated DeltaNet | 24,576 (+38 MB state) | 256K | MTP (no official accept rate) |
| gpt-oss-120b | 117B / 5.1B | 36 (36) | 128 / 4 / 0 | 2880, 2880 | GQA 64q/8kv d64; 18 full + 18 sliding (128) | 36,864 | 128K | none |
| GLM-4.5 | 355B / 32B | 92 (89) | 160 / 8 / 1 | 1536, 5120 | GQA 96q/8kv | 376,832 | 128K | 1 MTP layer (no accept rate published) |
| GLM-4.5-Air | 106B / 12B | 46 (45) | 128 / 8 / 1 | 1408, 4096 | GQA 96q/8kv | 188,416 | 128K | 1 MTP layer |
| Llama 4 Maverick | 400B / 17B | 48 (24) | 128 / 1 / 1 | 8192, 5120 | GQA 40q/8kv; 12 global + 36 chunked (8192) | 49,152 (+1.2 GB chunked) | 1M | none |
| MiniMax-M2 | 230B / 10B | 62 (62) | 256 / 8 / 0 | 1536, 3072 | GQA 48q/8kv, all full | 253,952 | 196K | config says MTP; weights unverified |
| DeepSeek-V4-Flash (2026) | 284B / 13B | 43 (43) | 256 / 6 / 1 | 2048, 4096 | CSA/HCA compressed, 1 KV head d512 | ~6,900 (derived, unverified) | 1M | 1 MTP layer + DSpark drafts |
| Qwen3.5-122B-A10B (2026) | 122B / 10B | 48 (48) | 256 / 8 / 1 | 1024, 3072 | 12 full (2 kv, d256) + 36 DeltaNet | 24,576 (+75 MB) | 256K | MTP |
| Qwen3.5-397B-A17B (2026) | 397B / 17B | 60 (60) | 512 / 10 / 1 | 1024, 4096 | 15 full + 45 DeltaNet | 30,720 (+94 MB) | 256K | MTP |

Quant file sizes (decimal GB, Hugging Face listings) used: see `summary.md`. Main ones:
gpt-oss-120b MXFP4 65.2; Qwen3-Next UD-Q4_K_XL 46.1; GLM-4.5-Air Q4_K_XL 67.7 / Q3_K_XL 54.8;
Qwen3.5-122B Q4_K_XL 77.0 / Q2_K_XL 41.8; MiniMax-M2 Q4_K_XL 131.6 / Q2_K_XL 85.8; Qwen3-235B-2507 Q4_K_XL 134.3;
DeepSeek-V4-Flash native 159.6 / Q2_K_XL 96.8; GLM-4.5 Q4_K_XL 204.4; Maverick Q4_K_XL 232.1 / Q3_K_XL 179.6;
Qwen3.5-397B Q4_K_XL 245.3 / Q3_K_XL 178.7; Coder-480B Q4_K_XL 275.6 / Q3_K_XL 212.7;
DeepSeek-V3.1 Q4_K_XL 386.9 / Q2_K_XL 255.7 / IQ1_S 192.3; Kimi K2-Thinking INT4 594.2 / Q2_K_XL 381.9.
Non-expert weights are assumed at 5.5 bits for GGUF quants and 16 bits (bf16) for native gpt-oss and Kimi INT4 releases;
expert bits are what is left of the file size. Derived expert bits match expectations (Q4_K_XL ~4.5-5.0, Q3_K_XL ~3.5, Q2_K_XL ~2.9).

### 5.2 Hardware and prices used (USD, late December 2026)

Prices are far above MSRP because of the 2025-2026 memory shortage. Street prices move monthly.

| Item | Spec used | Price used | Basis |
|---|---|---:|---|
| RTX 3060 12GB (used) | 360 GB/s, PCIe 4.0 x16 | $340 | eBay Dec avg (GPU Poet) |
| RTX 4060 Ti 16GB (used) | 288 GB/s, PCIe 4.0 x8 | $480 | resale reports Aug 2026 |
| RTX 5060 Ti 16GB | 448 GB/s, PCIe 5.0 x8 | $840 | Amazon 15 Dec |
| RTX 3090 24GB (used) | 936 GB/s, PCIe 4.0 x16 | $1,600 | eBay Dec avg (GPU Poet) |
| RTX 5070 Ti 16GB | 896 GB/s, PCIe 5.0 x16 | $1,600 | Amazon 15 Dec |
| RTX 5080 16GB | 960 GB/s | $2,100 | Amazon 15 Dec |
| RTX 4090 24GB (used) | 1,008 GB/s, PCIe 4.0 x16 | $3,200 | eBay Dec avg (GPU Poet) |
| RTX 5090 32GB | 1,792 GB/s, PCIe 5.0 x16 | $5,600 used / $6,800 new | Nov used avg; Dec new (GPU Poet, Newegg, Amazon). MSRP $1,999 |
| RTX PRO 6000 Blackwell 96GB | 1,792 GB/s | $15,000 | NVIDIA store $13,250 (Jun) -> $16,000 (Aug); launch ~$8,565 |
| H200 NVL 141GB | 4,800 GB/s | $35,000 + $5,000 server chassis (assumption) | ~$31-40k per GPU reports |
| 8x H200 server | NVLink | $315,000 | ~$315k system reports |
| Mac Studio M5 Ultra 96 / 256 / 512 GB | 1.2 TB/s | $6,799 / $10,800 / $22,300 | Apple via TechRadar 3 Nov 2026 (256 GB derived from +$4,000 upgrade) |
| DGX Spark 128GB | 273 GB/s | $6,950 | NVIDIA, from 2 Oct 2026 |
| Framework Desktop Ryzen AI Max+ 395 128GB | 256 GB/s | $3,449 | Phoronix 30 Sep 2026 |
| AM5 (Ryzen 9 9950X + X870E) | 2ch DDR5, 96 GB/s, PCIe 5.0 x16, 256 GB max | $900 | CPU $500 Amazon 9 Dec; board $230-499 |
| Used EPYC 7003 (7713 + H12SSL) | 8ch DDR4, 205 GB/s, 128 PCIe 4.0 lanes | $2,100 | eBay combo asking $2,076 (Feb 2026) |
| Threadripper 9960X + TRX50 | 4ch DDR5, 205 GB/s, PCIe 5.0 | $2,250 | MSRP $1,499 + board |
| EPYC 9175F + H13SSL | 12ch DDR5, 576 GB/s, 128 PCIe 5.0 | $4,000 | $2,349-3,999 CPU + $649-1,023 board |
| DDR5 UDIMM | - | $17/GB | floor $12.5, median $20/GB (30 Dec); 2x48 kits ~$15.7/GB |
| DDR5 RDIMM | - | $40/GB | $35-45/GB open market; 32 GB spot down 38% from peak |
| DDR4 RDIMM | - | $4.75/GB | 64 GB DDR4-2666 $304 new |
| PCIe pinned host-to-device | 0.78 x theoretical: 4.0 x8 12.3, 4.0 x16 24.6, 5.0 x16 49 GB/s | - | our 3050 12.2 of 15.75; reports ~25 (4.0 x16), ~55 (5.0 x16) |
| Other parts | PSU, case, cooler, 2 TB NVMe | $800 + $300 per extra GPU | assumption (2 TB Gen5 NVMe ~$380 sourced) |

The used EPYC 7003 + DDR4 host is the quiet winner for GDX. It holds 512 GB for ~$4.5k, and the experts only
need to feed a PCIe 4.0 x16 link. A DDR5 RDIMM host with the same RAM costs ~$20k of RAM alone.
GDX prefers PCIe 5.0 only when the miss traffic is high (DeepSeek Q2 on H200 picked TRX50 for that reason).

Cloud, for comparison (per GPU-hour, 30 Dec 2026): H200 $3.29-5.29, H100 SXM $1.94-4.39, RTX PRO 6000 $1.13-2.79,
RTX 5090 $0.39-1.39, RTX 4090 $0.34-0.89 (Runpod live API, Vast.ai snapshot); AWS p5 $6.88/GPU, GCP a3 $11.06/GPU.
A $44k H200 GDX box equals ~12,000 hours of a $3.6/h H200 rental (1.4 years at 24/7).

### 5.3 Normal-way baseline

All weights + 32k KV + draft head in fast memory. Multi-GPU uses ideal tensor parallel at the same per-GPU efficiency
plus all-reduce latency. Real engines with GGUF quants on consumer cards often fall back to layer split, which gives
no bandwidth gain. So the baseline is optimistic and the savings are conservative.
Hosts: AM5 for 1-2 GPUs, used EPYC 7003 + 256 GB DDR4 for 3-8 GPUs (x8 risers above 5).

### 5.4 Drafter cases

- **Base**: our measured Leader. 1.71 tokens/step at draft 1, 2.10 at draft 2. This assumes a trained EAGLE-3 head
  of similar quality exists for each model. We built one for Qwen3-30B (fine-tune, 68 min on the 3050 plus a 17.7 GB feature dump).
  For a 200-600B model the feature dump means running the full model over ~1M tokens: hours, not minutes.
- **Optimistic**: MTP-class heads (DeepSeek-V3 reports 85-90% second-token acceptance): 1.87 / 2.55 / 3.05 tokens/step
  at 1 / 2 / 3 drafts, with the full shared output head read per draft. DeepSeek, GLM-4.5, Qwen3-Next, Qwen3.5 and
  DeepSeek-V4 ship MTP layers. Whether llama.cpp runs those MTP layers as drafters today is unverified.
- **Pessimistic**: base drafter, flatter hit curve (beta 3.61) and less expert sharing (alpha 0.85).
- **Altfit**: base drafter with the alternative calibration (ov 0, beta 7.25).

## 6. Per-model notes

**KV cache.** KV lives in VRAM and comes straight out of the expert cache. It also adds read time every step.

| Model | KV f16 at 4k / 32k / 128k | GDX box | tok/s at 4k / 32k / 128k (cache GB, hit) |
|---|---|---|---|
| Qwen3-Next-80B Q4 | 0.14 / 0.84 / 3.3 GB | used 3090 | 141 / 127 / 96 (19.6 -> 16.5 GB, 94 -> 90%) |
| gpt-oss-120b | 0.16 / 1.2 / 4.8 GB | 5090 | 172 / 155 / 115 (26.8 -> 22.1 GB, 94 -> 88%) |
| Qwen3.5-122B Q4 | 0.18 / 0.9 / 3.3 GB | 5090 | 127 / 120 / 100 |
| GLM-4.5-Air Q4 | 0.77 / 6.2 / 24.7 GB | 5090 | 93 / 65 / does not fit |
| MiniMax-M2 Q4 | 1.0 / 8.3 / 33.3 GB | PRO 6000 | 124 / 85 / 41 (90.7 -> 58.4 GB) |
| DeepSeek-V4-Flash | 0.03 / 0.23 / 0.9 GB | PRO 6000 | 111 / 109 / 105 |
| Qwen3-235B Q4 | 0.8 / 6.3 / 25.2 GB | H200 | 128 / 114 / 82 |
| GLM-4.5 Q4 | 1.5 / 12.3 / 49.4 GB | H200 | 101 / 81 / 44 (125.6 -> 77.8 GB, 99 -> 91%) |
| Llama 4 Maverick Q4 | 1.4 / 2.8 / 7.6 GB | H200 | 190 / 180 / 153 |
| Qwen3.5-397B Q4 | 0.22 / 1.1 / 4.1 GB | H200 | 147 / 143 / 129 |
| DeepSeek-V3/R1 Q4 | 0.29 / 2.3 / 9.2 GB | PRO 6000 | 8 / 8 / 7 (as built) |
| Kimi K2 INT4 | 0.29 / 2.3 / 9.2 GB | PRO 6000 | 5 / 4 / 4 (as built) |

MLA (DeepSeek, Kimi) and linear-attention hybrids (Qwen3-Next, Qwen3.5, DeepSeek-V4) have tiny KV.
They keep their speed at long context. Wide GQA models (GLM-4.5, MiniMax-M2, Qwen3-235B, Coder-480B) lose 20-60% at 128k.
q8_0 KV halves these sizes (on our 3050 it was slower at short context, Part 7).

**Small-active models (Qwen3-Next, gpt-oss-120b, Qwen3.5-122B).** This is where GDX is strongest.
They behave like our Qwen3-30B: a 24-32 GB card holds 30-45% of experts and the hit rate is ~88-94%.
Against Apple, GDX wins on price only with a used 3090. It wins on speed in most cases.
Qwen3-Next has 512 tiny experts (1.8 MB at Q4, 0.6 MB per tensor). Copies are less efficient; this is in the model.

**Mid models (MiniMax-M2, DeepSeek-V4-Flash, Maverick, Qwen3.5-397B).** One RTX PRO 6000 + a used DDR4 server reaches ~100-125 tok/s.
The normal way needs 8x 3090 (2.8 kW) or 2-4x PRO 6000. Savings are 5-43% depending on quant.
Power also favors GDX: one 600 W card versus 8x 350 W.

**Large-active models (Qwen3-235B, GLM-4.5, Coder-480B, DeepSeek-V3/R1, Kimi K2).** One consumer or workstation card cannot do 100 tok/s.
An H200 can for Qwen3-235B and GLM-4.5 at Q4, and for Coder-480B and DeepSeek-R1 at Q3/Q2/1-bit.
DeepSeek-V3/R1 at Q4 and Kimi K2 need 4+ big GPUs. Multi-GPU GDX (not built) predicts
4x RTX PRO 6000 + used EPYC 7003 + 512 GB: $66k, ~109 tok/s for DeepSeek Q4, versus $150k (4x H200) the normal way.
That number assumes tensor-parallel expert caching across GPUs, which gdx.py does not do.

**Top-k reduction** (what we did on Qwen3-30B, 8 -> 6): it cuts expert bytes ~25% and adds 5-15% tok/s,
up to ~25% where misses dominate (`topk_variant.md`). It turns GLM-4.5-Air Q4 into a 107 tok/s 5090 box and lifts Qwen3-235B on one PRO 6000 from 72 to 82 tok/s.
It does not rescue DeepSeek Q4 (22 -> 27 tok/s) or Kimi K2 (14 -> 18).

## 7. Intelligence and serve-ability

- **Quant level.** Every GDX pick in the main table is at the same quant as its baseline. Quality is equal by construction.
  The savings come from where the experts live, not from a smaller model.
- **Published quant quality.** DeepSeek-V3.1 on Aider Polyglot (unsloth dynamic quants, non-thinking): full 71.6, 5-bit 70.7,
  4-bit 69.7, 3-bit 68.4, 2-bit 65.8, 1-bit 55.7 (thinking: full 76.1, 3-bit 75.6, 2-bit 66.7).
  DeepSeek-R1 1.58-bit dynamic (131 GB) scored 6.92/10 on a Flappy Bird test; IQ2_XXS 9.17. gpt-oss and Kimi K2-Thinking
  were trained in MXFP4 / INT4, so their native files are the reference. Gemma-3-27B dynamic KLD (dense, for scale):
  Q4_K_XL 0.024, Q3_K_XL 0.081, Q2_K_XL 0.221. Our own Qwen3-30B: Q3 top-6 KLD 0.073, 89.6% same top token, PPL 3.893 vs 3.903.
- **Rule of thumb.** Q4 is safe. Q3 is a small loss (about 1-3 Aider points on DeepSeek). Q2 costs ~6 points. 1-bit costs ~16.
- **Top-k reduction.** Not used in the main table. Published: halving experts on Qwen3.5-397B (10 -> 5) loses 0.55 MMLU points
  with a suitable normalization, but 4.65 points on a 35B-A3B model with plain renormalization (arXiv 2609.04575);
  greedy accuracy holds while pass@n drops (2602.02443); degradation is graceful down to ~75% of experts, then collapses,
  hardest on low-resource languages (2612.13386). Treat 25% cuts as testable, not free.
- **Serve-ability.** GDX is single-user, batch 1. Prefill is slower than an all-VRAM box when it must stream experts.
  Throughput for many users is the normal way's strength; this study does not cover it.
  gdx.py is one GPU and CUDA only. AMD (R9700) and Apple are out unless ported.
  The CPU miss path and multi-GPU caching are design extensions, not built.

## 8. Uncertainties (largest first)

1. **Drafter quality on other models.** Base case assumes our Leader's acceptance (0.71 at draft 1). A head for a
   200-600B model has not been built. MTP heads may do better (85-90% reported for DeepSeek) but llama.cpp support is unverified.
2. **Hit curve transfer.** Calibrated on one model with 128 experts. Models with 256-512 experts, top-1 routing (Maverick)
   or different text may be flatter. The pessimistic case covers a 7-9 point drop; it flips GLM-4.5 Q4 to "not reachable" on one GPU,
   pushes Qwen3.5-122B Q4 onto the (unbuilt) CPU miss path, and lowers Qwen3.5-397B Q4 to exactly 100.
3. **Calibration identifiability.** 5 parameters on 12 runs from one box. ov and beta trade off (alternative fit RMS 0.30%).
   Out-of-sample checks are +11% (PRO 6000 gpt-oss) and -13% (8x H200 latency). Expect +-15% on absolute tok/s for new hardware.
4. **Fixed overheads on fast GPUs.** T0 and Ttok are absolute ms per layer from the 3050. On a 5090 or H200 they may shrink
   (pessimistic for us) or launch overhead may dominate more (optimistic). At 150+ tok/s this term is 20-40% of a step.
5. **Prices.** GPU and DRAM prices are 1.5-6x pre-shortage levels and move monthly. Used prices vary. H200 chassis cost,
   PSU/case and riser costs are assumptions. The H200 NVL in a non-server host is not a supported setup.
6. **Baseline idealization.** Perfect tensor parallel over PCIe and the same drafter make the normal way look better than most
   real llama.cpp setups. This lowers our savings. It is deliberate.
7. **Unverified specs.** DeepSeek-V4 KV per token is derived. MiniMax-M2 MTP weights unverified. Llama 4 fields from a mirror config.
   Some prices (EPYC 7003 combo, AM5 board, 5090 used) are asking prices or month-old averages.
8. **Not modelled:** prefill speed, thermal/power limits, PCIe contention with multiple GPUs on one root complex,
   expert prefetch, CPU RAM bandwidth when several links pull at once beyond a 70% cap.

## 9. Sources (accessed 2026-12-30)

Measured: `docs/RESEARCH_LOG.md` Parts 1-11 and routing traces from the research runs (trace files not shipped).

Model specs (config.json and model cards): `https://huggingface.co/<repo>/resolve/main/config.json` for
deepseek-ai/DeepSeek-V3, DeepSeek-R1, DeepSeek-V3.1, DeepSeek-V4-Flash; moonshotai/Kimi-K2-Instruct, Kimi-K2-Thinking;
Qwen/Qwen3-235B-A22B(-Instruct-2507), Qwen3-Coder-480B-A35B-Instruct, Qwen3-Next-80B-A3B-Instruct, Qwen3.5-122B-A10B, Qwen3.5-397B-A17B;
openai/gpt-oss-120b; zai-org/GLM-4.5, GLM-4.5-Air; MiniMaxAI/MiniMax-M2; unsloth/Llama-4-Maverick-17B-128E-Instruct (mirror; meta-llama gated).
DeepSeek-V3 tech report (MTP acceptance): https://arxiv.org/html/2412.19437v2 . GLM-4.5 report: https://arxiv.org/html/2508.06471 .
File sizes: `https://huggingface.co/api/models/<repo>/tree/main?recursive=true` for unsloth/*-GGUF and official repos.

Quant quality: https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/unsloth-dynamic-ggufs-on-aider-polyglot ;
https://unsloth.ai/docs/models/tutorials/deepseek-r1-how-to-run-locally/deepseek-r1-dynamic-1.58-bit ;
https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs . Top-k papers: https://arxiv.org/abs/2609.04575 ,
https://arxiv.org/abs/2602.02443 , https://arxiv.org/abs/2609.09241 , https://arxiv.org/abs/2612.13386 , https://arxiv.org/abs/2510.12357 .

GPU prices and specs: gpupoet.com/gpu/learn/price/december-2026/ (rtx-5090, rtx-4090, rtx-3090, rtx-3060);
originalpricing.com/gpu-prices/ (15 Dec 2026); resaleprices.com/gpu/nvidia-rtx-4060-ti-16gb;
buysellram.com/blog/nvidia-consumer-gpu-price-report-august-2026/; newegg.com/p/N82E16814930148;
tomshardware.com (RTX PRO 6000 to $13,250); igorslab.de (RTX PRO 6000 $16,000, 14 Aug 2026);
intuitionlabs.ai/articles/nvidia-ai-gpu-pricing-guide (H100/H200); nvidia.com/en-us/geforce/graphics-cards/compare/;
nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/; nvidia.com/en-us/data-center/h200/.

Unified memory: nvidia.com/en-us/products/workstations/dgx-spark/; hwbusters.com (DGX Spark 128GB $6,950);
phoronix.com/news/Framework-Desktop-Gorgon-Halo; techradar.com (Mac Studio M5 Ultra pricing, 3 Nov 2026);
macworld.com/article/3220024 (M5 Ultra, 25 Aug 2026).

Platforms and memory: cpubenchmark.net/compare/6557vs6449/; newegg.com/amd-epyc-9175f-socket-sp5/p/N82E16819113871;
newegg.com/p/N82E16813183819 (H13SSL); tomshardware.com (Threadripper 9000 pricing); ebay.com/itm/166835623864
(EPYC 7713 + H12SSL-I combo, $2,076 asking, Feb 2026); us.msi.com/news/detail/...-143318 (AM5 256 GB support);
datacenterdisk.com/trends/ram and /trends/server-ram; wccftech.com (server DDR5 spot down ~40%, 16 Dec 2026);
info.fusionww.com/blog/rdimm-shortages-and-the-shift-in-server-shipments.

Interconnect and storage: developer.nvidia.com/blog/nvidia-nvbandwidth-...; forums.developer.nvidia.com (PCIe H2D);
originalpricing.com/ssd-prices/.

Cloud: Runpod REST API list-gpu-types (live, 30 Dec 2026); aliteq.com/vast-ai-pricing; lambda.com/pricing;
calculator.holori.com/aws/ec2/p5.48xlarge; cloud.google.com/products/compute/pricing/accelerator-optimized.

Published benchmarks: github.com/ggml-org/llama.cpp/discussions/15396 (gpt-oss-120b: PRO 6000 196.3, 5090 + CPU ~30);
github.com/ggml-org/llama.cpp/discussions/16578 (DGX Spark gpt-oss); raw.githubusercontent.com/lhl/strix-halo-testing/main/llm-bench/README.md;
macrumors.com/2025/03/17/apples-m3-ultra-runs-deepseek-r1-efficiently/; kvcache-ai.github.io/ktransformers/en/DeepseekR1_V3_tutorial.html
and r/LocalLLaMA 1ilzcwm (EPYC 9374F + 4090, 14.2 tok/s); inferencex.semianalysis.com/run/deepseek-r1-on-h200;
forum.level1techs.com (Ornith-397B on PRO 6000 + DDR4 EPYC, 20-24 tok/s; M5 Ultra DeepSeek-V4.1-Flash 49.8 / 67.3 with MTP).
