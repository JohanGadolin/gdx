# Goldilocks research log (2026-12-29 to 2026-12-30)

> GDX was called Goldilocks while this log was written. `goldi.py` in this log is now `gdx.py`.

This is the lab notebook of the project, in the order the work was done. Numbers are from one machine
(below). Script and log names refer to the research tree: some of them (profilers, simulators, traces,
server logs) are not in this repository. For the current settings see [SETTINGS.md](SETTINGS.md); for the
design see [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

## Goldilocks baseline results (2026-12-29)

Machine: RTX 3050 8 GB (display GPU, WDDM, 5.7 GiB free), PCIe 4.0 x8, i7-11700KF, 32 GB DDR4-2400, Windows 11.
Model (Trailer): `Qwen/Qwen3-30B-A3B-GGUF` Q4_K_M (17.28 GiB). llama.cpp b13793, CUDA 13.5 build. Batch 1, ctx 4096, flash attention on, 8 threads.

## Hardware (bw.py)
| Path | Measured |
|---|---|
| RAM -> VRAM, pinned, >= 2.5 MB | 12.2 GB/s (8.4 GB/s at 0.5 MB) |
| VRAM | ~198 GB/s |
| Host RAM read (torch) | ~25 GB/s (llama.cpp tuner fit: CPU 40.4 GiB/s on experts) |
| Upload as seen by llama.cpp | 9.3 GiB/s |

## Model bytes (gguf_bytes.py)
- 1.92 GB of weights read per generated token: 1.10 GB active experts (8 of 128 per layer x 48 layers, ~2.5-2.9 MB each) + 0.82 GB attention, router, output head.
- All experts: 17.55 GB. One layer of experts: 0.37 GB.
- One-token ceiling if everything were in VRAM: 103 tok/s at 100% of VRAM bandwidth, ~75 tok/s at 70%.

## Generation speed (tok/s, batch 1)
| Setup | Gen tok/s | Notes |
|---|---:|---|
| CPU only | 13.5 | matches RAM roofline (13.0) |
| Attention on GPU, all experts on CPU (`-ncmoe 48`) | 17.0 | |
| Best static split (`-ncmoe 34`, 14 expert layers on GPU) | 23.5 / 24.1 | llama-bench / server. VRAM full at 7.75 GB |
| llama.cpp MoE cache, untuned (`--moe-cache-fit`) | 12.4 | 8 GB prompt-cache reserve pushed experts to SSD. Not fair |
| MoE cache, `--cache-ram 0`, cpu-share 1.0 | 22.9 | cache never updates, same as static split |
| **MoE cache, 5184 MiB, cpu-share 0.8 (tuner pick)** | **47.5** (no-think) / **50.0** (think) | tuner predicted 55.2 on its own prompt |
| + Qwen3-0.6B draft, n=4 | 40.0 | accept 60%; draft costs ~4-5 ms/token |
| + Qwen3-0.6B draft, n=3, p-min 0.6 | 37.4 | accept 81% |
| + EAGLE-3 head (AngelSlim), n=3 / 5 / 8 | 38.9 / 31.0 / 28.0 | accept 42% / 29% / 19%; think mode 37.2 at 32% |
| ngram-mod spec | invalid | drafts only on the repeat of an identical prompt |

Prompt processing: 340 tok/s (pp512, static split).

## llama.cpp MoE cache tuner (tune_report.md)
Hits 92-95% at a 4992 MiB cache. Fitted: per-token GPU work outside experts ("rest") = 13.78 ms -> one-token ceiling ~72 tok/s even at 100% hits.

## Routing traces (goldilocks_trace.py, 9,204 decode tokens)
- Token-to-token expert reuse: 49.7% per layer.
- Union for k consecutive tokens: k=2 12.0, k=4 18.0, k=8 26.3 experts/layer (bytes per token 0.75x / 0.56x / 0.41x of k=1).
- Hit rate vs VRAM budget for experts: 4 GiB -> LRU 88.2%, Belady 94.9%, static-hot 82.4%. 5 GiB -> 94.4% / 97.6% / 89.0%.

## Where 100+ tok/s has to come from
1. One token per pass cannot reach 100 here: 13.8 ms fixed GPU work + experts. Multi-token passes (speculative verify) are required.
2. Verify pass cost today: ~61 ms for ~4 tokens = 2.7x a one-token pass (23 ms). The bytes say ~1.7x. Target: <= 30 ms for k=4.
3. Leader: need >= 3 accepted tokens per pass at <= 1 ms per draft token. EAGLE-3 head gives 1.3-2.7. A head trained on this Q4 Trailer's own outputs is needed.
4. Budget that reaches 100+: k=4, draft 4 x 1 ms + verify 26 ms = 30 ms per pass, 3.2 accepted -> ~107 tok/s.

## Part 3: caching and smaller experts (2026-12-29, afternoon)
Expert size: Q4_K_M 2.86 MB/expert, UD-Q3_K_XL 2.08 MB (ratio 0.73; 13 layers keep Q4_K down).

| Trailer | cache | tok/s (serve_bench, no-think) | notes |
|---|---|---|---|
| Q4_K_M | 5184 MiB, share 0.8 | 45.9 | same-day reference |
| UD-Q3_K_XL | 5184 MiB, share 0.8 | **52.7** | +15%; sim predicted 61.5 |
| UD-Q3_K_XL | 5700 MiB, -ub 512, KV q8_0 | 52.5 | no gain |
| UD-Q3_K_XL | 6200 MiB, -ub 512, KV q8_0 | 46.1 | VRAM 7934 MiB, spills |
| Q4_K_M top-6 | 5184 MiB | 50.1 | |
| UD-Q3_K_XL top-6 | 5184 MiB | **58.6** | |

Verify-pass cost (pass_cost.py, ms):

| k | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| Q4_K_M | 22.7 | 29.2 | 45.0 | 63.2 | 76.5 |
| UD-Q3_K_XL | 21.1 | 24.6 | 35.0 | 43.6 | 51.2 |

Q3 cache hit rate (ubatch <= 8): 84.8% (Q4: 74%).

Quality vs Q4_K_M (llama-perplexity KLD, 24 x 512 tokens of held-out UltraChat answers):

| variant | mean KLD | 99% KLD | same top token | PPL (Q4 = 3.903) |
|---|---|---|---|---|
| UD-Q3_K_XL | 0.055 | 0.47 | 90.9% | 3.841 |
| Q4_K_M top-6 | 0.032 | 0.29 | 92.5% | 3.966 |
| UD-Q3_K_XL top-6 | 0.073 | 0.59 | 89.6% | 3.893 |

Cache sim (cache_sim.py, varied-text trace): the CPU share between 0.6 and 0.95 moves tok/s by < 4%. The fixed ~13.8 ms per pass dominates. One-token decoding levels off near 60 tok/s on this card; 100+ needs multi-token verify passes.

## Part 4: trained Leader (live, Q3 Trailer, cache 4900 MiB)
Leader = AngelSlim EAGLE-3 head fine-tuned 2 epochs on 1466 sequences of Q4 Trailer features (leader/train_eagle3.py).
Offline tau (5 drafts): 2.29 -> 2.71; step-1 acc 0.587 -> 0.669. GGUF: models/Qwen3-30B-A3B-eagle3-goldilocks-q8_0.gguf.

| setup (goldi.py) | tok/s | code / prose / list | accept |
|---|---|---|---|
| Q3, no Leader | 52.7 | 50.9 / 53.5 / 53.7 | - |
| Q3, AngelSlim n=3 | 48.4 | 60.0 / 44.3 / 41.0 | 32% |
| Q3, trained n=3 | 55.7 | 68.0 / 54.2 / 44.9 | 42% |
| Q3, trained n=2 | 59.2 | 66.6 / 58.5 / 52.5 | 51% |
| Q3, trained n=5 | 48.5 | 64.3 / 43.3 / 37.7 | 29% |
| Q3, trained n=4, p-min 0.5 | 51.7 | | 54% |
| Q3 top-6, trained n=3 | 63.0 | 77.1 / 61.2 / 50.7 | 40% |
| **Q3 top-6, trained n=2** | **65.5** | 71.4 / 67.0 / 58.1 | 49% |

Draft backend sampling is on by default (no change). Draft cost now ~2 ms/token.

## Part 5: fixed cost, prefetch (2026-12-29 evening)
Profile (nsys --cuda-graph-trace=node, bench/prof_*.py):
- Default mmap'd experts: the MoE cache looks up on the host, ~76 GPU->CPU round trips per token (32-byte expert ids + sync), GPU idle ~45% of a pass.
- Pinned experts (`-lm none`) turn on llama.cpp's in-graph lookup: no round trips. With `--moe-cache-cpu-share 0`: Q3 52.7 -> 56.6 tok/s; Q3 top-6 + trained Leader n=2: **74.1** (release build), 75.3 (source build).
- Q3 one-token pass after that: ~15-16 ms GPU compute + ~2.4 ms exposed copies. Expert matmuls run twice per layer (cached pass ~70 us, copied pass ~8 us); down projection at ~77 GB/s of 198; ~3 ms of small kernels.

Cross-layer prediction (leader/pregate_eval.py, Q3, 7.7k tokens): router of layer L on the input of layer L-1 finds 84% of L's experts in its top 8 (94% in top 12); same layer from its input 90%; previous token 44%.

Prefetch (source build, GOLDI_PREFETCH=n, off by default): real lookup hit rate 89.9% -> 97.5%, but no speed gain (k=1 18.8 -> 19.5 ms; with Leader 75.3 -> 71.6 tok/s). The two-pass lookup already hides most copies; prefetch adds ~1 ms/token of router/top-k/assign. Output not deterministic with prefetch on: a race not found yet. Do not use.

## Part 6: kernels with Nsight Compute (2026-12-30, night)
Setup for all live numbers: source build, Q3 top-6, trained Leader n=2, pinned, share 0, cache 4900 (goldi.py --quant q3 --experts 6 --leader trained --draft 2).

Warp kernel (one-token MMVQ, one warp per row group, GOLDI_MMVQ_WARP, on by default): Q3 top-8 no Leader 57.6 -> 67.0 tok/s, KLD unchanged. With Leader: 77.05 tok/s.

ncu, multi-token MoE kernel (Q3_K down, 128 experts, 3 tokens): 105 us, DRAM 75% of peak (16.2 MB = 24 pairs x one full expert matrix, no reuse), SM 73%, 88 registers, occupancy 34%, LSU 73% (Q3_K blocks are 110 bytes: only 2-byte loads).

Expert sharing in a verify step (Q3 routes): 3 tokens top-6 -> 30% of expert reads are repeats (4 tokens: 37%).

| change (switch) | result |
|---|---|
| grouped kernel, one block per expert (GOLDI_MMVQ_GROUP=1, off) | slower: 0.65-0.97x on down, up to 1.24x on gate/up with sharing; live 64 vs 77 tok/s (first version). Fixed cost per warp, 121-151 registers. |
| channel-fast block order (GOLDI_MMVQ_CHFAST, on) | all slots of the same rows run together, a shared expert is an L2 hit: DRAM bytes -40% (down) / -33% (gate/up), L2 hit 10% -> 52%; gate/up 1.14-1.23x with sharing |
| 4 rows per block for K <= 1024 (GOLDI_MMVQ_MOE_RPB, auto) | down Q3_K 1.04-1.30x, instructions 8.75 M -> 7.52 M |
| lane units for small K (GOLDI_MMVQ_UNITS=1, off) | all lanes busy (24.7 -> 31.3 of 32) but no fewer instructions: no gain |

Live, same session A/B: old order 72.36 tok/s, new defaults **78.01** tok/s (+7.8%). Run-to-run drift is a few %: compare A/B pairs only.

Live profile of one verify step (nsys, bench/prof/spec_v2, 31.8 ms/step, ~2.2 tokens/step):
- compute 21.7 ms: MoE expert kernel 11.3 (gate/up 6.9, down 4.4), dense MMVQ 6.7 (target head Q6_K 1.34 ms at 190 GB/s, Leader head Q8_0 3 x 0.37 ms, attention ~3 ms), rest ~3.7
- GPU idle waiting on PCIe copies 5.5 ms: cache_fill runs at full bus speed (3 streams share 12 GB/s), bus busy ~11 ms/step, half hidden
- GPU idle with nothing running 4.6 ms: Leader phase ~4 ms (4 passes, GPU busy 2.4 ms, syncs and CPU between), 7 target graph launches at 230-470 us of CPU each

Q3 Leader retrain: 600 Q3 own-text answers (data/gen/gen_q3.jsonl) + 1500 reference answers, 2100 sequences, 1.44 M tokens, features 17.7 GB (train_feats_q3.bin on a data disk, dump 69 min). Current Leader on the Q3 eval set: tau k=2 2.22, k=4 2.83.

Q3 Leader retrain: no gain. Offline tau flat from init to step 300 (k=2 2.22 -> 2.22 -> 2.22, k=4 2.83). Stopped at step 300; the Q4-trained Leader already fits the Q3 Trailer.

Copy order (GOLDI_FILL_SPLIT, on): up and gate are copied first (side by side), down after them on the gate stream; the second pass of up/gate waits only for its own copies (one event per copy), down for all. Greedy output identical on/off (md5 of 400-token answer, 2 runs each).

Final live table (same session, goldi.py --quant q3 --experts 6 --draft 2):

| setup | tok/s | code / prose / list | accept |
|---|---|---|---|
| copy split off, Leader Q8_0 | 80.24 | 81.0 / 86.3 / 73.5 | 0.537 |
| copy split on, Leader Q8_0 | 81.70 / 81.97 | 83.1 / 87.3 / 74.6 | 0.537 |
| **copy split on, Leader with Q4_K head (--leader trained-q4head)** | **83.35** | 84.8 / 88.9 / 76.3 | 0.535 |

Single code prompt (hash map in C, 400 tokens): 92-98 tok/s. goldi.py and serve_bench.py now default to the source build.

## Part 7: VRAM for the cache, Leader cost (2026-12-30 midday)

All runs: Q3 top-6, draft 2, same session per table. Bench = 3 prompts x 2 runs (serve_bench.py).

| Change | tok/s before -> after | Note |
|---|---|---|
| Leader Q5_K_M + Q4_K head (`--leader trained-q5`) | 83.4 -> 85.1 | accept 0.54 (Q4_K_M: 84.5, accept 0.528) |
| Target sampling on GPU (`-bs`) | 83.5 -> 82.9 | no gain, not used |
| EAGLE-3 graph: FFN + head only on output rows (eagle3.cpp) | 85.1 -> 85.2 | refresh pass 756 -> 133 us, but the Leader phase is CPU-bound |
| Merge KV refresh into seed pass (GOLDI_EAGLE_DEFER=1) | 85.2 -> 84.6 | seed pass changes shape, runs without CUDA graphs; default off |
| Skip the server queue hand-off (GOLDI_NO_YIELD=1, goldi.py default) | 85.15 -> 85.9 | two thread wake-ups per yield |
| Expert cache 4900 -> 6000 MiB | 85.4 -> 92.6 | 5150: 87.5, 5400: 89.4, 5600: 90.5, 5800: 91.7, 6000: 92.6, 6200: 59 (driver spills to system RAM) |
| `--spec-draft-n-ubatch 64` | VRAM -118 MiB | Leader compute buffer 598 -> 212 MiB; 6100 MiB cache then fits (92.9) |
| q8_0 KV at 6300 MiB cache | 90.4 | slower than f16 KV at 6000 |
| -ub 640/768 (cache borrow) | 92.2 / 91.7 | no gain |

Final (same session): best 92.83 / 92.75 (code 100.0, prose 95.1, list 83.4); old setup 83.81. Greedy output hash unchanged (7cdc4b61..., hash-map prompt at 107-111 tok/s).

The cache limit is a fixed per-process budget (CUDA reports 7202 MiB free); desktop VRAM use did not move it. Each +200 MiB of cache gave ~+1 tok/s.

Run: `python goldi.py --quant q3 --experts 6 --leader trained-q5 --draft 2`

## Part 8: Leader CPU gaps and Leader retrain (2026-12-30 afternoon)

Desktop apps now hold ~480 MiB more VRAM, so a fixed 6000 MiB cache spilled (44 tok/s). The largest cache that fits is about free VRAM - 1800 MiB: goldi.py now sets the cache from nvidia-smi free memory (free - 1900 with a Leader). Runs below use a fixed 5600 MiB cache.

Lever 3, Leader CPU gaps (GOLDI_TIMING=1 prints wall time per server phase). Per step: target ~21.9 ms, Leader draft 1.54, Leader process 0.62, target sampling 0.2. New fast path (GOLDI_EAGLE_DEFER=1, goldi.py default):
- process() only launches the encoder; its output is read in draft(), so target sampling runs while the encoder runs.
- the refresh rows go into the seed pass (no separate refresh pass).
- seed and draft passes are both padded to n_max + 1 rows (removed from KV after the pass). The CUDA graph key is the first node address, so two shapes thrash one graph; one shape keeps it. Leader phase in nsys 3.3 -> 2.5 ms.

Lever 1, Leader retrain (leader/out_v2, `--leader v2-q5`): from the trained Leader, Q3 + Q4 feature files (3566 seqs), 3 steps, lr 2e-4 cosine, 2 epochs, best tau@2 kept; eval on 40 Q3 seqs. tau@2 2.10 -> 2.225, step acc 0.666/0.623 -> 0.712/0.684. 68 min on the 3050. (Lower 5e-5 lr earlier did not move.)

| Run (cache 5600) | tok/s | code / prose / list | accept |
|---|---|---|---|
| base (trained-q5) | 88.68 / 88.67 | 93.3 / 92.0 / 80.8 | 0.540 |
| fast path | 89.07 | 94.0 / 92.1 / 81.1 | 0.537 |
| v2 Leader | 89.42 | 94.7 / 89.9 / 83.6 | 0.552 |
| v2 + fast path | 90.15 / 90.15 | 95.7 / 90.4 / 84.3 | 0.552 |

Greedy hash unchanged with the fast path (7cdc4b61..., Leader drafts identical 345/225).

## Part 9: Leader v3, top-6 data (2026-12-30 overnight)

900 new Trailer answers (prompts 600-1499, 931k tokens) made with the live setup (top-6 experts, v2 Leader; 92.5 tok/s aggregate over the whole run). Features dumped at top-6 (earlier data was top-8). v3 = v2 recipe (3 steps, lr 2e-4, 2 epochs) on q3b + q3 + q4 (4466 seqs), from the first trained Leader. Eval tau@2 on q3b held-out: 2.04 -> 2.076 (v2 recipe on old data gave 2.10 -> 2.225).

| Run (cache 5508) | tok/s | code / prose / list | accept |
|---|---|---|---|
| v2 | 90.09 / 89.89 | 95.1 / 90.6 / 84.6 | 0.552 |
| v3 | 88.52 / 89.79 | 93.1 / 89.0 / 83.5 | 0.537 |

v3 is worse. On the q3b held-out set, the first trained Leader and v2 score the same (tau@2 2.07 / 2.06), so v2's offline gain did not carry to new prompts. More data of this kind does not lift the 1-layer Leader. v2-q5 stays the default.

## Part 10: n-gram drafting next to the Leader (2026-12-30 evening)

`goldi.py --ngram {simple,map-k,map-k4v,mod}` puts an n-gram drafter in front of the Leader (`--spec-type ngram-X,draft-eagle3`); the Leader runs only when the n-gram drafter has no draft. Env `GOLDI_NGRAM_FIX=n` cuts n-gram drafts to exactly n tokens and drops shorter ones.

Greedy output depends on the verify batch size, not on the drafts: plain decoding (no drafts) gives md5 0676c483... and differs from the Leader x2 output (7cdc4b61...) at char 60. Both are greedy outputs of the same weights; near-ties flip with batch-size-dependent rounding. Any drafter that keeps the batch at 3 keeps 7cdc4b61 (checked: ngram-simple n3/n5 and map-k n4 with GOLDI_NGRAM_FIX=2). Free-length n-gram drafts give another hash (8af2f943...).

| Run (cache 4900, map-k n4 m8 min-hits 2) | tok/s | code / prose / list | accept |
|---|---|---|---|
| Leader only | 86.23 / 83.48 | 87.9 / 89.0 / 81.7 | 0.552 |
| + n-gram, fixed 2 | 86.28 / 85.37 | 86.8 / 89.7 / 82.4 | 0.545 |
| + n-gram, free length | 82.07 / 82.46 | 79.0 / 84.7 / 82.5 | 0.519 |

Fixed 2: within noise. Free length: -3% (failed long drafts make larger verify batches). These answers have little verbatim repeat; n-gram pays only when the answer copies the prompt (code edits). Default off.

## Part 11: portable launcher, --tune, draft 1 (2026-12-30 evening)

goldi.py now: `--check`, `--tune`, `--ctx N`, `--kv q8`; defaults = experts 6, v2-q5 Leader, draft from goldi_tuned.json (else 2; later changed to 1); cache = free VRAM - reserve (tuned reserve, plus KV growth from GGUF metadata, plus Leader KV 2 KiB/token); auto --no-pin when RAM < model + 8 GB; Linux paths. New: a quick-start guide, tools/build_llama.sh, tools/get_models.py; tools/build_llama.bat now finds VS (vswhere) and CUDA (CUDA_PATH), CUDA_ARCH env (default native).

--ctx 16384 (cache 3979 auto): 76.27 tok/s, peak VRAM 7683 MiB, no spill.

First --tune on this PC (7179 MiB free): cache 4579/4835/5091/5347 at draft 2 -> 83.7/85.6/88.1/90.5; 5603 spilled (59.8, sweep stopped). Draft at 5347: 1 -> 95.04, 3 -> 82.6. Saved reserve 1960, draft 1.

| Run (cache 5347) | tok/s | code / prose / list | accept |
|---|---|---|---|
| draft 1 | 95.04 / 92.94 / 92.64 | 89-92 / 92-94 / 97-100 | 0.706 |
| draft 2 | 90.49 / 89.22 / 88.87 | 93-95 / 90-92 / 84-85 | 0.552 |

Draft 1 +4% on average (list +15%, code -4%). Step time: draft 1 ~18.4 ms for 1.71 tokens; draft 2 ~23.6 ms for 2.10 tokens: the third token in the verify batch costs ~5 ms (kernel path? to profile). Greedy hash at draft 1 (verify batch 2): 5c3491382edc64a958a01b429f775ccc (1596 chars); hash-map prompt 88.8-89.7 tok/s (draft 2: 89-93).

## 2026-12-31 (afternoon): two ideas from recent papers, both negative

**Per-layer cache budget** (arXiv 2612.47734: give cache first to layers with the most distinct experts).
The GDX cache is not split per layer. Layers with the same tensor type share one pool (UD-Q3_K_XL: 35 q3_K layers, 1759 slots;
13 q4_K layers, 653 slots, at 4800 MiB). Eviction is ClassLRU (use count with a 128-token half-life, 8 frequency classes,
victim = max age / 2^class), run on the GPU in the CUDA graph. Busy layers already hold more slots (34 to 71 per layer).
Trace replay (`LLAMA_MOE_CACHE_TRACE`, Python copy of the cache logic), hit rate at 4800 MiB, bench trace / other prompts:

| Variant | Bench | Other prompts |
|---|---:|---:|
| Today (global ClassLRU) | 92.27 | 90.34 |
| Per-layer quota, equal | 91.98 | 89.90 |
| Per-layer quota by distinct experts | 92.08 | 90.00 |
| Per-layer quota by working set (best) | 92.41 | 90.41 |
| Smallest-union-first (paper) | 68.05 | 67.66 |
| Pure LRU | 92.71 | 90.78 |
| Belady (knows the future, upper bound) | 96.95 | 95.97 |

+100 MiB of cache = about +0.31 to +0.37 hit-rate points. The room left (about 5 points to Belady) is in predicting future use,
not in the split between layers. Pure LRU as a switch (`GOLDI_CACHE_LRU=1`, about 20 lines, not in the patch): +1.3% on unseen
prompts (4 of 4 pairs, 78.63 -> 79.63 tok/s at 4700 MiB), -1.5% token-weighted on the speed bench. Output MD5 identical. Not shipped.

**Cache-only drafter** (arXiv 2611.28550: draft with the experts already in VRAM, no draft model). Dropped after an estimate:
- The Leader uses about 110-180 MiB of VRAM (weights 89.5 MiB, KV 8 MiB). gdx.py reserves 300 MiB for it.
- All top-6 experts are cached in a layer 67-72% of the time, but in all 48 layers for only 2.5-3.9% of tokens (19-24 of 288 picks miss).
- No Leader: 74.38 / 75.50 / 75.53 tok/s at 4700 / 4810 / 5000 MiB. Leader at 4700 MiB: 86.76. The Leader is worth +12.4 tok/s; its VRAM as cache is worth about +1.1.
- A one-token Trailer pass is 13.2 ms; without any PCIe copy time it is still at least 9.4 ms. Verify of 2 tokens is about 18.5 ms.
  One cache-only draft per step: at least 27.9 ms for at most 2 tokens = 72 tok/s or less even at 100% accept, below the Leader and below no drafting.
On this card the fixed GPU work per pass (~10 ms) dominates; misses are a small part, so skipping them saves little.

Correction: the cache is worth about 0.9 tok/s per 100 MiB (tune sweep 4579 -> 5347 MiB: 83.7 -> 90.5), not 1.6 as first written.
