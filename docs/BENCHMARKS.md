# GDX benchmarks

This report gives the measured speed and quality of GDX (Goldilox), and compares them with published numbers.
All measurements are from one PC (Section 2). Numbers for other hardware are predictions from a
performance model. They are marked "prediction" and they are not measured.

Measurements were made from 2026-12-29 to 2026-12-31.

## 1. TL;DR

- **Speed.** Qwen3-30B-A3B runs at about **94 tok/s** for one user on an RTX 3050 8 GB
  (default setup, short context, mean of three runs 93.5, best 95.0). Stock llama.cpp on the same PC
  gives 24 tok/s (static layer split) or 47.5 tok/s (its MoE expert cache).
  With the same Q3 model file (2027-01-01): GDX 97.5 tok/s, stock llama.cpp at its best setting 55.5, Ollama 33.6 (Section 3.2).
- **Sustained speed.** A generation run of 931k tokens averaged 92.5 tok/s. The quality evals
  (about 900 prompts, long answers) averaged 94.0 tok/s.
- **Quality.** On five benchmarks the default setup (Q3 weights, 6 experts) scores within noise of the
  slower setups with 8 experts and Q4 weights. The largest difference is 2.5 points. The standard errors are 1.5 to 3.4 points.
- **Against published numbers.** Our scores are below the Qwen3 report on MMLU-Redux (74.4 vs 84.1)
  and MATH-500 (83.3 vs 89.8). Our protocol is stricter: letter-only answers, a 2048-token cap and greedy decoding (Section 4.3).
  When the model may reason before it answers, MMLU-Redux goes to **84.5** (published 84.1): the gap was the protocol, not the
  Q3 weights or the 6 experts. IFEval (strict prompt) is **82.8** (published 83.7, within one standard error).
- **Limits.** GDX is built for one user. With 2 or more users, aggregate throughput stays at
  56-90 tok/s and the speed for each user drops. It runs one model (Qwen3-30B-A3B), on one NVIDIA GPU with CUDA.

## 2. Test system and protocol

### 2.1 Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA RTX 3050 8 GB (also the display GPU, Windows WDDM driver; about 7.0 GiB free to CUDA) |
| GPU memory bandwidth | 224 GB/s spec, about 198 GB/s measured |
| PCIe | 4.0 x8. Pinned RAM to VRAM copy: 12.2 GB/s at 2.5 MB or larger, 8.4 GB/s at 0.5 MB |
| CPU | Intel i7-11700KF, 8 threads used |
| RAM | 32 GB DDR4 |
| OS | Windows 11 |
| Engine | llama.cpp (base build b13793, CUDA 13.5) with the GDX patches, flash attention on, batch 1 |

### 2.2 Model and default setup ("q3e6")

| Part | Value |
|---|---|
| Model | Qwen3-30B-A3B (MoE: 48 layers, 128 experts per layer, 8 active per token by default) |
| Weights | Unsloth UD-Q3_K_XL GGUF, 13.2 GB |
| Experts per token | 6 (model default is 8) |
| Draft head ("Leader") | EAGLE-3 head, version v2, trained on this model's own outputs. Q5_K_M body, Q4_K output head |
| Drafts per step | 1 (value saved by `gdx tune` on this PC) |
| Expert cache in VRAM | about 5.3 GB (5347 MiB on the tuning day; `gdx.py` sets it from free VRAM) |
| All experts | in pinned host RAM. Cache misses are copied over PCIe |
| Context | 4096 tokens, f16 KV cache |

Other setups in this report:

| Label | Weights | Experts per token | Leader |
|---|---|---|---|
| q3e6 (default) | UD-Q3_K_XL, 13.2 GB | 6 | v2, 1 draft |
| q3e8 | UD-Q3_K_XL, 13.2 GB | 8 | v2, default drafts |
| q4e8 | Q4_K_M, 17.28 GiB | 8 | v2, default drafts |

### 2.3 How speed is measured

- **Speed benchmark** (`gdx bench LABEL`, script `bench/serve_bench.py`): 3 prompts (code, prose, list),
  2 runs each, 512 generated tokens per run, greedy (temperature 0), Qwen3 no-think chat template.
  The result is generated tokens divided by generation time, as reported by the server. Prompt time is not included.
- **Eval speed**: the same server timings, summed over all eval answers with 64 or more generated tokens.
- tok/s is always for generation (decode), batch 1, unless the table says "aggregate".
- Run-to-run drift is a few percent. Desktop applications change the free VRAM, and that changes the cache size.
  Compare numbers inside one table. Numbers from different tables may come from different sessions.

## 3. Speed

### 3.1 Single user, Qwen3-30B-A3B on the RTX 3050 8 GB

| Setup | Cache (MiB) | tok/s | code / prose / list | Draft accept rate |
|---|---:|---:|---|---:|
| **q3e6 default: Q3, 6 experts, Leader, 1 draft** | 5347 | **95.04 / 92.94 / 92.64** (3 runs) | 89-92 / 92-94 / 97-100 | 0.706 |
| Q3, 6 experts, Leader, 2 drafts | 5347 | 90.49 / 89.22 / 88.87 (3 runs) | 93-95 / 90-92 / 84-85 | 0.552 |
| Q3, 6 experts, Leader, 3 drafts | 5347 | 82.6 | - | - |
| Q3, 6 experts, no Leader | 5347 | 79.47 | 73.69 / 80.58 / 84.15 | - |
| Q3, 8 experts, no Leader | 4900 | 67.0 | - | - |
| Q4_K_M, 8 experts, Leader, 1 draft | 5224 (auto) | 39.11 | 30.31 / 40.21 / 46.81 | 0.741 |
| q3e6 default, `--ctx 16384` | 3979 (auto) | 76.27 | - | - |
| q3e6 default, `--ctx 32768` | 2428 (auto) | 58.88 | 48.89 / 54.78 / 72.96 | 0.706 |
| q3e6 default, `--ctx 32768 --kv q8` | 3992 (auto) | 78.36 | 68.19 / 80.91 / 85.99 | 0.689 |
| q3e6 default, released Leader file (GDX-Leader-...-Q5_K_M.gguf) | auto (~5.1 GB) | 89.52 | 84.11 / 89.21 / 95.24 | 0.706 |
| same session, original Leader file (same weights) | auto | 88.15 | 84.11 / 87.45 / 92.90 | 0.706 |

Speed during the quality evals (long answers, all five benchmarks, default Leader settings):

| Setup | tok/s, all evals | GSM8K / MATH-500 / HumanEval | Draft accept rate | Wall time |
|---|---:|---|---:|---:|
| q3e6 | 93.96 | 89.6 / 98.3 / 89.6 | 0.830 | 42.2 min |
| q3e8 | 78.55 | - | 0.831 | 49.6 min |
| q4e8 | 35.02 | - | 0.829 | 96.2 min |

**Why Q4 is slow on 8 GB.** Q4_K_M has 16.7 GB of experts, so a ~5 GB cache holds only about 31% of them (Q3: 44%).
More misses go over PCIe. A cache sweep (Leader, 1 draft) shows no spill, only the hit-rate limit:

| Q4 expert cache (MiB) | tok/s | code / prose / list | Peak VRAM |
|---:|---:|---|---:|
| 4096 | 31.06 | 23.95 / 29.88 / 39.35 | 6859 MiB |
| 4608 | 35.10 | 28.85 / 33.45 / 43.00 | 7315 MiB |
| 5120 | 38.38 | 29.54 / 38.54 / 47.05 | 7772 MiB |
| 5224 (auto), 1 draft | 39.11 | 30.31 / 40.21 / 46.81 | 7819 MiB |
| 5096 (auto), 2 drafts | 35.59 | 30.25 / 38.74 / 37.79 | 7738 MiB |
| 5513 (auto), no Leader | 33.82 | 26.89 / 35.43 / 39.14 | 7856 MiB |

Open lead: older builds gave 45.9 tok/s for Q4 with 8 experts and no Leader when the CPU computed 80% of the misses
(`--moe-cache-cpu-share 0.8`, experts not pinned). That mode is not re-tested with the current build. On 8 GB, use Q3.

The released Leader file has new metadata (name, description) but byte-identical tensors. In the same session it gave
89.52 tok/s against 88.15 for the original file, with the same accept rate (0.706). The two runs were at about 89 instead
of 93-95 because desktop apps held more VRAM that night, so the automatic cache was smaller.

Prebuilt Windows package against a local source build (2026-12-31, same session, one run each, automatic cache).
The prebuilt package was installed in a clean folder with `gdx setup --prebuilt`:

| Server | Built with | Cache (MiB) | tok/s | code / prose / list | Draft accept rate |
|---|---|---:|---:|---|---:|
| Source build (this PC only: sm_86, AVX-512) | local | 5465 | 94.97 | 91.92 / 93.83 / 99.16 | 0.706 |
| Prebuilt package (RTX 20-50, portable CPU code) | `gdx-llama-win-x64-cuda13.zip` | 5556 | 95.68 | 92.99 / 94.38 / 99.66 | 0.706 |

The portable package loses no speed: decode time is spent on the GPU and on PCIe copies, not on CPU code.

Full install from GitHub and Hugging Face in a clean folder (2026-12-31 afternoon, `.\gdx install`, then `.\gdx bench`):
84.27 tok/s (code / prose / list 79.77 / 83.82 / 89.23, accept 0.706). Desktop apps held 1252 MiB of VRAM at that time
(550 MiB in the night run), so the automatic cache was 4863 MiB instead of 5556. The cache sweep in Section 3.4 gives about
0.9 tok/s per 100 MiB, so the smaller cache explains about 6 of the 11 tok/s. The rest is most likely GPU time used by the
same desktop apps (a later A/B saw runs fall to 39-65 tok/s while another program used the GPU). Close browsers and launchers before you run GDX; `gdx serve` prints a tip when other programs hold more than 768 MiB.

Long run: 900 answers (931k generated tokens) made with the live setup (6 experts, v2 Leader) averaged 92.5 tok/s.

Draft accept rate = accepted draft tokens / drafted tokens. It is higher on the evals (0.83) than on the
speed benchmark (0.71). Math and code answers are easier to predict.

### 3.2 Stock llama.cpp and GDX on the same PC

| Engine and setup | Model | tok/s |
|---|---|---:|
| Stock llama.cpp, CPU only | Q4_K_M, 8 experts | 13.5 |
| Stock llama.cpp, best static split (`-ncmoe 34`, 14 expert layers on GPU) | Q4_K_M, 8 experts | 24.1 |
| Stock llama.cpp, MoE expert cache 5184 MiB, tuned | Q4_K_M, 8 experts | 47.5 |
| Stock llama.cpp, MoE expert cache 5184 MiB | UD-Q3_K_XL, 8 experts | 52.7 |
| Stock llama.cpp, MoE expert cache 5184 MiB | UD-Q3_K_XL, 6 experts | 58.6 |
| **GDX default (q3e6)** | UD-Q3_K_XL, 6 experts, Leader | **93-95** |

The stock rows use the release build of llama.cpp b13793. The Q3 and 6-expert stock rows show how much of the gain
comes from the model setup alone (about 47.5 -> 58.6). The rest comes from the GDX engine changes and the Leader.

**Same model file, current releases (2027-01-01).** Script: `bench/compare/compare.py` (see `bench/compare/README.md`).
All engines got the same UD-Q3_K_XL file (13.8 GB), the same 3 prompts in the same no-think chat format,
2 runs per prompt, up to 512 generated tokens, greedy, prompt cache off, one warm-up request. The number is decode tok/s
as reported by each engine. Same session, desktop idle (about 470 MiB of VRAM in use before each run).
Stock engines use the model's default 8 experts per token unless the row says otherwise. We tried several settings for each
engine and show all of them, so the comparison is fair to them.

| Engine and settings | Experts | tok/s | code / prose / list |
|---|---:|---:|---|
| **GDX default** (`gdx bench`, cache 5541 MiB auto, Leader, 1 draft), 3 runs | 6 | **97.5** (96.4 / 96.7 / 99.5) | 93.6-98.8 / 95.2-96.9 / 100.1-102.7 |
| llama.cpp b13793, `-ngl 99 -fa on -cmoe --moe-cache-fit` (its MoE expert cache, sized automatically) | 8 | **55.5** | 49.6 / 57.5 / 59.4 |
| llama.cpp b13793, `-cmoe --moe-cache-mib 5600 -t 8` | 8 | 54.8 | 48.7 / 56.6 / 59.2 |
| llama.cpp b13793, `-cmoe --moe-cache-mib 5184 -t 8` | 8 | 52.5 | 45.8 / 54.7 / 56.9 |
| llama.cpp b13793, `-ngl 99 -fa on --n-cpu-moe 26 -t 12` (best static split) | 8 | 37.6 | 36.0 / 38.0 / 38.7 |
| llama.cpp b13793, `--n-cpu-moe 26`, `-t 6` / `-t 8` / `-t 16` | 8 | 36.2 / 36.6 / 34.8 | - |
| llama.cpp b13793, `--n-cpu-moe 25 / 28 / 30 / 32` (`-t 12` for 25, else `-t 8`) | 8 | 35.8 / 34.6 / 31.1 / 30.9 | - |
| llama.cpp b13793, best flags + public EAGLE-3 head (AngelSlim/Qwen3-a3B_eagle3, BF16) | 8 | 45.1 | 48.8 / 45.3 / 41.2 |
| llama.cpp b13793, best flags, `--override-kv qwen3moe.expert_used_count=int:6` | 6 | 65.8 | 60.4 / 67.3 / 69.7 |
| Ollama 0.40.26, default (GGUF imported with a Modelfile; `ollama ps`: 55% CPU / 45% GPU) | 8 | **33.6** | 33.6 / 33.7 / 33.5 |
| Ollama, `num_thread` 8 | 8 | 33.2 | - |
| Ollama, `num_gpu` 20 / 24 / 28 layers | 8 | 20.2 / 23.4 / 27.4 | - |

Notes:

- The best stock llama.cpp setting was its own MoE expert cache with `--moe-cache-fit`. GDX is 1.76x faster at the model
  default (8 experts against GDX's 6), and 1.48x faster when stock llama.cpp also uses 6 experts.
- The public EAGLE-3 head made stock llama.cpp slower on this PC (45.1 against 55.5). Its VRAM comes out of the expert cache.
  We did not record its accept rate.
- Ollama was used as installed, with its default server settings. We did not change its server environment (for example flash attention).
  It chose a 55% CPU / 45% GPU split. Setting `num_gpu` by hand was slower than its automatic choice.
- Answers stop at the end-of-text token, so the prose and list answers have different lengths per engine
  (code: 512 tokens everywhere; prose 194-266; list 103-116). The code prompt gives the cleanest like-for-like number.
- Single runs (2 requests per prompt) except GDX. Run-to-run drift is a few percent.

### 3.3 Improvement ladder (short)

Each step was measured against the step before it. Steps come from different sessions and cache sizes.
The full ladder with explanations is in [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

| Step | tok/s |
|---|---:|
| Stock llama.cpp, static split, Q4_K_M | 24.1 |
| Stock llama.cpp MoE expert cache, tuned | 47.5 |
| Q3 weights (same-day Q4 reference: 45.9) | 52.7 |
| 6 experts per token instead of 8 | 58.6 |
| Leader trained on this model, 2 drafts | 65.5 |
| Experts in pinned RAM, cache lookup inside the GPU graph (no GPU-CPU round trips) | 74.1 |
| One-warp MoE matrix-vector kernel | 77.05 |
| Expert block order for L2 reuse (same-session A/B: 72.36 -> 78.01) | 78.01 |
| Split copy order (up/gate first), Leader output head in Q4_K | 83.35 |
| Leader Q5_K_M, no server queue hand-off, expert cache 4900 -> 6000 MiB | 92.83 |
| Leader v2 + Leader fast path (cache fixed at 5600 MiB after desktop VRAM use grew; same-session base 88.68) | 90.15 |
| 1 draft per step instead of 2 (cache 5347 MiB; same-session 2 drafts: 90.49) | 95.04 |

### 3.4 Expert cache size and context size

The expert cache uses the VRAM that is free after weights, KV cache and buffers. A larger cache gives more hits and more speed.
If the cache is too large, the Windows driver moves memory to system RAM and the speed drops by about one third.

`gdx tune` sweep on this PC (Q3, 6 experts, 2 drafts, current build):

| Cache (MiB) | 4579 | 4835 | 5091 | 5347 | 5603 |
|---|---:|---:|---:|---:|---:|
| tok/s | 83.7 | 85.6 | 88.1 | 90.5 | 59.8 (spill, sweep stopped) |

Each +256 MiB of cache gave about +2 to +2.5 tok/s (about 0.9 tok/s per 100 MiB).

The KV cache takes its VRAM from the expert cache:

| Context (`--ctx`) | Cache (MiB) | tok/s | Peak VRAM |
|---|---:|---:|---:|
| Context (`--ctx`), KV type | Cache (MiB) | tok/s | code / prose / list | Peak VRAM |
|---|---:|---:|---|---:|
| 4096 (default), f16 | 5347 | 93-95 | 89-92 / 92-94 / 97-100 | - |
| 16384, f16 | 3979 (auto) | 76.27 | - | 7683 MiB, no spill |
| 32768, f16 | 2428 (auto) | 58.88 | 48.89 / 54.78 / 72.96 | 7781 MiB |
| 32768, q8 | 3992 (auto) | **78.36** | 68.19 / 80.91 / 85.99 | 7780 MiB |

These runs use the short benchmark prompts: they show what a larger `--ctx` costs in VRAM, not the speed with a full context
(a filled context is much slower, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md#speed)).

For long contexts use `--kv q8`: at 32k it is 33% faster than f16 KV (78.36 vs 58.88 tok/s), because the
smaller KV cache leaves 1.5 GB more for experts. At short context q8 KV does not help: 90.4 tok/s at a 6300 MiB
cache with q8 KV against 92.6 tok/s at 6000 MiB with f16 KV (older build, 2 drafts).
These runs use short prompts, so the context is mostly empty. With a full context, attention reads the whole KV
cache for every token, which costs more. That case is not measured.

### 3.5 Multiple users

Setup: `bench/multiuser.py`, one server with 8 slots (`-np 8`), `--ctx 8192` shared by the slots,
300 tokens per request (`ignore_eos`), greedy, all requests start at the same time.
Aggregate = all tokens / wall time. Per user = mean speed each request sees.

| Users at once | Leader on: aggregate tok/s | Leader on: per user | No Leader: aggregate tok/s | No Leader: per user |
|---:|---:|---:|---:|---:|
| 1 | 77.2 | 83.6 | 55.1 | 58.5 |
| 2 | 90.2 | 50.1 | 56.1 | 34.3 |
| 4 | 86.7 | 24.1 | 64.6 | 19.3 |
| 8 | 61.9 | 8.3 | 62.7 | 9.0 |

Notes:

- The 1-user rows are lower than the single-user benchmark (about 94 with the Leader, 79.5 without).
  The 8 slots and the 8192-token context take VRAM from the expert cache.
- Aggregate throughput does not grow with more users. Each extra user routes to different experts,
  so more experts miss the cache and must be copied over PCIe.
- With the Leader, 2 users give the highest aggregate (90.2). At 8 users the Leader gives no gain.
- GDX is built for one user. For many users, use a GPU that holds the whole model.

### 3.6 Learned eviction (on by default, `--no-evict` turns it off)

A small open model, the evictor, tells the expert cache which experts the next steps will use; the cache evicts those last.
Same build, with and without the evictor, 5 interleaved reps, md5 identical in every run ([learned-eviction.md](learned-eviction.md)):

| cache | prompts | without (`--no-evict`) | with |
|---|---|---|---|
| 5000 MiB | bench | 91.75 | **96.00** (+4.6%) |
| 5000 MiB | unseen | 89.48 | **92.72** (+3.6%) |
| 4700 MiB | thinking mode, 1024 tokens | 86.56 | **88.73** (+2.5%) |

With several slots (`-np 2`) it is slower (68.1 -> 59.1 tok/s total), so GDX turns it off there.

## 4. Quality

### 4.1 Our three setups

Protocol (`gdx eval`, script `bench/evals/run_evals.py`):

- Greedy decoding (temperature 0), Qwen3 no-think chat template, raw `/completion` requests, one at a time.
- Fixed random samples, seed 1234: MMLU-Redux 2.0 399 questions (7 per subject, only questions marked "ok"),
  ARC-Challenge 250, GSM8K 200, MATH-500 120, HumanEval 164 (all).
- Token limits: MMLU-Redux 32, ARC-C 32, GSM8K 768, MATH-500 2048, HumanEval 1024.
- MMLU-Redux and ARC-C: the prompt asks for the letter only. The first option letter in the answer is graded.
- GSM8K: step by step, then "The answer is <number>". MATH-500: step by step, answer in `\boxed{}`,
  normalized string or numeric match. HumanEval: pass@1, the test runs in a separate Python process (15 s limit).

Score in percent, with binomial standard error SE = sqrt(p(1-p)/n):

| Benchmark (n) | q3e6 (default) | q3e8 | q4e8 |
|---|---:|---:|---:|
| MMLU-Redux, letter only (399) | 74.4 +- 2.2 | 75.4 +- 2.2 | 74.9 +- 2.2 |
| ARC-Challenge (250) | 90.8 +- 1.8 | 91.6 +- 1.8 | 90.4 +- 1.9 |
| GSM8K (200) | 94.5 +- 1.6 | 95.0 +- 1.5 | 95.5 +- 1.5 |
| MATH-500, 2048-token cap (120) | 83.3 +- 3.4 | 84.2 +- 3.3 | 83.3 +- 3.4 |
| HumanEval pass@1 (164) | 90.2 +- 2.3 | 90.2 +- 2.3 | 92.7 +- 2.0 |
| IFEval, strict prompt (541) | 82.8 +- 1.6 | not run | 84.7 +- 1.5 |
| MMLU-Redux, reasoning first, 1024-token cap (399) | 84.5 +- 1.8 | not run | 82.5 +- 1.9 |
| Generation tok/s, first five benchmarks | 93.96 | 78.55 | 35.02 |
| Generation tok/s, all seven benchmarks | 92.48 | - | 38.51 |

All differences between the three setups are within noise. The SE of a difference between two columns is about
1.4 x the SE of one column (2.1 to 4.8 points). The largest difference is 2.5 points (HumanEval, q4e8 vs q3e6).

The three setups answer the same questions, so a paired count is a stricter check. Questions that only one setup got right:

| Benchmark | q3e6 only / q4e8 only | q3e6 only / q3e8 only |
|---|---:|---:|
| MMLU-Redux | 18 / 20 | 12 / 16 |
| ARC-C | 5 / 4 | 3 / 5 |
| GSM8K | 2 / 4 | 2 / 3 |
| MATH-500 | 6 / 6 | 5 / 6 |
| HumanEval | 4 / 8 | 4 / 4 |

No pair is statistically significant. Small losses of 1-2 points cannot be ruled out with these sample sizes.

Answers that hit the token cap: MATH-500 10 of 120 (q3e6), 11 (q3e8), 9 (q4e8); MMLU-Redux 6, 3, 6 of 399;
GSM8K 0, 1, 0. A capped answer usually counts as wrong.

### 4.2 Divergence from the Q4_K_M, 8-expert model

Measured with `llama-perplexity` KL divergence on 24 x 512 tokens of held-out UltraChat answers.
The reference is Q4_K_M with 8 experts (not BF16; we did not run BF16).

| Variant | Mean KLD | 99th pct KLD | Same top token | Perplexity |
|---|---:|---:|---:|---:|
| Q4_K_M, 8 experts (reference) | 0 | 0 | 100% | 3.903 |
| UD-Q3_K_XL, 8 experts | 0.055 | 0.47 | 90.9% | 3.841 |
| Q4_K_M, 6 experts | 0.032 | 0.29 | 92.5% | 3.966 |
| **UD-Q3_K_XL, 6 experts (default)** | **0.073** | **0.59** | **89.6%** | **3.893** |

The default setup picks the same next token as the reference 89.6% of the time. Its perplexity is not higher.
For scale, published KLD values for a dense model (Gemma-3-27B dynamic quants) are Q4_K_XL 0.024 and Q3_K_XL 0.081.

The Leader does not change which tokens are accepted: every token is checked by the full model.
But greedy output depends slightly on the verify batch size. Near-ties can flip with batch-size-dependent rounding.
Plain decoding and decoding with the Leader gave two different greedy answers to the same prompt (first difference at character 60).
Both are valid greedy outputs of the same weights.

### 4.3 Compared with published Qwen3-30B-A3B numbers

Published numbers are from the Qwen3 Technical Report (arXiv 2505.09388), Table 16, non-thinking mode.
Their protocol: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, up to 32,768 output tokens, full model weights, 8 experts.

| Benchmark | Published (non-thinking) | Ours, q3e6 | Ours, q4e8 | Protocol gap |
|---|---:|---:|---:|---|
| MMLU-Redux | 84.1 | 74.4 (letter only); **84.5** (reasoning first) | 74.9 (letter only); 82.5 (reasoning first) | Letter only: 32-token cap, the model cannot reason before it answers. Reasoning first: 1024-token cap, greedy. Same 399 questions |
| MATH-500 | 89.8 | 83.3 (120 of 500) | 83.3 | Our cap is 2048 tokens, theirs 32,768. 9-11 of our 120 answers hit the cap. We use a 120-question sample |
| IFEval, strict prompt | 83.7 | 82.8 +- 1.6 | 84.7 +- 1.5 | Same metric (prompt-level strict, official checker), all 541 prompts. Greedy vs sampled, 1280-token cap |
| GPQA-Diamond | 54.8 | not run | not run | Gated dataset |
| LiveCodeBench v5 | 29.8 | not run | not run | - |

Do not read the MMLU-Redux and MATH-500 gaps as quantization loss. Our Q4_K_M, 8-expert run has the same gap.
The gap comes from the protocol. With reasoning allowed, the default setup scores 84.5 on MMLU-Redux, 0.4 points above the
published full-weight, 8-expert number. On IFEval both our setups are within about one standard error of the published 83.7.
No official post-trained Qwen3-30B-A3B numbers exist for GSM8K, HumanEval or ARC-C.

### 4.4 Compared with 8B-12B models (official numbers)

These numbers are from each model's own report or model card, or from the Qwen3 report (Table 18) where that is the only source.
Protocols differ, so treat this table as a rough guide only.

| Benchmark | Ours, q3e6 | Qwen3-8B non-thinking | Qwen2.5-7B-Instruct | Llama-3.1-8B-Instruct | Gemma-3-12B-IT |
|---|---:|---:|---:|---:|---:|
| HumanEval pass@1 | 90.2 | - | 84.8 | 72.6 | 85.4 |
| GSM8K | 94.5 | - | 91.6 | 84.5 (8-shot CoT) | 94.4 (0-shot CoT) |
| ARC-Challenge | 90.8 | - | - | 83.4 (0-shot, letter) | - |
| MATH-500 | 83.3 (2048 cap) | 87.4 | 77.6 | 54.8 | 85.6 |
| MMLU-Redux | 84.5 (reasoning first) | 79.5 | 75.4 | 61.7 | 77.8 |
| IFEval, strict prompt | 82.8 | 83.0 | 71.2 | 75.0 | 80.2 |

Sources: Qwen2.5 technical report Table 8 (HumanEval, GSM8K); Meta Llama 3.1 model card (HumanEval, GSM8K, ARC-C);
Gemma 3 technical report Table 18 (HumanEval, GSM8K); Qwen3 technical report Table 18 (all MATH-500, MMLU-Redux
and IFEval values in this table). The full list with protocols is in `bench/evals/public_scores.md`.

Protocol notes:

- Closest match: ARC-C. Meta also uses 0-shot with the answer letter generated.
- HumanEval and GSM8K: all are 0-shot or few-shot pass@1 / accuracy, but prompts and harnesses differ.
  The same model can move by 10-28 points between harnesses (for example, Gemma-2-9B HumanEval 40.2 in Google's report and 68.9 in Qwen's).
- MATH-500, MMLU-Redux and IFEval for the 8B-12B models use the Qwen3 protocol (sampled, long output, reasoning allowed).
  Our MMLU-Redux is letter only and our MATH-500 has a 2048-token cap. Both make our numbers lower than a same-protocol run would be.
- IFEval: use prompt-level strict only. Meta's 80.4 for Llama-3.1-8B is an average of four IFEval metrics and is not comparable.

## 5. What other hardware can expect

**Everything in this section is a prediction (+-15%). It is not measured.**

The predictions come from the performance model in `bench/scaling/` (method in `bench/scaling/SCALING.md`).
The model computes the bytes read per step, VRAM bandwidth, PCIe misses and fixed per-step costs.
It was fitted on 12 runs on our RTX 3050: RMS error 0.15%, max 0.26%. Against published numbers from other hardware
it was +11% and -12%. One new prediction was checked after the fit: 6 experts, no Leader, cache 5347 MiB was predicted at
about 79 tok/s and measured at 79.47 tok/s.

### 5.1 Qwen3-30B-A3B on other NVIDIA cards (prediction)

Default setup (UD-Q3_K_XL, 6 experts, Leader, 1 draft). Expert cache = VRAM - 1.6 GB reserve - non-expert weights - KV - Leader.
These rows were computed with `bench/scaling/model.py` (function `step_ms`, fitted parameters) for this report.
They are not in the tables of SCALING.md.

| GPU | VRAM | Share of experts in VRAM | tok/s, short context (prediction) | tok/s, 4096 tokens in context (prediction) |
|---|---:|---:|---:|---:|
| RTX 3050 | 8 GB | 42% | 92 (measured: 93.5 mean) | 80 |
| RTX 3060 | 12 GB | 74% | 145 | 129 |
| RTX 4060 Ti | 16 GB | 100% | 125 | 110 |
| RTX 5060 Ti | 16 GB | 100% | 167 | 149 |
| RTX 3090 | 24 GB | 100% | 245 | 226 |
| RTX 4090 | 24 GB | 100% | 253 | 234 |
| RTX 5090 | 32 GB | 100% | 308 | 292 |

Read with care:

- On 16 GB and larger cards the whole Q3 model fits in VRAM. The expert cache is then not used, and the gain over
  stock llama.cpp comes only from 6 experts and the Leader.
- The fixed per-step costs (launches, small kernels) were measured on the 3050. On fast cards they are a large part
  of each step, so the error can be larger than 15%. On a 5090 the model predicts that the Leader gives no gain.
- "4096 tokens in context" means a filled context. The KV cache is read at every step. This is not measured on any card.
- Host assumptions: PCIe 4.0 x16 (3060, 3090, 4090), 4.0 x8 (4060 Ti), 5.0 x8 (5060 Ti), 5.0 x16 (5090); enough RAM to pin all experts.

### 5.2 Larger MoE models that reach 100+ tok/s on one consumer GPU (prediction)

From `bench/scaling/SCALING.md` and `summary.md`, base case, 4k context, one GPU, the design as built today.
pess / base / opt = flatter cache hit curve / measured Leader quality / MTP-class draft head.

| Model (quant, file size) | GPU + host RAM | tok/s base (prediction) | pess / opt | Quality risk (SCALING.md) |
|---|---|---:|---|---|
| Qwen3-Next-80B-A3B (UD-Q4_K_XL, 46 GB) | RTX 3090 24 GB + 64 GB | 141 | 121 / 158 | Low |
| Qwen3-Next-80B-A3B (UD-Q4_K_XL, 46 GB) | RTX 5090 32 GB + 64 GB | 226 | - | Low |
| Qwen3-Next-80B-A3B (UD-Q3_K_XL, 36 GB) | RTX 3090 24 GB + 64 GB | 165 | - | Low-moderate |
| gpt-oss-120b (MXFP4 native, 65 GB) | RTX 5090 32 GB + 96 GB | 172 | 145 / 187 | None (native format) |
| gpt-oss-120b (MXFP4 native, 65 GB) | RTX 3090 24 GB + 96 GB | about 90 | - | None |
| Qwen3.5-122B-A10B (UD-Q4_K_XL, 77 GB) | RTX 5090 32 GB + 96 GB | 127 | 98 / 137 | Low |
| Qwen3.5-122B-A10B (UD-Q3_K_XL, 57 GB) | RTX 5090 32 GB + 96 GB | 167 | - | Low-moderate |
| Qwen3.5-122B-A10B (UD-Q2_K_XL, 42 GB) | RTX 3090 24 GB + 64 GB | 117 | - | Moderate |
| GLM-4.5-Air (UD-Q3_K_XL, 55 GB) | RTX 5090 32 GB + 96 GB | 117 | - | Low-moderate |
| GLM-4.5-Air (UD-Q4_K_XL, 68 GB) | RTX 5090 32 GB + 96 GB | 93 (below 100) | - | Low |
| MiniMax-M2 (UD-Q2_K_XL, 86 GB) | RTX 5090 32 GB + 128 GB | 104 | - | Moderate |
| DeepSeek-V4-Flash (UD-Q2_K_XL, 97 GB) | RTX 5090 32 GB + 128 GB | 110 | - | Moderate |

Important:

- **gdx.py runs only Qwen3-30B-A3B today.** The other models need llama.cpp support for their architecture
  and a trained draft head of similar quality. The Leader exists only for Qwen3-30B-A3B. These rows are design targets.
- The model says a 37B-active model (DeepSeek-V3/R1, Kimi K2 at Q4) cannot reach 100 tok/s on any single card.
  The bytes read per token are too high for one card's bandwidth. See SCALING.md Section 3.
- The RTX 4090 is not the cheapest 100+ tok/s card for any model in the study, so it has no row here.

## 6. How to reproduce

Run all commands from the repository root. Close other GPU programs first: free VRAM sets the cache size.
On Linux and macOS type `./gdx`, on Windows `gdx`, or `python gdx.py` on any OS.

```sh
# check GPU, RAM, disk and model files
gdx check

# find the best cache size and draft count for this PC (saves gdx_tuned.json)
gdx tune

# speed benchmark: 3 prompts x 2 runs, 512 tokens each
gdx bench mylabel                       # default setup
gdx bench mylabel-noleader --leader none
gdx bench mylabel-d2 --draft 2
gdx bench mylabel-ctx16k --ctx 16384
gdx bench mylabel-q4 --quant q4 --experts 8

# quality evals (fixed samples, greedy)
gdx eval fetch
gdx eval run q3e6 -- --quant q3 --experts 6
gdx eval run q3e8 -- --quant q3 --experts 8
gdx eval run q4e8 -- --quant q4 --experts 8
gdx eval report

# optional: IFEval (541 prompts) and reasoning-first MMLU-Redux, about 65 min more on q3e6
GOLDI_EVAL_IFEVAL=1 gdx eval run q3e6 -- --quant q3 --experts 6

# multiple users: one server with 8 slots, 1/2/4/8 requests at once, Leader on and off
python bench/multiuser.py --tokens 300 --ctx 8192

# performance model (CPU only): regenerates bench/scaling/results.md, results.json, summary.md
python bench/scaling/model.py
```

Notes:

- The eval runner is resumable. It skips answers that are already in `bench/evals/results/LABEL.jsonl`.
  Set `GOLDI_EVAL_LIMIT=N` for a quick test with N items per benchmark.
- IFEval needs `bench/evals/data/ifeval.json` and the official Google checker in `bench/evals/ifeval/`.
  `fetch` does not download them.
- On Windows use `set GOLDI_EVAL_IFEVAL=1` (cmd) or `$env:GOLDI_EVAL_IFEVAL="1"` (PowerShell).
- Expect different absolute numbers on other PCs. Compare setups on the same PC, in the same session.

## 7. Limits and open questions

- **One PC.** All measurements come from one RTX 3050 8 GB system. Other numbers are predictions.
- **Q4 speed.** Q4_K_M with 8 experts gives 31-39 tok/s on 8 GB: only ~31% of its experts fit (sweep in Section 3.1, no spill).
  An older mode where the CPU computes 80% of the misses gave 45.9 tok/s without a Leader; it is not re-tested with this build.
- **IFEval and reasoning-first MMLU-Redux** ran for q3e6 and q4e8 only, not for q3e8.
- **Sample sizes.** 120-399 questions per benchmark. Differences smaller than about 3-5 points cannot be resolved.
  The MMLU-Redux sample uses 7 questions per subject.
- **No BF16 baseline.** KLD and the eval comparison use Q4_K_M as the reference. We did not run the full-precision model.
- **6 experts is not the trained setting.** Qwen3-30B-A3B was trained with 8 experts. Published work reports that
  cutting experts can hurt more on some tasks (for example low-resource languages) than on the benchmarks here.
  Use `--experts 8` if this matters to you (about 16% slower on our evals: 78.55 vs 93.96 tok/s).
- **Greedy output depends on the draft setup.** Results are deterministic for one setup, but the Leader, the draft count
  and the verify batch size can change near-tie tokens (Section 4.2).
- **No-think mode only.** All speed and quality runs use the no-think chat template. Thinking mode was measured only on
  old builds.
- **Prompt processing (prefill) is not benchmarked** for GDX. Long prompts take longer than the tok/s numbers suggest.
- **Multi-user.** The design is for one user. With 4 or more users each request gets 8-24 tok/s, and aggregate
  throughput does not grow. For many users, use a GPU that holds the whole model.
- **Context.** Longer context takes VRAM from the expert cache: 76.27 tok/s at 16k, 58.88 at 32k (f16 KV), 78.36 at 32k with `--kv q8`. Speed with a filled long context is not measured.
- **Windows driver.** On Windows the driver moves memory to system RAM when VRAM is over-committed. The speed then drops by about one third.
  `gdx.py` sets the cache from free VRAM; run `gdx tune` again if your desktop VRAM use changes.
- **Other models.** The Leader and the tuning exist only for Qwen3-30B-A3B. Section 5.2 rows are design targets, not features.
