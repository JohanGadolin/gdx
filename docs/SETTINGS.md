# GDX settings

This page lists every GDX (Goldilox) launcher flag (`gdx.py`) and the environment switches that matter.
It gives the default, the effect on speed, VRAM and quality, and the measured numbers.

All numbers come from one machine: RTX 3050 8 GB (Windows 11, WDDM, display GPU), PCIe 4.0 x8,
i7-11700KF, 32 GB DDR4-2400. Speed is generation speed in tok/s, batch 1, greedy,
from `bench/serve_bench.py` (3 prompts x 2 runs, 512 tokens each) unless the table says otherwise.
Run-to-run drift is a few percent. Compare A/B pairs from the same session only.
The full history is in [RESEARCH_LOG.md](RESEARCH_LOG.md).

## Quick choices

| Goal | Command |
|---|---|
| Check that this machine can run GDX | `gdx check` |
| Find the best cache size and draft count for this GPU (10-15 min) | `gdx tune` |
| Serve the fastest setup | `gdx serve` |
| Serve and open the web chat | `gdx chat` |
| More context | `gdx serve --ctx 16384` |
| Long context | `gdx serve --ctx 32768` (q8 KV is picked by itself; 83 tok/s empty, 38 tok/s with 28k tokens in the context) |
| Best quality (slower) | `gdx serve --quant q4 --experts 8` |
| Print the llama-server command, do not start it | `gdx serve --dry-run` |

On Linux and macOS type `./gdx`, on Windows `gdx` (in the repo folder), or `python gdx.py` on any OS.
After `pip install -e .`, `gdx` works in any folder.

## Flags

`gdx serve`, `gdx chat`, `gdx bench` and `gdx tune` take these flags. Plain `gdx [flags]` is the same as `gdx serve [flags]`.
`gdx.py` reads all flags at start-up. The model files do not change.
Flags that `gdx.py` does not know go to `llama-server` unchanged (for example `gdx serve -np 8`).

| Flag | Default | What it does |
|---|---|---|
| `--quant {q3,q4}` | `q3` | Selects the Trailer (main model) file. |
| `--experts N` | `6` | Experts per token, 1-8. The model default is 8. |
| `--leader NAME` | `v2-q5` if its file exists, else `none` | Selects the draft head (the Leader). |
| `--draft N` | tuned value, else `1` | Draft tokens per step when a Leader is used. |
| `--ctx N` | `4096` | Context size in tokens. |
| `--kv {auto,f16,q8}` | `auto` | Type of the KV cache: f16 up to `--ctx 16384`, q8 above. |
| `--cache-mib N` | automatic | VRAM for the expert cache, in MiB. |
| `--cpu-share F` | `0.0` | Share of cache misses that the CPU computes. |
| `--no-pin` | off (automatic when RAM is tight) | Keeps the experts in mmap memory, not in pinned RAM. |
| `--ngram TYPE` | `none` | Adds an n-gram drafter in front of the Leader. |
| `--threads N` | min(8, CPU count) | CPU threads for llama-server. |
| `--port N` | `8089` | HTTP port. The OpenAI API is under `/v1`. |
| `--think` | off | With `gdx bench`: uses Qwen3 thinking mode. |
| `--no-evict` | (eviction on) | Turns learned eviction off. Learned eviction: a small open model picks which cached experts to keep. On by default when the Leader is on. See [learned-eviction.md](learned-eviction.md). |
| `--dry-run` | off | Prints the command and stops. |

The commands that were flags before:

| Command | What it does |
|---|---|
| `gdx check` | Checks GPU, RAM, disk and files, then stops. |
| `gdx tune` | Measures cache sizes and draft counts. Saves `gdx_tuned.json`. |
| `gdx bench LABEL` | Runs `bench/serve_bench.py` with the current flags instead of serving. |

### --quant

| Value | File | Expert size | Notes |
|---|---|---|---|
| `q3` | `Qwen3-30B-A3B-UD-Q3_K_XL.gguf` (unsloth), ~13.8 GB | 2.08 MB | Default. `tools/get_models.py` downloads it. |
| `q4` | `Qwen3-30B-A3B-Q4_K_M.gguf`, ~17.3 GiB | 2.86 MB | Not downloaded by the script. Put it in `models/` yourself. |

Smaller experts mean more experts in the same cache and fewer bytes on PCIe per miss.
At the same cache (5184 MiB), the Q3 hit rate was 84.8% and the Q4 hit rate was 74%.

| Setup (cache 5184 MiB, early build, no Leader) | tok/s |
|---|---:|
| Q4_K_M, 8 experts | 45.9 |
| UD-Q3_K_XL, 8 experts | 52.7 |
| Q4_K_M, 6 experts | 50.1 |
| UD-Q3_K_XL, 6 experts | 58.6 |

Quality against Q4_K_M with 8 experts (llama-perplexity KLD, 24 x 512 tokens of held-out UltraChat answers):

| Variant | Mean KLD | Same top token | PPL (Q4_K_M = 3.903) |
|---|---:|---:|---:|
| UD-Q3_K_XL, 8 experts | 0.055 | 90.9% | 3.841 |
| Q4_K_M, 6 experts | 0.032 | 92.5% | 3.966 |
| UD-Q3_K_XL, 6 experts (default) | 0.073 | 89.6% | 3.893 |

Task accuracy from `bench/evals/run_evals.py` (greedy, non-thinking; files in `bench/evals/results/`):

| Setup | MMLU-Redux (399) | ARC-C (250) | GSM8K (200) | MATH-500 (120) | HumanEval (164) |
|---|---:|---:|---:|---:|---:|
| Q3, 6 experts (default) | 74.4 | 90.8 | 94.5 | 83.3 | 90.2 |
| Q3, 8 experts | 75.4 | 91.6 | 95.0 | 84.2 | 90.2 |
| Q4, 8 experts | 74.9 | 90.4 | 95.5 | 83.3 | 92.7 |

The differences are about 1 point or less, except HumanEval for Q4 (+2.5).
These sample sizes cannot separate differences of 1 point.

### --experts

The router of each layer picks the top N experts of 128. `gdx.py` passes
`--override-kv qwen3moe.expert_used_count=int:N` when N is not 8.
Fewer experts read fewer bytes and need fewer cache slots. Quality goes down a little (tables above).

| Setup | tok/s |
|---|---:|
| Q3, 8 experts, no Leader, cache 5184 | 52.7 |
| Q3, 6 experts, no Leader, cache 5184 | 58.6 |

Values below 6 were not measured. Expect a larger quality loss.

### --leader

The Leader is a 1-layer EAGLE-3 draft head. It proposes tokens; the Trailer checks them.
The output is the same greedy output of the Trailer (see "Determinism" in [HOW_IT_WORKS.md](HOW_IT_WORKS.md)).

| Name | File | Notes |
|---|---|---|
| `v2-q5` | `GDX-Leader-Qwen3-30B-A3B-Q5_K_M.gguf` (~0.1 GB) | Default. Trained on this Trailer. Q5_K_M, output head Q4_K. |
| `none` | - | No drafting. |

The research log (docs/RESEARCH_LOG.md) also names earlier Leader versions (trained, v3, AngelSlim). They are not distributed.

Each row is one A/B pair from one session (draft 2):

| Change | tok/s before -> after | Accept rate |
|---|---|---|
| Leader head Q8_0 -> Q4_K (cache 4900) | 81.70 -> 83.35 | 0.537 -> 0.535 |
| Leader body Q8_0 -> Q5_K_M (head Q4_K in both) | 83.4 -> 85.1 | 0.54 |
| First trained Leader -> v2 (both Q5_K_M, cache 5600) | 88.68 -> 89.42 | 0.540 -> 0.552 |

| Leader on / off (cache 5347) | tok/s |
|---|---:|
| `v2-q5`, draft 1 | 95.04 |
| `none` | 79.47 (one run, `bench/serve_results.jsonl` of the research tree) |

The Leader uses about 0.3 GB of VRAM (weights + compute buffer). `gdx.py` gives that VRAM
to the expert cache when you use `--leader none`.

### --draft

Draft tokens per step. With draft N, one Trailer pass checks N + 1 tokens.

| Draft (cache 5347, same session) | tok/s | code / prose / list | Accept rate |
|---|---:|---|---:|
| 1 | 95.04 | 91.5 / 94.0 / 99.6 | 0.706 |
| 2 | 90.49 | 94.6 / 91.8 / 85.2 | 0.552 |
| 3 | 82.61 | 91.6 / 84.1 / 72.1 | 0.453 |

Draft 1 is 4% faster on average. Code is about 4% slower with draft 1; lists are about 15% faster.
Step time: draft 1 is ~18.4 ms for 1.71 tokens. Draft 2 is ~23.6 ms for 2.10 tokens.
The third token in the verify batch costs ~5 ms. `gdx tune` measures drafts 1, 2 and 3 and saves the best.

### --ctx

The KV cache grows with the context. It takes VRAM from the expert cache.
For Qwen3-30B-A3B the KV cache is 96 KiB per token with f16 (48 layers x 4 KV heads x 256 values x 2 bytes).

| Context | KV (f16) | KV (q8) |
|---:|---:|---:|
| 4096 | 384 MiB | 204 MiB |
| 16384 | 1536 MiB | 816 MiB |
| 32768 | 3072 MiB | 1632 MiB |

Measured on the RTX 3050 8 GB (automatic cache, Leader, 1 draft, short prompts):

| `--ctx`, `--kv` | Expert cache | tok/s | code / prose / list |
|---|---:|---:|---|
| 4096, f16 (default) | ~5.3 GB | 93-95 | 89-92 / 92-94 / 97-100 |
| 16384, f16 | 3979 MiB | 76.27 | - |
| 32768, f16 | 2428 MiB | 58.88 | 48.89 / 54.78 / 72.96 |
| 32768, q8 | 3992 MiB | 78.36 | 68.19 / 80.91 / 85.99 |

The rows above are short prompts in an empty context. With the context filled, each step reads the whole KV cache, so speed falls.
RTX 3050 8 GB, `--ctx 32768` (q8 KV, patched server), decode speed with the context filled: 65 tok/s at 4k tokens, 47 at 16k, 38 at 28k; first token after 6 s, 27 s and 57 s. `gdx bench --share --long` measures this on your GPU.

The prompt batch (ubatch) is picked by gdx: the largest of 4096/2048/1024 that fits. A long prompt copies the uncached experts once
per batch, so a big batch reads it 2-3x faster. During generation llama.cpp lends that buffer to the expert cache: measured at the
same cache size, batch 4096 and batch 512 decode at the same speed (96.7-97.1 against 95.5-96.6 tok/s). `-ub N` overrides it.

### --kv

| Value | VRAM per token | Effect |
|---|---|---|
| `auto` | - | Default: `f16` up to `--ctx 16384`, `q8` above. |
| `f16` | 96 KiB | |
| `q8` | ~51 KiB | q8_0 keys and values. Greedy output changes slightly. |

At a 4096 context, `q8` frees ~180 MiB. Measured: q8 KV with a 6300 MiB cache gave 90.4 tok/s.
f16 KV with a 6000 MiB cache gave 92.6 tok/s. Use `q8` for long contexts, not for speed.
At 32k context, q8 is much faster: 78.36 against 58.88 tok/s with f16, because it leaves 1.5 GB more for the expert cache.
On RTX 20/30 GPUs the patched server reads q8 KV in place in flash attention (the `fa-tile-q8` part of the patch): with 28k
tokens of context 38-40 tok/s against 27 without it. `GOLDI_FA_TILEQ=0` turns it off. RTX 40 and newer do not use it.

### --cache-mib

This is the most important setting for speed. A larger cache gives more hits and fewer PCIe copies.
Too large, and the Windows (WDDM) driver moves VRAM to system RAM. Then speed drops to about half.

Cache sweep (draft 2, same session, older build):

| Cache (MiB) | 4900 | 5150 | 5400 | 5600 | 5800 | 6000 | 6200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tok/s | 85.4 | 87.5 | 89.4 | 90.5 | 91.7 | 92.6 | 59 (spill) |

First `gdx tune` on the same PC (7179 MiB free, draft 2):

| Cache (MiB) | 4579 | 4835 | 5091 | 5347 | 5603 |
|---|---:|---:|---:|---:|---:|
| tok/s | 83.7 | 85.6 | 88.1 | 90.5 | 59.8 (spill) |

Each +200 MiB of cache gave about +1 tok/s. The spill point is sharp.
The free VRAM changes when desktop programs use VRAM. A fixed 6000 MiB cache spilled
(44 tok/s) on a day when desktop programs held ~480 MiB more. For this reason the default is automatic.
Leave `--cache-mib` empty unless you test.

On Linux without a desktop on the GPU, the driver does not spill this way. A too-large cache is
expected to fail at start-up instead (not measured).

### --cpu-share

The share of cache misses that the CPU computes from RAM, instead of a copy over PCIe.
With pinned experts the GPU copies at the full bus speed. Then 0 is best.

| Setup (Q3, 8 experts, no Leader) | tok/s |
|---|---:|
| mmap experts, share 0.8 (old best) | 52.7 |
| pinned experts, share 0 | 56.6 |

With mmap experts (`--no-pin`), a share between 0.6 and 0.95 changed speed by less than 4% in simulation.

### --no-pin

By default `gdx.py` passes `-lm none`. llama.cpp then loads the experts into pinned RAM.
With pinned experts the cache lookup and the copies run inside the CUDA graph.
With `--no-pin` the experts stay mmap'd. The lookup then runs on the host:
~76 GPU-to-CPU round trips per token, and the GPU is idle ~45% of a pass.

| Setup | tok/s |
|---|---:|
| Q3, 8 experts, mmap | 52.7 |
| Q3, 8 experts, pinned, share 0 | 56.6 |
| Q3, 6 experts, Leader x2, pinned (release build) | 74.1 |

`gdx.py` turns on `--no-pin` by itself when total RAM is less than the model size + 8 GB.
For the Q3 Trailer (about 12.9 GiB) that is about 21 GiB of RAM.

### --ngram

`--ngram {simple,map-k,map-k4v,mod}` puts an n-gram drafter in front of the Leader
(`--spec-type ngram-X,draft-eagle3`). The Leader runs only when the n-gram drafter has no draft.
The n-gram drafter copies text that repeats in the context.

| Run (cache 4900, map-k) | tok/s (2 runs) | Accept rate |
|---|---|---:|
| Leader only | 86.23 / 83.48 | 0.552 |
| + n-gram, fixed length 2 (`GOLDI_NGRAM_FIX=2`) | 86.28 / 85.37 | 0.545 |
| + n-gram, free length | 82.07 / 82.46 | 0.519 |

Fixed length 2: no clear gain. Free length: 3% slower, because failed long drafts make larger verify batches.
Use it only when answers copy the prompt (for example code edits). Default: off.

### gdx check

Prints GPU, RAM, disk, OS, server binary, model files, model sizes and the cache size it would use.

| Test | Result |
|---|---|
| No NVIDIA GPU (`nvidia-smi` missing) | FAIL |
| VRAM below 4 GB | FAIL |
| VRAM below 6 GB | WARN: small cache, low speed |
| RAM below model size + 4 GB | FAIL |
| RAM below model size + 8 GB | WARN: `--no-pin` will be used |
| `llama-server` or model file missing | FAIL |

### gdx tune

`gdx tune` runs `bench/serve_bench.py` many times (one run is 1-2 minutes). Close other GPU programs first.

1. It reads the free VRAM. It starts the cache at `min(free - 2600, free - 1200, all experts)` MiB, at least 1024.
2. It runs draft 2 and raises the cache in 256 MiB steps.
3. It stops at the first failure, at a drop below 85% of the best run (spill), or at `free - 1200`.
4. If the first size fails, it goes down in 512 MiB steps.
5. At the best cache it runs draft 1 and draft 3.
6. It saves `gdx_tuned.json`: `reserve_mib = free - best_cache + 128`, the best draft and all runs.

`gdx.py` uses `gdx_tuned.json` only when the GPU name matches.
On the test PC the first tune gave reserve 1960 MiB and draft 1 (95.04 tok/s).

### gdx bench, --think, --dry-run

`gdx bench LABEL` starts the server with the current flags, runs the 3 bench prompts twice,
appends a JSON line to `bench/serve_results.jsonl` and prints the summary.
The server log goes to `bench/server_LABEL.log`. `--think` uses Qwen3 thinking mode in the bench.
`--dry-run` prints the command and does not start anything.

## Automatic cache size

When `--cache-mib` is not given, `gdx.py` computes the cache at start-up:

```
reserve  = reserve_mib from gdx_tuned.json, else 1900 MiB
reserve -= 300                                  (only with --leader none: no Leader weights and buffer)
reserve += KV(ctx, kv) - KV(4096, f16)          (KV growth; per-token size read from the GGUF)
reserve += 2048 bytes x (ctx - 4096)            (only with a Leader: its 1-layer KV cache)
cache    = free VRAM (nvidia-smi) - reserve
cache    = between 1024 MiB and the size of all experts
```

The 1900 MiB reserve is the VRAM that is not expert cache: non-expert weights, KV at 4096,
compute buffers, the Leader and the CUDA context. It was measured on the RTX 3050 (Windows) at `-c 4096`, f16 KV.

Example: `--ctx 16384` adds 1152 MiB of KV and 24 MiB of Leader KV to the reserve.
With the default reserve of 1900 MiB that is 3076 MiB. The measured run got a 3979 MiB cache
(about 7055 MiB free VRAM at start).

`gdx.py` reads the model metadata with the `gguf` package (or `llama.cpp/gguf-py`) and caches it in
`models/.gdx_meta.json`. Without `gguf` and `numpy` it uses the Qwen3-30B-A3B values.

## Tune on a new GPU

1. Run `gdx check`. Fix every FAIL.
2. Close programs that use the GPU (browsers, games, other models).
3. Run `gdx tune`. Wait 10-15 minutes.
4. Run `gdx serve`. It uses the tuned reserve and draft.
5. If you change `--ctx` or `--kv`, you do not need to tune again: the reserve grows with the KV.
6. If speed is suddenly about half, the cache is too large (spill). Close GPU programs, or give
   `--cache-mib` 256-512 MiB below the automatic value.
7. If you change the GPU, the driver, or the desktop setup, run `gdx tune` again.

Manual tuning: start at `--cache-mib` = free VRAM - 2600. Add 256 MiB per run with
`gdx bench LABEL --cache-mib N`. Stop when the speed drops sharply.
Use 128-256 MiB below the last good value. Then compare `--draft 1` and `--draft 2`.

Cards with more VRAM hold more of the experts. When all experts fit, `gdx check` says "all experts fit"
and there are no PCIe copies. Cards with less than 8 GB hold a smaller share of the experts and are slower.
Only the RTX 3050 8 GB was measured.

## Environment switches

Environment switches keep the GOLDI_ prefix (the patch reads them).

`gdx.py` sets `GOLDI_NO_YIELD=1` and `GOLDI_EAGLE_DEFER=1` if they are not set.
A value that you set yourself wins.

| Variable | Default | Effect |
|---|---|---|
| `GOLDI_SERVER` | `llama.cpp/build/bin/llama-server(.exe)` | Path of the `llama-server` binary. `gdx.py`, `bench/serve_bench.py` and `data/gen.py` use it. |
| `GOLDI_NO_YIELD` | 1 (by `gdx.py`) | Runs the speculative work on the main server thread, without the task-queue hand-off. 85.15 -> 85.9 tok/s. It is for one user. With many slots (`-np`), test `GOLDI_NO_YIELD=0`. |
| `GOLDI_EAGLE_DEFER` | 1 (by `gdx.py`), 0 in llama-server | Fast Leader path: the encoder output is read late, the refresh rows go into the seed pass, and all Leader passes have one shape (one CUDA graph). 88.68 -> 89.07 tok/s; with the v2 Leader 89.42 -> 90.15. Greedy output unchanged. |
| `GOLDI_NGRAM_FIX=n` | unset | n-gram drafts must have exactly n tokens: longer drafts are cut, shorter drafts are dropped. Keeps one verify batch size. |
| `GOLDI_FILL_SPLIT` | 1 | Copy order: up and gate first, down after them; each node waits only for its own copies. 80.24 -> 81.70 tok/s. `0` turns it off. |
| `GOLDI_MMVQ_WARP` | 1 | One-token warp kernel for K-quants. Q3, 8 experts, no Leader: 57.6 -> 67.0 tok/s. `GOLDI_MMVQ_WARP_R=1/2/4` sets rows per warp (default 4). |
| `GOLDI_MMVQ_CHFAST` | 1 | Channel-fast block order in the multi-token MoE kernel (shared experts hit L2). With 4 rows per block: 72.36 -> 78.01 tok/s. |
| `GOLDI_MMVQ_MOE_RPB` | auto | Rows per block, 2 or 4. Auto: 4 for K <= 1024, else 2. |
| `GOLDI_MMVQ_GROUP`, `GOLDI_MMVQ_UNITS` | 0 | Experimental kernels. Slower or no gain. Keep off. |
| `GOLDI_PREFETCH=n` | 0 | Experimental expert prefetch. No speed gain and output is not deterministic. Do not use. |
| `GOLDI_EVICT=path` | unset (off) | Evictor file for learned eviction (`gdx.py` sets it unless `--no-evict`). Only verify passes of 2-8 tokens use it. See [learned-eviction.md](learned-eviction.md). |
| `GOLDI_EVICT_LOW=p` | 0.02 | Learned eviction keeps the cached experts with predicted use >= p. |
| `GOLDI_TIMING=1` | 0 | Prints the wall time per server phase every 256 steps. |
| `GOLDI_MODEL`, `GOLDI_THINK` | - | Used by `bench/serve_bench.py` (`gdx bench` sets them). |
| `GOLDI_EVAL_IFEVAL=1` | 0 | `bench/evals/run_evals.py`: also runs IFEval (541 prompts) and MMLU-Redux with reasoning (~45 min more). |
| `GOLDI_EVAL_LIMIT=n` | 0 | `bench/evals/run_evals.py`: only the first n items of each benchmark (quick test). |
| `GOLDI_LEADER_REPO`, `GOLDI_LEADER_URL`, `HF_TOKEN` | - | Used by `gdx download` (`tools/get_models.py`) (other Leader repo or URL, token for gated repos). |
| `GOLDI_IN`, `GOLDI_OUT`, `GOLDI_LAYERS`, `GOLDI_ROUTES` | - | Used by `llama-goldi-dump` (Leader training data). |
| `LLAMA_MOE_CACHE_*` | see [moe-cache.md](moe-cache.md) | Upstream MoE cache switches. |

## Flags that gdx.py always sets

These go to `llama-server`. Do not set them again by hand.

| llama-server flag | Why |
|---|---|
| `-ngl 99 -cmoe` | All layers on the GPU, all experts in host memory. |
| `--moe-cache-mib N --moe-cache-cpu-share F` | Expert cache size and CPU share. |
| `-lm none` (not with `--no-pin`) | Experts in pinned RAM: in-graph lookup and copies. |
| `--cache-ram 0` | No prompt cache in RAM (it would take RAM from the pinned experts). |
| `-md FILE -ngld 99 --spec-type draft-eagle3 --spec-draft-n-max N` | The Leader on the GPU. |
| `--spec-draft-n-ubatch 64` | Leader compute buffer 598 -> 212 MiB (-118 MiB VRAM in total). |
| `-np 1 -fa on -t N` | One slot, flash attention, CPU threads. |
