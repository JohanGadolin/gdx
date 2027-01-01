# How GDX (Goldilox) works

GDX runs Qwen3-30B-A3B (a mixture-of-experts model, 13.8 GB as a Q3 GGUF) on an 8 GB RTX 3050
at 93-95 tok/s, batch 1. This page explains where each part of the model lives, what one decode step
does, and which change gave which speed. All numbers are from [RESEARCH_LOG.md](RESEARCH_LOG.md)
(one machine: RTX 3050 8 GB, PCIe 4.0 x8, i7-11700KF, 32 GB DDR4-2400, Windows 11).

Names used in this project:

- **Trailer**: the main model, Qwen3-30B-A3B UD-Q3_K_XL. It decides every output token.
- **Leader**: a small EAGLE-3 draft head (1 decoder layer, ~0.1 GB GGUF) trained on the Trailer.
  It guesses the next token so that the Trailer can check two tokens in one pass.

## The problem

Qwen3-30B-A3B has 48 layers. Each layer has 128 experts, and the router picks 8 of them per token
(GDX uses 6). Only ~3B parameters are active per token, but all experts together are far larger
than 8 GB of VRAM.

| Path | Measured |
|---|---|
| RAM -> VRAM, pinned, >= 2.5 MB copies | 12.2 GB/s |
| VRAM | ~198 GB/s |
| Host RAM read | ~25 GB/s |

Stock llama.cpp has two choices on this card. It can compute the experts on the CPU (13.5-17 tok/s),
or keep some expert layers in VRAM and the rest on the CPU (best static split: 23.5-24.1 tok/s).

## Where each part lives

Default setup (Q3 Trailer, 6 experts, v2 Leader, 4096 context, cache sized automatically):

| Part | Where | Size |
|---|---|---|
| Non-expert weights (attention, routers, embeddings, output head) | VRAM | ~1 GB |
| KV cache, f16, 4096 tokens | VRAM | 384 MiB (96 KiB per token) |
| Leader weights + compute buffer | VRAM | ~0.3 GB |
| Expert cache (hot experts) | VRAM | ~5.3 GB = about 44% of all experts |
| All experts | pinned system RAM | 12.2 GB |
| Compute buffers, CUDA context | VRAM | rest of the reserve |

The expert cache is the llama.cpp MoE cache ([moe-cache.md](moe-cache.md)). It holds single experts,
not whole layers, in slots. `gdx.py` sizes it as free VRAM minus a reserve (see
[SETTINGS.md](SETTINGS.md#automatic-cache-size)). On Windows, a cache that is too large makes the WDDM
driver move VRAM to system RAM, and the speed drops to about half. This sets the upper limit.

The experts are loaded into pinned (page-locked) RAM with `-lm none`. Pinned memory gives two things:

1. The GPU copies experts at the full bus speed (12.2 GB/s).
2. llama.cpp can do the cache lookup and the copies inside the CUDA graph. There is no round trip to
   the CPU per layer. With mmap'd experts the lookup runs on the host: ~76 GPU-to-CPU round trips per
   token, and the GPU is idle ~45% of a pass.

## One decode step

A step makes 1 or 2 tokens. With the default draft 1, the mean is 1.71 tokens per step
(accept rate 0.706) in ~18.4 ms.

1. **Leader drafts 1 token.** Its input is the last token and the hidden states of 3 Trailer layers
   (the inputs of layers 2, 24 and 45) from the previous pass. A linear layer joins the 3 states, one
   decoder layer runs, and a head over a 32k draft vocabulary gives the guess. The draft vocabulary maps
   to Trailer token ids.
2. **Trailer verifies 2 tokens in one pass:** the last accepted token and the draft. For each of the 48
   layers:
   1. Attention runs on the GPU (weights and KV are in VRAM).
   2. The router picks the top 6 of 128 experts for each of the 2 tokens.
   3. The GPU looks up the picked experts in the cache, inside the CUDA graph.
   4. Hits: the expert kernel runs at once on the cached experts.
   5. Misses: the GPU copies the missing experts from pinned RAM into cache slots over PCIe, while the
      hits compute. Up and gate are copied first, down after them. The second pass of up/gate waits only
      for its own copies; down waits for all of them.
   6. A second, small pass of the expert kernel runs on the copied experts.
3. **Accept.** The Trailer's greedy token at position 1 is compared with the draft. If they match, the
   draft is accepted and the Trailer's token at position 2 is a free extra token. If not, the Trailer's
   token at position 1 is used. Each step gives at least 1 correct token.
4. The Leader reads the new hidden states and the next step starts.

Speculative decoding works here because a pass that checks 2 tokens costs much less than 2 one-token
passes. Most of the cost is fixed per pass (weights read once, kernel launches), and the 2 tokens share
many experts.

### Where the time goes

Profile of one verify step at draft 2 (nsys, older build, 31.8 ms per step, ~2.2 tokens per step):

| Part | Time per step |
|---|---:|
| Compute | 21.7 ms |
| - MoE expert kernel (gate/up 6.9, down 4.4) | 11.3 ms |
| - Dense matrix-vector (output head, Leader head, attention) | 6.7 ms |
| - Other kernels | ~3.7 ms |
| GPU idle, waiting for PCIe copies | 5.5 ms |
| GPU idle, nothing running (Leader phase, graph launches) | 4.6 ms |

The bus is busy ~11 ms per step; about half of that is hidden behind compute.

Verify-pass cost by number of tokens (Q3, early build, ms):

| Tokens per pass | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| UD-Q3_K_XL | 21.1 | 24.6 | 35.0 | 43.6 | 51.2 |

One-token decoding cannot reach 100 tok/s on this card: the fixed GPU work per pass is too large.
Multi-token verify passes are required, and the extra tokens must be cheap. In the current build the
third token in the verify batch costs ~5 ms. This is why draft 1 (verify 2 tokens) is faster than
draft 2 or 3 on average.

## The speed ladder

Each step adds to the one before. The steps were measured in different sessions and at somewhat
different cache sizes, so the values are approximate. Run-to-run drift is a few percent.

| tok/s | Change | Source in the log |
|---:|---|---|
| 24 | Stock llama.cpp, best static split (14 expert layers on the GPU, the rest on the CPU) | Part 1: 23.5 / 24.1 |
| 47.5 | llama.cpp MoE cache, 5184 MiB, CPU share 0.8 (tuner pick) | Part 1 |
| 58.6 | UD-Q3_K_XL Trailer (smaller experts) + top-6 experts | Part 3 |
| ~62 | Pinned experts, in-graph lookup, CPU share 0 | Part 5: +7% measured on top-8 (52.7 -> 56.6); top-6 alone was not measured |
| 74 | Trained Leader, 2 drafts per step | Part 5: 74.1 (release build), 75.3 (source build) |
| 77 | Warp MMVQ kernel for one-token expert matmuls | Part 6: 77.05 |
| 78 | Channel-fast block order (shared experts hit L2), 4 rows per block for small K | Part 6: 72.36 -> 78.01 same-session A/B |
| 86 | Copy split (up/gate before down), smaller Leader (Q5_K_M body, Q4_K head), no queue hand-off | Parts 6-7: 81.7 -> 83.35 -> 85.1 -> 85.9 |
| 90-92 | Largest cache that fits (6000 MiB), smaller Leader compute buffer; v2 Leader and fast Leader path (+1.5) | Part 7: 92.6 / 92.83; Part 8: 88.68 -> 90.15 at 5600 MiB |
| 93-95 | 1 draft per step instead of 2 | Part 11: 95.04 / 92.94 / 92.64 at 5347 MiB |

Things that did not help (details in the log): a Qwen3-0.6B draft model (slower), the public EAGLE-3
head without fine-tuning (slower), expert prefetch from the next layer's router (no gain, not
deterministic), a grouped one-block-per-expert kernel (slower), more Leader training data (v3: slower),
q8_0 KV for more cache (slower), larger ubatch, GPU-side sampling.

## Lossy and lossless parts

| Part | Lossy? | Evidence |
|---|---|---|
| UD-Q3_K_XL weights instead of Q4_K_M | Lossy | With top-6: 89.6% same top token as Q4_K_M top-8, mean KLD 0.073, PPL 3.893 vs 3.903 |
| 6 experts instead of 8 | Lossy | Included in the line above |
| q8_0 KV (`--kv q8`; automatic above `--ctx 16384`) | Lossy | Greedy output changes slightly |
| Expert cache, pinned RAM, in-graph lookup | Lossless | Same weights, other location |
| Kernels (warp MMVQ, channel-fast order) | Lossless | KLD unchanged |
| Copy split | Lossless | Same greedy output hash on/off |
| Leader and speculative decoding | Lossless | The Trailer checks every token; output is the Trailer's greedy output |
| Fast Leader path (`GOLDI_EAGLE_DEFER=1`) | Lossless | Same greedy output hash |

Task accuracy of the lossy setups is in [SETTINGS.md](SETTINGS.md#--quant): the differences are about
1 point or less on MMLU-Redux, ARC-C, GSM8K and MATH-500.

## Determinism

Greedy output is fixed for a fixed setup. It depends on the verify batch size, not on the quality of
the drafts. When two tokens are almost tied, the batch size changes the floating-point rounding enough
to pick the other one.

- Plain decoding (no drafts) and Leader x2 (verify batch 3) give two different greedy texts of the same
  weights. They differ at character 60.
- Any drafter that keeps the verify batch at 3 gives the same text as Leader x2 (checked with n-gram
  drafters fixed to 2 tokens).
- Draft 1 (verify batch 2) gives a third text. Free-length n-gram drafts give a fourth.

So a better or worse Leader changes only the speed. A different draft count can change the text.

## Code map

| File | Role |
|---|---|
| `gdx.py` | Launcher and CLI (`gdx setup`, `download`, `check`, `tune`, `serve`, `bench`, `chat`, `eval`): checks the machine, sizes the cache, builds the `llama-server` command. |
| `patches/llama.cpp-gdx.patch` | Changes to llama.cpp at the pinned commit (`patches/UPSTREAM`). |
| `ggml/src/ggml-cuda/mmvq.cu` | Warp kernel, channel-fast block order, rows per block. |
| `ggml/src/ggml-cuda/internal-ops.cu`, `src/llama-moe-cache.cpp`, `src/llama-graph.cpp` | Copy split (up/gate before down), experimental prefetch. |
| `common/speculative.cpp` | Fast EAGLE-3 path (`GOLDI_EAGLE_DEFER`), `GOLDI_NGRAM_FIX`. |
| `src/models/eagle3.cpp` | Leader FFN and head run only on output rows. |
| `tools/server/server-context.cpp`, `server-queue.cpp`, `common/goldi-timing.h` | No queue hand-off (`GOLDI_NO_YIELD`), phase timing (`GOLDI_TIMING`). |
| `tools/goldi-dump/` | `llama-goldi-dump`: dumps Trailer features and greedy tokens for Leader training. |
| `leader/train_eagle3.py`, `data/gen.py`, `data/make_tokens.py` | Leader training pipeline. |
| `bench/` | Speed bench, multi-user bench, quality evals, scaling model for other hardware. |
| `chat/` | Local web chat with tools and a live tok/s counter. |

## Training the Leader (summary)

1. `data/gen.py`: the Trailer writes greedy answers to a prompt set.
2. `data/make_tokens.py`: builds token sequences (Trailer answers + reference chat and code answers).
3. `llama-goldi-dump` (build it with `bash tools/build_llama.sh llama-goldi-dump` or
   `tools\build_llama.bat llama-goldi-dump`): runs the Trailer over the sequences and writes, for every
   position, the hidden states of layers 2, 24 and 45 and the Trailer's greedy next token
   (env `GOLDI_IN`, `GOLDI_OUT`, `GOLDI_LAYERS`). About 12 KB per token.
4. `leader/train_eagle3.py`: fine-tunes the public EAGLE-3 head (AngelSlim) on these features, with the
   Trailer's own greedy tokens as targets. It keeps the checkpoint with the best offline acceptance (tau).
5. Convert to GGUF and quantize, from the `llama.cpp/` folder:
   `python convert_hf_to_gguf.py leader/out --target-model-dir <Trailer HF config dir> --outtype bf16 --outfile leader-bf16.gguf`,
   then `llama-quantize --output-tensor-type q4_K leader-bf16.gguf leader-q5km-headq4k.gguf Q5_K_M`
   (Q5_K_M body, Q4_K head, as for the shipped Leader).

The shipped v2 Leader: tau at 2 drafts 2.10 -> 2.225 on 40 held-out Q3 sequences; live accept rate
0.552 at draft 2 and 0.706 at draft 1.
