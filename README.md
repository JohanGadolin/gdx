# GDX

Run a 30B mixture-of-experts model on an 8 GB GPU at about **94 tokens per second**.

GDX (Goldilox) is a launcher and a patch for [llama.cpp](https://github.com/ggml-org/llama.cpp). It runs **Qwen3-30B-A3B** (13.2 GB at Q3) on an **RTX 3050 8 GB**: a 220-dollar card that cannot hold the model. Stock llama.cpp gets 24-48 tok/s on the same PC.

| Same PC (RTX 3050 8 GB, 32 GB DDR4) | tok/s |
|---|---|
| Stock llama.cpp, experts on the CPU | 24 |
| Stock llama.cpp, MoE expert cache | 47.5 |
| **GDX (default)** | **93-95** |

Quality: GSM8K 94.5, MATH-500 83.3, HumanEval 90.2, ARC-Challenge 90.8, MMLU-Redux 84.5 (reasoning first; Qwen3 report: 84.1), IFEval strict 82.8 (Qwen3 report: 83.7). These are the same, within noise, as the Q4_K_M model with all 8 experts. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## How it works

- The small, always-used part of the model (attention, router, output head: about 1 GB) stays in VRAM.
- A **cache of the most-used experts** (about 5.3 GB, 44% of all experts) stays in VRAM. All experts are in pinned system RAM.
- Every expert is computed on the GPU. Missing experts are copied over PCIe while the cached ones compute.
- A small draft model, the **Leader** (an EAGLE-3 head, 100 MB), guesses the next token. The big model, the **Trailer**, checks the guess in the same pass. On average each pass gives 1.7 tokens, not 1.
- Custom CUDA kernels for small-batch expert math, and fewer CPU stalls per step.

The cache, the kernels and the Leader do not change the output. Two settings make a small, measured quality trade for speed: Q3 quantization and 6 experts per token instead of 8. Both are switches. Details: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Requirements

| | Minimum | Tested |
|---|---|---|
| GPU | NVIDIA, 8 GB VRAM or more. RTX 20 / 30 / 40 / 50 (the prebuilt server has code for all four). Measured on RTX 30 only | RTX 3050 8 GB |
| System RAM | 32 GB recommended. Pinning needs model size + 8 GB (22 GB for Q3); with less RAM, GDX turns pinning off, which is slower. 16 GB is not tested | 32 GB DDR4 |
| Disk | 15 GB for the Q3 model (+19 GB for Q4) | |
| PCIe | 3.0 x16 or 4.0 x8 or better. Misses travel over this link | 4.0 x8 |
| OS | Windows 10/11 or Linux | Windows 11 |
| Software | Windows: Git, Python 3.10+, NVIDIA driver 580 or newer. Nothing to compile: `gdx install` downloads a prebuilt server. Linux (or `gdx setup --source`): also CUDA Toolkit 12.4+, CMake and a C++ compiler | Python 3.12, driver 621 |

AMD and Apple GPUs are not supported. The patch has CUDA kernels only.

## Quick start

```sh
git clone https://github.com/nathanpi8/gdx
cd gdx
.\gdx install    # Windows (PowerShell or cmd). Linux: ./gdx install
.\gdx chat       # opens the chat in your browser, with a live tok/s counter
```

In the rest of the docs, `gdx` means `.\gdx` on Windows and `./gdx` on Linux. After `pip install -e .`, plain `gdx` works from any folder.

That is all. `gdx install` does three things:
1. Gets the model server. On Windows it downloads a prebuilt one, so you need no compiler. On Linux it builds from source (10-20 min).
2. Downloads the model (13.8 GB) and the Leader (100 MB). If the download stops, run `gdx install` again: it continues.
3. Checks your GPU, RAM, disk and driver, and tells you if something is missing.

For the best speed on your GPU, run `gdx tune` once (about 10-15 minutes). Close games and other GPU-heavy programs before you start: GDX uses the free VRAM for its expert cache.

The server is OpenAI-compatible, on http://127.0.0.1:8089 (`gdx serve` starts only the server). The chat is on http://127.0.0.1:8090.
`python gdx.py <command>` works everywhere; `pip install -e .` puts `gdx` on your PATH.

More detail and troubleshooting: [QUICKSTART.md](QUICKSTART.md).

## Commands

| Command | What it does |
|---|---|
| `gdx install` | Everything in one go: server, model + Leader download, system check. Start here |
| `gdx setup` | Only the server: prebuilt download on Windows without a CUDA Toolkit, else build from source (`--prebuilt` / `--source` to choose) |
| `gdx download [flags]` | Download the Trailer and the Leader |
| `gdx check` | System check: GPU, RAM, disk, files and the planned settings |
| `gdx tune` | Find the best settings for this GPU, save them to `gdx_tuned.json` |
| `gdx serve [flags]` | Start the OpenAI-compatible server on :8089. Plain `gdx [flags]` also serves |
| `gdx bench LABEL [flags]` | Speed bench |
| `gdx chat [flags]` | Start the server and the web chat on http://127.0.0.1:8090, and open the browser |
| `gdx eval fetch\|run\|report ...` | Task evals (MMLU-Redux, ARC-Challenge, GSM8K, MATH-500, HumanEval; IFEval and reasoning-first MMLU-Redux optional) |

## Settings

`gdx.py` picks good defaults from your GPU's free VRAM. Give the flags to `gdx serve`, `gdx chat` or `gdx bench`, for example `gdx serve --ctx 16384` or `gdx serve --experts 8 --kv q8`. The main switches:

| Flag | Default | What it does |
|---|---|---|
| `--quant q3\|q4` | q3 | Model file. Q4 is a little closer to the original model, but our task scores were the same within noise, and it is much slower on 8 GB (fewer experts fit) |
| `--experts N` | 6 | Experts per token. 8 is the model default: about 17% slower, same scores within noise |
| `--leader NAME\|none` | v2-q5 | The draft head. `none` turns speculative decoding off |
| `--draft N` | from `gdx tune`, else 1 | Tokens guessed per step. 1 was fastest on the RTX 3050; try 2 on bigger GPUs |
| `--ctx N` | 4096 | Context length. Each extra token of context takes 96 KiB of VRAM from the expert cache. 16k: 76 tok/s; 32k: 59 tok/s (78 with `--kv q8`) |
| `--kv f16\|q8` | f16 | KV cache type. q8 halves the KV memory. Use it for long context: at 32k it is 78 tok/s against 59 with f16 |
| `--cache-mib N` | auto | Expert cache size. Auto = free VRAM minus a reserve. Too big makes the driver spill to system RAM, which is very slow |
| `--no-pin` | auto | Do not pin the model in RAM. Needed when RAM is small. Slower |
| `--think` | off | Benchmarks with Qwen3 thinking mode (the server itself always allows it) |
| `--no-evict` | (eviction on) | Turns learned eviction off. Learned eviction (on by default): a small open model ([docs/learned-eviction.md](docs/learned-eviction.md)) tells the expert cache which experts to keep. +3.4-4.6% tok/s, same output |
| `--port N` | 8089 | Server port |

`gdx tune` measures cache sizes and draft lengths on your GPU and saves the best to `gdx_tuned.json`. `gdx check` prints GPU, RAM, disk, files and the planned settings.

Other flags go straight to `llama-server`. All flags, environment switches and measured effects: [docs/SETTINGS.md](docs/SETTINGS.md).

## Models

**Ready now** (launcher + trained Leader):

| Model | File | VRAM | Measured / expected tok/s |
|---|---|---|---|
| Qwen3-30B-A3B | UD-Q3_K_XL, 13.8 GB | 8 GB | **94 measured** (RTX 3050) |
| Qwen3-30B-A3B | Q4_K_M, 18.6 GB | 8 GB | 31-39 measured (RTX 3050; only 31% of the Q4 experts fit in 8 GB. Use Q3 on 8 GB) |
| Qwen3-30B-A3B | UD-Q3_K_XL | 12-16 GB (RTX 3060 12 GB, 4060 Ti / 5060 Ti 16 GB) | 110-165 *predicted* ([table](docs/BENCHMARKS.md#51-qwen3-30b-a3b-on-other-nvidia-cards-prediction)) |

On a 24 GB or larger GPU the whole Qwen3-30B-A3B model fits in VRAM. Then stock llama.cpp is already fast, and GDX adds only the Leader.

**Bigger models: predictions only.** Our performance model matches 12 measured runs on the RTX 3050 within 0.3%, and published results from other systems within about 12%. These models need their own Leader, which does not exist yet; and the launcher has presets for Qwen3-30B-A3B only. Expect ±15%.

| Model (quant) | Single GPU + desktop PC | Predicted tok/s |
|---|---|---|
| Qwen3-Next-80B-A3B (Q4) | RTX 3090 24 GB, 64 GB RAM | 121-141 |
| Qwen3-Next-80B-A3B (Q3) | RTX 3090 24 GB, 64 GB RAM | 153-165 |
| Qwen3.5-122B-A10B (Q2) | RTX 3090 24 GB, 64 GB RAM | 102-117 |
| gpt-oss-120b (MXFP4) | RTX 5090 32 GB, 96 GB RAM | 101-153 |
| Qwen3.5-122B-A10B (Q3) | RTX 5090 32 GB, 96 GB RAM | 127-156 |
| GLM-4.5-Air (Q3) | RTX 5090 32 GB, 96 GB RAM | 84-107 |

Workstation and server cases (MiniMax-M2, Qwen3-235B, Qwen3.5-397B, DeepSeek) are in [bench/scaling/SCALING.md](bench/scaling/SCALING.md).

## Limits

- **Single user.** Throughput does not grow with more users: each user needs different experts, so misses grow. 1 user: 77-94 tok/s; 4 users: 87 tok/s in total, 24 each.
- **NVIDIA only**, and one GPU.
- Greedy output can differ from decoding without drafts in rare near-tie cases. The cause is the verify batch size (floating-point rounding). For a given setting, output is reproducible.
- Prompt processing is slower than decoding on 8 GB (about 220-280 tok/s), because prompt batches need many experts.

## Repository

| Path | What |
|---|---|
| `gdx.py` | Launcher and CLI: picks settings, starts `llama-server`, runs setup, download, tune, bench, chat and evals |
| `gdx`, `gdx.cmd` | Wrappers: `./gdx <command>` on Linux/macOS, `gdx <command>` on Windows |
| `patches/` | The llama.cpp patch and the upstream commit it applies to |
| `tools/` | Setup, build and download scripts (`gdx setup` and `gdx download` call them) |
| `chat/` | Local web chat with tools and a reliability test suite |
| `bench/` | Speed bench, multi-user bench, task evals, scaling model |
| `leader/`, `data/` | Leader training code |
| `docs/` | How it works, settings, benchmarks, research log |

The Leader and evictor weights are on Hugging Face: [gpuslayer/GDX-Qwen3-30B-A3B](https://huggingface.co/gpuslayer/GDX-Qwen3-30B-A3B) (Apache-2.0). Files: `GDX-Leader-Qwen3-30B-A3B-Q5_K_M.gguf` (default, about 100 MB), `GDX-Leader-Qwen3-30B-A3B-BF16.gguf` and `GDX-Evictor-Qwen3-30B-A3B-N8-Q8_0.gpn` (18 MB, learned eviction). `gdx download` gets them.

## License

Apache-2.0 (see `LICENSE` and `NOTICE`). The patch modifies llama.cpp (MIT, The ggml authors). The vendored IFEval checker in `bench/evals/ifeval/` is Apache-2.0 (Google Research). Models are downloaded from their own repos under their own licenses (Qwen3: Apache-2.0; the GDX Leader: Apache-2.0).

## Credits

[llama.cpp](https://github.com/ggml-org/llama.cpp) and its MoE expert cache and EAGLE-3 support. [Qwen3](https://huggingface.co/Qwen/Qwen3-30B-A3B) by the Qwen team. The GDX Leader is fine-tuned from [AngelSlim/Qwen3-a3B_eagle3](https://huggingface.co/AngelSlim/Qwen3-a3B_eagle3) (Tencent). [Unsloth](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF) dynamic quants. EAGLE-3 by Li et al.
