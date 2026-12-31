# GDX quick start

## What it is

GDX (Goldilox) runs Qwen3-30B-A3B, a 30-billion-parameter chat model, on a normal gaming GPU.
The model (about 13 GB) is bigger than your VRAM. So the whole model sits in system RAM, and the
parts used most often (the "hot experts") are kept in a cache on the GPU.
A small helper model, the Leader, guesses the next token; the big model, the Trailer, checks them.
On an RTX 3050 8 GB this gives about 93-95 tokens per second.

## Hardware

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA RTX 20 / 30 / 40 / 50, 6 GB VRAM | 8 GB VRAM or more |
| NVIDIA driver | 580 or newer (for the prebuilt Windows server, CUDA 13) | latest |
| System RAM | 24 GB | 32 GB |
| Free disk | about 15 GB for the models (+1 GB for the server; +2 GB if you build it) | more is fine |
| OS | Windows 10/11 or Linux (64-bit) | |
| Software | Git and Python 3.10 or newer | |
| To build (Linux, or Windows with `gdx setup --source`) | CUDA toolkit 12.4 or newer, CMake, a C++ compiler | |

Why so much RAM: the 13 GB model is pinned (locked) in RAM so the GPU can copy from it fast.
With less RAM, gdx.py falls back to `--no-pin`, which works but is slower.

AMD and Intel GPUs are not supported. Apple Macs are not supported.

## Install: the short way (3 commands)

```sh
git clone https://github.com/nathanpi8/gdx
cd gdx
.\gdx install     # Linux: ./gdx install
```

Then `.\gdx chat` (Linux: `./gdx chat`). The chat opens in your browser.
In the rest of this guide, `gdx` means `.\gdx` on Windows and `./gdx` on Linux.

`gdx install` installs two small Python packages (gguf, numpy) if they are missing. It then gets the server: on Windows a
prebuilt download (no compiler needed), on Linux a build from source. Next it downloads the model and the Leader, and
checks your machine. If something fails, it says what to do. The sections below explain each step, for when you want
to do them by hand or something goes wrong.

## Install: step by step

### 0. Get the code

```sh
git clone https://github.com/nathanpi8/gdx && cd gdx
pip install -r requirements.txt
```

Run every command below from the `gdx` folder.
On Linux and macOS type `./gdx <command>`. On Windows type `gdx <command>` (this runs `gdx.cmd`).
`python gdx.py <command>` works everywhere. To get a `gdx` command that works in any folder, run `pip install -e .`.
This guide writes the short form, `gdx <command>`.

### 1. Get the build tools (Linux, or Windows with `gdx setup --source`)

On Windows you can skip steps 1 and 2: `gdx setup` downloads a prebuilt server when no CUDA Toolkit is installed.

Windows:
- Visual Studio 2022 (the free Community edition) with the "Desktop development with C++" workload.
  It includes CMake and Ninja.
- The NVIDIA CUDA toolkit (12.x or newer) from nvidia.com.
- Python 3.10+ from python.org.

Linux (Ubuntu/Debian example):

```sh
sudo apt install build-essential cmake ninja-build python3
# then install the CUDA toolkit from nvidia.com (or your distro's package)
nvcc --version     # must work
```

### 2. Get llama.cpp, patch it, build the server

This clones llama.cpp at the tested commit into `./llama.cpp`, applies `patches/llama.cpp-gdx.patch`,
and builds. Running it again is safe: it skips the steps that are already done.

```sh
gdx setup
```

Windows: it finds Visual Studio (vswhere) and CUDA (`CUDA_PATH`) itself
and builds for the GPU in your machine.

To pick the GPU type yourself: `set CUDA_ARCH=89` before the build (75 = RTX 20xx / GTX 16xx,
86 = RTX 30xx, 89 = RTX 40xx, 120 = RTX 50xx). CMake must be 3.24 or newer for the automatic choice.

Linux: it builds for the GPU in your machine. To pick the GPU type yourself:
`CMAKE_CUDA_ARCHITECTURES=89 ./gdx setup`. To rebuild later without fetching: `tools/build_llama.sh` (or `.bat`).

The build takes 10-30 minutes. The result is `llama.cpp/build/bin/llama-server`
(`llama-server.exe` on Windows).

### 3. Get the models

```sh
gdx download
```

This downloads the Trailer (about 13.8 GB, from Hugging Face) and the Leader (about 100 MB) into `models/`.
If the download stops, run the same command again; it continues where it stopped.
Without the Leader, GDX still runs, but slower (`--leader none`: about 80 instead of 94 tok/s on an RTX 3050).

### 4. Check the machine

```sh
gdx check
```

It prints your GPU, VRAM, RAM, disk space and model files, and tells you if anything is missing.

## First run

```sh
gdx serve
```

Wait until the log says the server is listening (loading 13 GB into RAM takes a minute or so).
Then open http://127.0.0.1:8089 in your browser and chat.
Stop the server with Ctrl+C.

For the GDX chat page (tools, live tok/s counter, reliability suite), run this instead:

```sh
gdx chat
```

It starts the server and the chat on http://127.0.0.1:8090 and opens your browser. See [chat/README.md](chat/README.md).

## Tune it for your machine (recommended)

```sh
gdx tune
```

This takes about 10-15 minutes. It tries several expert cache sizes and draft counts on your machine
and saves the best one to `gdx_tuned.json`. After that, `gdx serve` and `gdx chat` use it automatically.
Close games, video editors and other GPU-heavy programs before you tune. Run it again if you change
your GPU or driver.

## Use it

- Web chat: http://127.0.0.1:8089
- OpenAI-compatible API: http://127.0.0.1:8089/v1 (any API key and model name work)

Example with curl (Linux shell or Git Bash; the quotes do not work in Windows cmd):

```sh
curl http://127.0.0.1:8089/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Write a haiku about GPUs."}]}'
```

Example with the `openai` Python package:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="none")
r = client.chat.completions.create(model="gdx",
    messages=[{"role": "user", "content": "Hello!"}])
print(r.choices[0].message.content)
```

Qwen3 thinks out loud before it answers. Add `/no_think` to your message to get a direct answer.

The server only listens on your own computer. To reach it from other devices on your network,
add `--host 0.0.0.0`, for example `gdx serve --host 0.0.0.0` (anyone on the network can then use it).

## Commands

| Command | What it does |
|---|---|
| `gdx install` | Everything in one go: Python packages, server, model + Leader download, system check. Start here. |
| `gdx setup` | Only the server. Windows without a CUDA Toolkit: prebuilt download. Else: get llama.cpp at the pinned commit, apply the patch, build. `--prebuilt` / `--source` choose. |
| `gdx download` | Download the Trailer and the Leader into `models/`. |
| `gdx check` | Print GPU, VRAM, RAM, disk, model files, and whether the machine meets the minimum. |
| `gdx tune` | About 10-15 minutes. Benchmark cache sizes and draft counts, save the best to `gdx_tuned.json`. |
| `gdx serve` | Serve the best known setup: Q3 Trailer, 6 experts per token, the v2 Leader with 1 draft per step, expert cache sized from free VRAM. Uses `gdx_tuned.json` if `gdx tune` wrote one. Plain `gdx` does the same. |
| `gdx chat` | Like `gdx serve`, plus the web chat on http://127.0.0.1:8090. Opens the browser. |
| `gdx bench LABEL` | Run the built-in benchmark (3 prompts) instead of serving; results go to `bench/serve_results.jsonl`. |
| `gdx eval fetch\|run\|report` | Task evals. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md). |

## Switches

Give these to `gdx serve`, `gdx chat` or `gdx bench`, for example `gdx serve --ctx 16384 --kv q8`.

| Switch | What it does |
|---|---|
| `--ctx N` | Context length in tokens (default 4096). Each 1k tokens takes about 96 MiB of VRAM (f16) away from the expert cache, so speed falls a little. |
| `--kv q8` | Store the context (KV cache) in q8_0: about half the VRAM per token. Greedy output changes slightly. |
| `--cache-mib N` | Set the expert cache size in MiB by hand. |
| `--leader none` or `v2-q5` | `none` = no draft head (slower). `v2-q5` = the shipped Leader (default). |
| `--draft N` | Tokens the Leader guesses per step (default: tuned value, else 1). |
| `--experts N` | Experts per token (default 6). 8 is the model's own default: a little better quality, slower. |
| `--ngram TYPE` | n-gram drafter tried before the Leader (`simple`, `map-k`, `map-k4v`, `mod`). Helps only when the answer copies text from the prompt, such as editing code. |
| `--port N` | Server port (default 8089). |
| `--dry-run` | Print the server command and exit. |

Any switch gdx.py does not know is passed on to llama-server (for example `--host 0.0.0.0`).
`gdx --help` lists everything.

## Troubleshooting

**"gdx is not recognized" in PowerShell.** PowerShell does not run programs from the current folder by name.
Type `.\gdx install` (or `python gdx.py install`). `.\gdx` works in PowerShell and in the Command Prompt (cmd).

**The check says the driver is too old.** The prebuilt Windows server uses CUDA 13, which needs NVIDIA driver 580
or newer. Update the driver (NVIDIA App or nvidia.com), restart, and run `gdx check` again.

**The banner says other programs use VRAM.** GDX puts hot experts in the free VRAM. Games, browsers playing
video, and other AI tools take VRAM away and make GDX slower. Close them and start again.


**Speed suddenly halves, or "out of memory".**
The expert cache is too big for your free VRAM. On Windows the driver then quietly moves memory to
system RAM and everything gets about 2x slower. On Linux you get an out-of-memory error instead.
Fixes: close GPU-heavy programs (games, browsers with many tabs, video apps), run `gdx tune` again,
or set a smaller cache by hand, for example `--cache-mib 4500`. A longer `--ctx` also needs more VRAM;
`--kv q8` gives some of it back.

**"model not found" / "Leader file not found".**
Run `gdx download` again. Files must be in `models/` with their original names.
Without the Leader, use `--leader none`.

**Server binary missing.**
The build did not finish. Run `gdx setup` again and read the first error.

**Build fails with a CUDA architecture error** ("unsupported gpu architecture", "nvcc fatal").
The architecture number does not match your CUDA toolkit or GPU. Set it to your card's number
(75 = RTX 20xx / GTX 16xx, 86 = RTX 30xx, 89 = RTX 40xx, 120 = RTX 50xx; RTX 50xx needs CUDA 12.8 or newer).
Windows: `set CUDA_ARCH=86`, delete `llama.cpp\build`, and run `tools\build_llama.bat` again. Linux: `CMAKE_CUDA_ARCHITECTURES=86 bash tools/build_llama.sh --clean`.

**Build fails: "nvcc not found" or "No CUDA toolset found".**
Install the CUDA toolkit (not just the driver). On Windows, install it after Visual Studio so it adds
its Visual Studio integration. On Linux, put `/usr/local/cuda/bin` on your PATH.

**Slow start, or slow with little RAM.**
If `gdx check` warns that RAM is tight, gdx.py uses `--no-pin`. That works but is slower.
Close other programs to free RAM, or add more RAM.

## Good to know

- Speed depends mostly on how much VRAM you have (a bigger cache means fewer copies over PCIe)
  and on VRAM bandwidth. 93-95 tok/s is measured on an RTX 3050 8 GB; your number will differ.
- With greedy sampling (temperature 0) the output is the same every time on the same machine with the
  same switches. Changing `--draft`, `--ngram`, `--kv`, `--experts` or the GPU can change the exact
  words, because tiny rounding differences can flip near-ties. The quality stays the same.
