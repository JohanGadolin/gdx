# Troubleshooting and known issues

Run `gdx check` first. It prints GPU, VRAM, RAM, disk, driver, files and the planned cache size, and it says what is missing.
In the commands below, `gdx` means `.\gdx` on Windows and `./gdx` on Linux.

If your problem is not here, open a [bug report](https://github.com/nathanpi8/gdx/issues/new?template=bug-report.yml)
with the output of `gdx check`.

## Speed

**Slower than you expect, or slower than last time.**
GDX keeps the most-used experts in free VRAM. Other programs take VRAM and GPU time away from it.
On our RTX 3050 each 100 MiB of VRAM is worth about 1 tok/s.
`gdx serve` prints a TIP when other programs hold more than 768 MiB.
Close browsers, game launchers (Steam, Epic), chat apps, video apps and other AI tools, then start again.
A clean install on our PC with desktop apps open gave 84 tok/s instead of 93-95.

**Speed suddenly halves, or "out of memory".**
The expert cache is too big for the free VRAM.
On Windows the driver then moves memory to system RAM, and speed drops by a third to a half. On Linux you get an out-of-memory error.
Fixes:
- close GPU programs,
- run `gdx tune` again (it finds the largest cache that does not spill),
- or set a smaller cache by hand, for example `gdx serve --cache-mib 4500`.
A longer `--ctx` needs more VRAM; `--kv q8` gives some of it back.

**`gdx_tuned.json is for <GPU>, this GPU is <GPU>: ignored`.**
The saved tuning is from another GPU. Run `gdx tune` again.

**"RAM is tight for pinned experts: using --no-pin (slower)".**
Pinned experts need the model size + 8 GB of RAM (about 22 GB for Q3). With less, GDX reads experts from the model file, which is slower.
Close other programs or add RAM. With less than the model size + 4 GB, `gdx check` fails.

**Long prompts are slow to start.**
Prompt processing on 8 GB is about 220-600 tok/s, because a prompt batch needs many experts. The tok/s counter shows decode speed.
A community test (RTX 5060 Laptop) waited about 1.4 s for the first word at 1k tokens of prompt, 12 s at 8k, 26 s at 16k and 50 s at 28k.
The likely cause: the experts that are not in VRAM are copied again for each 512-token chunk of the prompt. Every engine
that keeps experts in system RAM has this cost (llama.cpp `--cpu-moe`, Ollama); larger chunks could cut it. Not changed yet.
In a chat, the server keeps the part of the conversation it has already read, so later turns only read the new text
(in that test, 50 s became 0.1 s).

**Long conversations generate slower.**
Every model slows down as the context fills, because each new token reads the whole context (attention; for Qwen3-30B-A3B
96 KiB per token). In the same community test: 108 tok/s with 1k tokens in the context, 60 at 8k, 43 at 16k and 28 at 28k.
The GPU stayed busy while PCIe traffic dropped, so attention is the likely cause, not expert copies. The drop is larger than
reading the context alone explains, so part of it may be in the GDX setup (verify passes, q8 KV, the Leader); not measured yet.
The `--ctx` numbers in the README were measured with short prompts.

**Speed falls to about a third in the middle of a session and stays there.**
Another program took VRAM while the server was running. The expert cache was sized at start, so it no longer fits and the
driver moves part of it to system RAM. It does not recover by itself: close the other program and restart `gdx serve`
(or `gdx chat`), which sizes the cache again.

**More than one user is slow.**
GDX is built for one user. Each user needs different experts, so cache misses grow. See [BENCHMARKS.md](BENCHMARKS.md), Section 3.5.

## Start-up

**Slow first start.**
The model (13.8 GB) is read from disk and pinned in RAM. That takes about 20-60 s, and longer from a hard disk
or right after a reboot. `gdx chat` waits for it. Later starts are faster when the file is still in the disk cache.

**"gdx is not recognized" (PowerShell).**
PowerShell does not run programs from the current folder by name. Type `.\gdx install`, or `python gdx.py install`.

**"nvidia-smi not found" / "no NVIDIA GPU found".**
Install the NVIDIA driver. GDX needs an NVIDIA GPU.

**The check says the driver is too old.**
The prebuilt Windows server uses CUDA 13, which needs driver 580 or newer. Update the driver (NVIDIA App or nvidia.com), restart, and run `gdx check` again.

**"llama-server not found".**
The server is not installed or the build did not finish. Run `gdx setup` (Windows: `gdx setup --prebuilt` for the download) and read the first error.

**"Trailer not found" / "Leader file not found".**
Run `gdx download`. Files must be in `models/` with their original names. Without the Leader, use `--leader none` (slower: about 80 instead of 94 tok/s on an RTX 3050).

**Port 8089 or 8090 is in use.**
Another program (or another GDX) uses the port. Stop it, or use `gdx serve --port 8099`.

## Download

**The download stopped.**
Run `gdx install` (or `gdx download`) again. It continues where it stopped.

**"not enough free disk space".**
The download needs the file sizes plus 512 MiB free. Free some space and run again.

**HTTP 401 or 403.**
The repo asks for a login. Create a read token at https://huggingface.co/settings/tokens and pass `--hf-token`, or set `HF_TOKEN`.

## Build from source (Linux, or `gdx setup --source`)

**"nvcc not found" or "No CUDA toolset found".**
Install the CUDA Toolkit, not only the driver. On Windows, install it after Visual Studio. On Linux, put `/usr/local/cuda/bin` on your PATH.

**CUDA architecture error** ("unsupported gpu architecture", "nvcc fatal").
Set the number for your card: 75 = RTX 20 / GTX 16, 86 = RTX 30, 89 = RTX 40, 120 = RTX 50 (needs CUDA 12.8 or newer).
Windows: `set CUDA_ARCH=86`, delete `llama.cpp\build`, run `tools\build_llama.bat`. Linux: `CMAKE_CUDA_ARCHITECTURES=86 bash tools/build_llama.sh --clean`.

## Known issues

- **Linux is not tested end to end.** The scripts exist. All measurements are on Windows 11.
- **One model.** The launcher and the Leader support Qwen3-30B-A3B only.
- **NVIDIA only, one GPU.**
- **Long contexts are slow**: slow first word on long prompts and slower generation with a full context (see [Speed](#speed)).
- **Greedy output can differ between setups.** Changing `--draft`, `--ngram`, `--kv`, `--experts` or the GPU can flip near-tie tokens. For one setup, output is reproducible.
- **Benchmark numbers move a few percent between runs**, mostly because free VRAM changes. Compare setups in the same session.
