# Install GDX

This page lists what you need and how to install. For problems, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
For every command and switch, see [QUICKSTART.md](../QUICKSTART.md).

## Requirements

| | Need | Tested |
|---|---|---|
| GPU | NVIDIA, RTX 20 / 30 / 40 / 50 series. The prebuilt server has code for all four. `gdx check` fails below 4 GB VRAM and warns below 6 GB | RTX 3050 8 GB (desktop); a user ran an RTX 5060 Laptop GPU 8 GB |
| VRAM | 8 GB or more for the speeds in the README. More free VRAM means a bigger expert cache and more speed | 8 GB |
| System RAM | 32 GB recommended. `gdx check` fails if RAM is smaller than the model + 4 GB (about 18 GB for Q3). Pinned experts need the model + 8 GB (about 22 GB); with less, GDX turns pinning off and is slower. 16 GB does not pass the check | 32 GB DDR4 |
| Disk | About 15 GB: model 13.8 GB, Leader 0.1 GB, prebuilt server about 0.7 GB. Q4 model: 18.6 GB more | |
| NVIDIA driver | 580 or newer for the prebuilt Windows server (CUDA 13 runtime) | 621 |
| Python | 3.10 or newer, and Git | 3.12, 3.14 |
| OS | Windows 10/11 (tested). Linux: see [Linux status](#linux-status) | Windows 11 |
| PCIe | 3.0 x16 or 4.0 x8 or better. Experts that are not in the cache travel over this link | 4.0 x8 |

AMD, Intel and Apple GPUs are not supported. The patch has CUDA kernels only.

## Windows (tested)

Open PowerShell or the Command Prompt.

```sh
git clone https://github.com/nathanpi8/gdx
cd gdx
.\gdx install
```

`gdx install` does four things:

1. Installs two small Python packages (gguf, numpy) if they are missing.
2. Downloads the prebuilt model server (about 530 MB). You need no compiler and no CUDA Toolkit.
3. Downloads the model (13.8 GB, from Hugging Face) and the Leader (100 MB). If the download stops, run `.\gdx install` again. It continues.
4. Runs `gdx check`: GPU, VRAM, RAM, disk, driver and files.

Then start it:

```sh
.\gdx chat      # web chat on http://127.0.0.1:8090, opens your browser
.\gdx serve     # only the OpenAI-compatible server, on http://127.0.0.1:8089/v1
```

Recommended once: `.\gdx tune` (about 10-15 minutes). It finds the best cache size and draft count for your GPU and saves them.
Close games, browsers and other GPU programs before you tune or benchmark.

To measure your speed and share it: `.\gdx bench --share`. See [RESULTS.md](RESULTS.md).

If you have Visual Studio and the CUDA Toolkit, `gdx setup` builds from source instead. `gdx setup --prebuilt` forces the download.

## Linux status

The Linux path exists but we have not tested it end to end. All our measurements are on Windows 11.
If you try it, please report what happened (see [CONTRIBUTING.md](../CONTRIBUTING.md)).

On Linux, `./gdx install` builds the server from source (there is no prebuilt Linux server). You need:

- the NVIDIA driver and the CUDA Toolkit 12.4 or newer (`nvcc --version` must work),
- CMake, a C++ compiler and Git (Ubuntu/Debian: `sudo apt install build-essential cmake ninja-build git python3`).

```sh
git clone https://github.com/nathanpi8/gdx
cd gdx
./gdx install    # build 10-30 min, then the model download
./gdx chat
```

Known difference: on Linux without a desktop on the GPU, a too-large expert cache gives an out-of-memory error.
On Windows the driver instead moves memory to system RAM, and speed drops (see [TROUBLESHOOTING.md](TROUBLESHOOTING.md)).

## Update

```sh
git pull
.\gdx install     # gets anything new; files that are already there are skipped
```

Run `gdx tune` again after you change the GPU or the driver.

## Uninstall

Delete the `gdx` folder. It holds the server (`llama.cpp/`), the models (`models/`) and the settings (`gdx_tuned.json`).
GDX writes nothing outside this folder, except the Python packages from step 1 (and the `gdx` command if you ran `pip install -e .`).
