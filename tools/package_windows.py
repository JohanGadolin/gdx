"""Make the prebuilt Windows package that `gdx setup` downloads: llama-server with the GDX patch + CUDA runtime.

Build first with portable settings (all common GPU types, portable CPU code), from the repo folder:
    set CUDA_ARCH=75-real;86-real;89-real;120-real;120-virtual
    set GGML_NATIVE=OFF
    tools\\setup_llama.bat
Then:
    python tools/package_windows.py [--out dist]

The zip holds llama-server.exe, its DLLs, cudart/cublas/cublasLt from CUDA_PATH (redistributable under the
NVIDIA CUDA EULA), the llama.cpp license and GDX_PREBUILT.txt. Upload it as a GitHub release asset named
gdx-llama-win-x64-cuda<major>.zip in a release whose tag is the first one in gdx.py PREBUILT_URLS.
"""
import argparse, datetime, glob, os, subprocess, sys, zipfile
from pathlib import Path

G = Path(__file__).resolve().parents[1]
BIN = G / "llama.cpp" / "build" / "bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(G / "dist"))
    a = ap.parse_args()
    if not (BIN / "llama-server.exe").exists():
        sys.exit(f"not found: {BIN / 'llama-server.exe'} (build first, see the top of this file)")
    cuda = os.environ.get("CUDA_PATH")
    if not cuda:
        sys.exit("CUDA_PATH is not set")
    cuda_bin = Path(cuda) / "bin" / "x64"
    if not cuda_bin.exists():
        cuda_bin = Path(cuda) / "bin"
    runtime = []
    for pat in ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll"):
        hits = sorted(glob.glob(str(cuda_bin / pat)))
        if not hits:
            sys.exit(f"not found in {cuda_bin}: {pat}")
        runtime.append(Path(hits[-1]))
    major = runtime[0].stem.split("_")[-1]  # cudart64_13 -> 13

    cache = (G / "llama.cpp" / "build" / "CMakeCache.txt").read_text(errors="ignore")
    def cache_val(key):
        for line in cache.splitlines():
            if line.startswith(key + ":"):
                return line.split("=", 1)[1]
        return "?"
    commit = subprocess.run(["git", "-C", str(G / "llama.cpp"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    info = (f"GDX prebuilt llama-server\n"
            f"built: {datetime.date.today().isoformat()}\n"
            f"llama.cpp commit: {commit} + patches/llama.cpp-gdx.patch\n"
            f"features: learned-eviction fa-tile-q8\n"
            f"CUDA runtime: {major} (needs NVIDIA driver 580 or newer)\n"
            f"GPU types: {cache_val('CMAKE_CUDA_ARCHITECTURES')}\n"
            f"portable CPU code (GGML_NATIVE): {cache_val('GGML_NATIVE')}\n"
            f"llama.cpp: MIT License, see LICENSE-llama.cpp.txt. CUDA runtime files: NVIDIA CUDA EULA (redistributable).\n")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / f"gdx-llama-win-x64-cuda{major}.zip"
    files = [BIN / "llama-server.exe"] + sorted(BIN.glob("*.dll")) + runtime
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(f, f.name)
        z.write(G / "llama.cpp" / "LICENSE", "LICENSE-llama.cpp.txt")
        z.writestr("GDX_PREBUILT.txt", info)
    print(info)
    print(f"{zpath}  {zpath.stat().st_size / 1e6:.0f} MB, {len(files) + 2} files")


if __name__ == "__main__":
    main()
