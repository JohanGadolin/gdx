#!/usr/bin/env bash
# Get llama.cpp at the pinned commit (patches/UPSTREAM) into ./llama.cpp, apply the GDX patch, then build.
#
#   bash tools/setup_llama.sh              # fetch + patch + build (tools/build_llama.sh)
#   bash tools/setup_llama.sh --no-build   # fetch + patch only
#   JOBS=4 bash tools/setup_llama.sh       # env and extra arguments go to tools/build_llama.sh
#
# Safe to run again: it skips the fetch when ./llama.cpp is at the pinned commit and skips the patch
# when it is already applied. Env GOLDI_LLAMA_REPO overrides the repo URL (e.g. a local mirror).
# Needs: git (and what tools/build_llama.sh needs).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
DIR="$ROOT/llama.cpp"
PATCH="$ROOT/patches/llama.cpp-gdx.patch"
DELTA="$ROOT/patches/learned-eviction.patch"  # the same change for a tree that has the older GDX patch
DELTA_FA="$ROOT/patches/fa-tile-q8.patch"     # the last part of the GDX patch, for a tree with the v0.2.0 patch
REPO="$(awk '$1 == "repo" { print $2 }' "$ROOT/patches/UPSTREAM")"
COMMIT="$(awk '$1 == "commit" { print $2 }' "$ROOT/patches/UPSTREAM")"
REPO="${GOLDI_LLAMA_REPO:-$REPO}"

BUILD=1
if [ "${1:-}" = "--no-build" ]; then
    BUILD=0
    shift
fi

if ! command -v git >/dev/null 2>&1; then
    echo "error: git not found" >&2
    exit 1
fi

# 1. shallow fetch of the single pinned commit
if [ ! -d "$DIR/.git" ]; then
    git init -q "$DIR"
    git -C "$DIR" config core.autocrlf false  # keep LF: the patch has LF line endings
    git -C "$DIR" config core.longpaths true  # Windows (Git Bash): some llama.cpp UI paths are > 260 chars
    git -C "$DIR" remote add origin "$REPO"
fi
if [ "$(git -C "$DIR" rev-parse HEAD 2>/dev/null || true)" != "$COMMIT" ]; then
    echo "Fetching llama.cpp $COMMIT from $REPO"
    git -C "$DIR" fetch --depth 1 origin "$COMMIT"
    git -C "$DIR" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi

# 2. apply the patch (once)
if git -C "$DIR" apply --reverse --check "$PATCH" >/dev/null 2>&1; then
    echo "Patch already applied"
elif git -C "$DIR" apply --check "$PATCH" 2>/dev/null; then
    git -C "$DIR" apply "$PATCH"
    echo "Patch applied: $PATCH"
elif git -C "$DIR" apply --check "$DELTA" 2>/dev/null; then
    # a tree with the GDX patch from before learned eviction: add only the learned-eviction part
    git -C "$DIR" apply "$DELTA"
    echo "Patch updated (learned eviction added): $DELTA"
    git -C "$DIR" apply "$DELTA_FA"
    echo "Patch updated (flash attention reads q8_0 KV in place): $DELTA_FA"
elif git -C "$DIR" apply --check "$DELTA_FA" 2>/dev/null; then
    # a tree with the v0.2.0 GDX patch: add only the flash-attention change for q8_0 KV (long context)
    git -C "$DIR" apply "$DELTA_FA"
    echo "Patch updated (flash attention reads q8_0 KV in place): $DELTA_FA"
else
    echo "error: the patch does not apply to $DIR (local changes?)." >&2
    echo "       Delete the llama.cpp folder and run this script again." >&2
    exit 1
fi

# 3. build
if [ "$BUILD" = 1 ]; then
    bash "$HERE/build_llama.sh" "$@"
fi
