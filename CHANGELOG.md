# Changelog

## 0.2.0 - 2027-01-01

Prebuilt Windows server: release v0.2.0 (`gdx-llama-win-x64-cuda13.zip`), the same server as v0.1.0 plus learned eviction.

Added:
- Learned eviction, on by default: a small open model (the evictor, 18 MB, on Hugging Face next to the Leader) tells the
  expert cache which experts the next steps will use; the cache evicts those last. +3.4-4.6% tok/s on an RTX 3050, same
  output. `--no-evict` turns it off. Off without the Leader and with several slots (`-np` > 1). See `docs/learned-eviction.md`.
- `gdx setup --prebuilt` gets the v0.2.0 package (falls back to v0.1.0). With the v0.1.0 server, learned eviction is off.
- `gdx bench --share`: runs the speed bench, saves the result in `bench/share/` (JSON and markdown) and prints a
  markdown block to paste into a GitHub issue. It has GPU, VRAM, driver, CUDA, OS, GDX version and commit, model file,
  settings, tok/s per prompt and the average, draft accept rate and the date. No host name, user name, paths or IP address.
  Nothing is uploaded.
- GitHub issue forms: "Benchmark result" and "Bug report".
- `docs/RESULTS.md`: community results table (RTX 3050 and RTX 5060 Laptop GPU so far).
- `docs/INSTALL.md` (requirements, Windows steps, Linux status) and `docs/TROUBLESHOOTING.md` (common errors, known issues).
- `bench/compare/`: script for a same-PC speed comparison with stock llama.cpp and Ollama; results in `docs/BENCHMARKS.md` Section 3.2.
- `CONTRIBUTING.md`: how to report results and bugs.

Changed:
- Hugging Face repo renamed to `gpuslayer/GDX-Qwen3-30B-A3B` (old links redirect; GDX tries the old id too).
- README: speed first, plain description, short install path, community results and the comparison.
- QUICKSTART: troubleshooting moved to `docs/TROUBLESHOOTING.md`.

Already on main since 0.1.0:
- Windows: `.\gdx` in docs and hints, prefer the py launcher, clearer unknown-command error.
- VRAM tip when other programs hold more than 768 MiB and the cache is short.
- Cache value in the docs corrected to about 0.9 tok/s per 100 MiB.

## 0.1.0 - 2026-12-31

First public release: launcher (`gdx`), llama.cpp patch, prebuilt Windows server, Leader v2 for Qwen3-30B-A3B.
