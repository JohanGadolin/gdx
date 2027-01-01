# Changelog

## Unreleased

Version number not set yet.

Added:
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
- README: speed first, plain description, short install path, community results and the comparison.
- QUICKSTART: troubleshooting moved to `docs/TROUBLESHOOTING.md`.

Already on main since 0.1.0:
- Windows: `.\gdx` in docs and hints, prefer the py launcher, clearer unknown-command error.
- VRAM tip when other programs hold more than 768 MiB and the cache is short.
- Cache value in the docs corrected to about 0.9 tok/s per 100 MiB.

## 0.1.0 - 2026-12-31

First public release: launcher (`gdx`), llama.cpp patch, prebuilt Windows server, Leader v2 for Qwen3-30B-A3B.
