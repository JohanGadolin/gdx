# Community results

Speed of GDX on different PCs, measured with the GDX benchmark (`gdx bench` or `gdx bench --share`).

The numbers are posted by users. The project does not check them.

## How to add your result

1. Close games, browsers and other GPU programs. Free VRAM sets the expert cache size, and the cache sets the speed.
2. Run `gdx bench --share` (about 2-3 minutes). It prints a markdown block and saves it in `bench/share/`.
   The block has your GPU, VRAM, driver, CUDA, OS, GDX version, model file, settings and speed.
   It has no host name, user name, file paths or IP address. Nothing is uploaded.
3. Open a [Benchmark result issue](https://github.com/nathanpi8/gdx/issues/new?template=benchmark-result.yml) and paste the block.

We add results to this table by hand. Tell us in the issue which name to show, or we write "community tester".

## Qwen3-30B-A3B, default setup

Default setup: UD-Q3_K_XL model, 6 experts per token, Leader v2-q5, context 4096, automatic expert cache.
Benchmark: 3 prompts (code, prose, list), 2 runs each, 512 tokens per run, greedy. tok/s is decode speed.

| GPU | VRAM | tok/s, average | code / prose / list | Draft accept | Ran by | Date |
|---|---:|---:|---|---:|---|---|
| RTX 5060 Laptop GPU | 8 GB | **131.7** | 128.1 / 129.4 / 137.7 | 72.5% | community tester | 2026-12-31 |
| RTX 3050 (desktop) | 8 GB | **93.5** (mean of 3 runs, best 95.0) | 89-92 / 92-94 / 97-100 | 70.6% | GDX author | 2026-12-30 |

Notes:

- RTX 3050 row: Windows 11, 32 GB DDR4, PCIe 4.0 x8, expert cache 5347 MiB. Details in [BENCHMARKS.md](BENCHMARKS.md), Section 3.1.
- RTX 5060 Laptop row: run by another person with the GDX benchmark. The PCIe link of that laptop is not known.
- Speed depends most on free VRAM (cache size), VRAM bandwidth and the PCIe link. Programs that use the GPU at the same time lower the number.
