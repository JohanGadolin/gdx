# Same-PC speed comparison

`compare.py` runs stock llama.cpp or Ollama with the exact prompts and output length of `gdx bench`
(`bench/serve_bench.py`): 3 prompts (code, prose, list), the same no-think Qwen3 chat format, 2 runs per prompt,
up to 512 generated tokens, greedy, prompt cache off, one warm-up request. It reports decode tok/s as the engine reports it.
Results are appended to `results.jsonl` in this folder. Our results are in [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md), Section 3.2.

Use the same GGUF file for every engine. Close other GPU programs, and compare runs from the same session.

## GDX

```sh
gdx bench mylabel
```

## Stock llama.cpp

Download a llama.cpp release (we used b13793, Windows CUDA build). Flags after `--` go to `llama-server`.
The script adds `-m`, `--port 8091`, `-c 4096`, `-np 1`, `--no-webui`.

```sh
# its MoE expert cache, sized automatically (the best setting on our RTX 3050 8 GB)
python bench/compare/compare.py llamacpp stock-cachefit --server path/to/llama-server \
  --model models/Qwen3-30B-A3B-UD-Q3_K_XL.gguf -- -ngl 99 -fa on -cmoe --moe-cache-fit

# static split: the expert weights of the first N layers stay on the CPU
python bench/compare/compare.py llamacpp stock-ncmoe26 --server path/to/llama-server \
  --model models/Qwen3-30B-A3B-UD-Q3_K_XL.gguf -- -ngl 99 -fa on --n-cpu-moe 26 -t 12
```

Try several values of `--n-cpu-moe`, `-t` and `--moe-cache-mib` for your GPU. The best ones differ between PCs.

## Ollama

Import the same GGUF file. This copies about 13.8 GB into the Ollama models folder, so check the free disk space first.
Edit the `FROM` line in `Modelfile` to the full path of your model file, then:

```sh
ollama create gdx-compare-q3 -f bench/compare/Modelfile
python bench/compare/compare.py ollama ollama-auto --ollama-model gdx-compare-q3
python bench/compare/compare.py ollama ollama-numgpu24 --ollama-model gdx-compare-q3 --num-gpu 24
ollama rm gdx-compare-q3      # gives the disk space back
```

The script sends the prompt with `raw: true`, so Ollama uses the same chat format as the other engines,
and `temperature 0`, `top_k 1`, `num_ctx 4096`, `num_predict 512`. It unloads the model after each run.
