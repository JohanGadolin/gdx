# Learned eviction (on by default)

GDX keeps the most used experts in a VRAM cache and copies the others over PCIe when a token needs them.
When the cache is full, a miss must evict a cached expert. The default rule is ClassLRU (age and use count).
Learned eviction adds a small MLP, the evictor, that predicts which cached experts the next steps will use.
The cache evicts those last.

## How to use

It is on by default when the Leader is on. To turn it off:

```
gdx serve --no-evict
```

- Needs the Leader. The evictor runs once per verify pass (the token and its draft, 2-8 tokens) and reads the
  Trailer's layer 2/24/45 inputs of the previous token, which GDX already keeps for the Leader.
  With `--leader none` there are no verify passes, so it is off.
- Made for Qwen3-30B-A3B (all quants route the same experts; measured with the Q3 Trailer).
- The weights are a separate file, `models/GDX-Evictor-Qwen3-30B-A3B-N8-Q8_0.gpn` (18 MB). `gdx install` / `gdx download`
  get it from the GDX repo on Hugging Face (gpuslayer/GDX-Qwen3-30B-A3B, next to the Leader) and check its sha256
  (28c7d5ef...b37fd, also checked at start-up). The Leader file and its hash do not change.
- If the file is missing or its hash is wrong, GDX says so and runs with the default eviction (ClassLRU).
- It is for one slot. With several slots (`-np 2` or more in the extra flags) it is slower, so GDX turns it off.
- The server needs the learned-eviction patch. A source build (`gdx setup --source`) has it. The prebuilt Windows
  package has it from release v0.2.0 on; with the older v0.1.0 package GDX says so in one line and runs without learned eviction.
- The auto cache size takes 32 MiB less when it is on. Measured: 18.1 MiB of weights on the GPU, the compute buffer
  stays the same (212.29 MiB with and without).
- Output is unchanged: eviction only decides which expert copies stay in VRAM, never what the model computes.
  Every A/B run gave the same text (md5) as the base.

Under the hood `gdx.py` sets two environment switches for `llama-server`:

| Env | Default | Meaning |
|---|---|---|
| `GOLDI_EVICT` | unset (off) | path of the evictor file (`gdx.py` sets it unless `--no-evict`) |
| `GOLDI_EVICT_LOW` | 0.02 | keep the experts with predicted use >= this |

## What it does in a pass

1. At the start of each verify pass (the token and its draft) the graph runs the evictor on the previous token's
   layer 2/24/45 inputs and the embeddings of the two tokens: 3 matrix-vector products, Q8_0, ~18 MB of weights.
2. Its 48 x 128 outputs ("is this expert used in the next 8 steps?") become a bit mask of experts to keep.
3. The cache lookup of each layer (`cache_assign`) takes the mask. On a miss, the victim is ClassLRU's choice among
   the experts outside the mask. The whole block scans the slots once per layer for all its misses.
   If every slot is kept, plain ClassLRU picks one.
4. Prompt batches (more than 8 tokens) use plain ClassLRU.

## How the evictor was made and checked

- Model: a 2-layer MLP (inputs: the three Leader feature vectors and two token embeddings, 5 x 2048; hidden 1024;
  outputs 48 x 128), trained to predict whether each expert is used by any token in the next 8 verify steps.
- Data: 341k tokens of the Leader training text run through the Trailer with expert routes recorded.
  The speed-test prompts were not in it; accuracy was checked on 46k held-out tokens.
- Offline (held-out, cache replay with the real slot layout): 14-26% fewer cache misses than ClassLRU, about what a perfect
  4-step look-ahead would give.
- Live: see the table below. Every run gave the base output text (md5), bench and unseen prompts.
- License: Apache-2.0, like the rest of GDX.

## Measured (RTX 3050 8 GB, Windows, greedy, Leader x1, 6 experts)

Release build (this patch), `GOLDI_EVICT` = the evictor file, `GOLDI_EVICT_LOW=0.02`, against the same build without it.
5 interleaved reps per arm, 3 bench prompts and 5 unseen prompts, 512 tokens each. Desktop apps held 430-730 MiB of VRAM,
so the caches are 5000 and 4700 MiB (larger ones spill under WDDM on this desktop).

| cache | prompts | base tok/s | with eviction tok/s | gain | cache hit % (base -> evict) |
|---|---|---|---|---|---|
| 5000 MiB | bench | 91.75 +- 1.02 | **96.00** +- 1.20 | +4.6% | 91.6 -> 93.1 |
| 4700 MiB | bench | 89.71 +- 0.25 | **93.82** +- 0.88 | +4.6% | 90.5 -> 92.1 |
| 5000 MiB | unseen | 89.48 +- 0.97 | **92.72** +- 0.59 | +3.6% | 91.4 -> 92.8 |
| 4700 MiB | unseen | 86.47 +- 0.15 | **89.41** +- 0.11 | +3.4% | 90.2 -> 91.6 |

- Faster than the base in all 20 paired reps (+2.6 to +4.6 tok/s). Same text (md5) as the base in every run.
- Long answer (2048 tokens, 4700 MiB, 3 reps): 86.0 -> 88.3 tok/s (+2.6%). A ~3.5k-token prompt: 77.5 -> 78.5 (+1.3%). md5 = base.
- Smaller caches (3 reps, bench): 3500 MiB 77.5 -> 81.3 (+4.9%), 2500 MiB 63.6 -> 65.4 (+2.8%).
- Cost of running the evictor when it keeps nothing (`GOLDI_EVICT_LOW=1`): -0.3% to -0.9%.
- Quiet desktop (7.7 GB free), 5700 MiB cache, research build: base 96.5, with the evictor ~100 tok/s.
- VRAM: 18.1 MiB of weights; the compute buffer does not grow.
- Thinking mode (4 prompts, 1024 tokens, 4700 MiB, 3 interleaved reps): 86.56 -> 88.73 tok/s (+2.5%), faster in 3/3 pairs, md5 = base.
- Fresh install from GitHub (auto cache 6007-6039 MiB on a quiet desktop, 2 runs each): 98.9 -> 102.1 tok/s (+3.2%).
- Several slots (`-np 2`, 2 requests at once, 4300 MiB, 3 interleaved reps): 68.1 -> 59.1 tok/s total (-13%). The evictor
  predicts for one sequence, so with two it keeps the wrong experts. GDX turns learned eviction off when the extra
  llama-server flags ask for more than one slot (`gdx serve` itself always uses one).
