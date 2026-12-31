# Published benchmark scores: Qwen3-30B-A3B vs ~8B models

Collected 2026-12-30 from primary sources (web only, nothing run locally).
Rule: a number is listed only if it appears in the cited source. "MISSING" = not published
in any official source found. Scores are percentages unless noted.

## Source keys

| Key | Source | Where |
|---|---|---|
| Q3TR | Qwen3 Technical Report, arXiv 2505.09388 (v1 is the only version) | https://arxiv.org/html/2505.09388v1 - Tables 5, 6 (base), 15-18 (post-trained), 21 (ablation) |
| Q3BLOG | Qwen3 launch blog, results chart image `qwen3-30a3.jpg` | https://qwenlm.github.io/blog/qwen3/ (image: https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3/qwen3-30a3.jpg) |
| Q3I2507 | Qwen3-30B-A3B-Instruct-2507 model card, "Performance" table (has a column for the ORIGINAL "Qwen3-30B-A3B Non-Thinking") | https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507 |
| Q3T2507 | Qwen3-30B-A3B-Thinking-2507 model card, "Performance" table (has a column for the ORIGINAL "Qwen3-30B-A3B Thinking") | https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507 |
| L31MC | Meta Llama 3.1 model card, "Benchmark scores" -> "Instruction tuned models" and "Base pretrained models" tables | https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md |
| L31ED | Llama 3.1 eval details (protocols) | https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/eval_details.md |
| Q25TR | Qwen2.5 Technical Report, arXiv 2412.15115v2 | https://arxiv.org/html/2412.15115v2 - Table 4 (7B base), Table 8 (7B+ instruct) |
| G3TR | Gemma 3 Technical Report, arXiv 2503.19786v1 | https://arxiv.org/html/2503.19786v1 - Table 6 (IT, zero-shot), Table 18 (IT, more benchmarks), Table 21 (IT protocol) |
| VLLM | THIRD-PARTY (vLLM llm-compressor docs, NVFP4 sweep, BF16 baseline of Qwen/Qwen3-30B-A3B), posted 2026-08-06 | https://docs.vllm.ai/projects/llm-compressor/en/latest/research/nvfp4-sweeps/nvfp4-moe-baseline-sweep-dsikka/ |

Model cards for Qwen/Qwen3-30B-A3B, Qwen/Qwen3-8B and Qwen/Qwen3-30B-A3B-Base contain NO benchmark
numbers (they point to the blog/report). The Qwen3 blog only shows charts as images.

---

## 1. Qwen3-30B-A3B (original hybrid model, April 2025) - NON-THINKING mode  [best like-for-like targets]

Protocol (Q3TR sec 4.7): enable_thinking=False, temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5,
max output 32,768 tokens. Zero-shot chat (report does not state shots for post-trained evals).

| Model | Mode | Benchmark | Score | Protocol as stated | Source |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | non-thinking | MMLU-Redux | 84.1 | Gema et al. 2024; no further detail (version 1.0 vs 2.0 not stated) | Q3TR Table 16; also Q3I2507 (84.1, agrees) |
| Qwen3-30B-A3B | non-thinking | GPQA-Diamond | 54.8 | 10 samples per question, mean accuracy | Q3TR Table 16; Q3I2507 labels it "GPQA" = 54.8 (agrees) |
| Qwen3-30B-A3B | non-thinking | IFEval | 83.7 | strict-prompt accuracy | Q3TR Table 16; Q3I2507 "IFEval" 83.7 (agrees) |
| Qwen3-30B-A3B | non-thinking | MATH-500 | 89.8 | MATH-500 (Lightman et al.) | Q3TR Table 16 |
| Qwen3-30B-A3B | non-thinking | LiveCodeBench v5 (2024.10-2025.02) | 29.8 | official LCB prompt (non-thinking) | Q3TR Table 16 |
| Qwen3-30B-A3B | non-thinking | LiveCodeBench v6 (25.02-25.05) | 29.0 | as labeled in card | Q3I2507 |
| Qwen3-30B-A3B | non-thinking | MMLU-Pro | 69.1 | not stated in card (card recommends JSON "answer" field prompt for MCQ) | Q3I2507 only |
| Qwen3-30B-A3B | non-thinking | SuperGPQA | 42.2 | not stated | Q3I2507 |
| Qwen3-30B-A3B | non-thinking | AIME'24 / AIME'25 | 32.8 / 21.6 | 64 samples per question, mean | Q3TR Table 16 (AIME25 21.6 also in Q3I2507) |
| Qwen3-30B-A3B | non-thinking | LiveBench 2024-11-25 | 59.4 | - | Q3TR Table 16; Q3I2507 (59.4) |
| Qwen3-30B-A3B | non-thinking | Arena-Hard (v1) | 88.0 | - | Q3TR Table 16 (Q3I2507 gives Arena-Hard v2 = 24.8, different benchmark version) |
| Qwen3-30B-A3B | non-thinking | BFCL v3 | 58.6 | FC format | Q3TR Table 16; Q3I2507 (58.6) |
| Qwen3-30B-A3B | non-thinking | MMLU (plain) | MISSING | - | - |
| Qwen3-30B-A3B | non-thinking | GSM8K | MISSING | - | - |
| Qwen3-30B-A3B | non-thinking | MATH (full 5000) | MISSING | - | - |
| Qwen3-30B-A3B | non-thinking | HumanEval / MBPP / EvalPlus | MISSING | - | - |
| Qwen3-30B-A3B | non-thinking | ARC-Challenge | MISSING | - | - |

## 2. Qwen3-30B-A3B - THINKING mode

Protocol (Q3TR): temperature 0.6, top-p 0.95, top-k 20 (presence penalty only for writing tasks),
max output 32,768 (38,912 for AIME). LCB thinking prompt drops "You will not return anything except for the program".

| Model | Mode | Benchmark | Score | Protocol as stated | Source |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | thinking | MMLU-Redux | 89.5 | see above | Q3TR Table 15; Q3T2507 (89.5) |
| Qwen3-30B-A3B | thinking | GPQA-Diamond | 65.8 | 10 samples, mean | Q3TR Table 15; Q3BLOG (65.8); Q3T2507 "GPQA" 65.8 |
| Qwen3-30B-A3B | thinking | IFEval | 86.5 | strict-prompt | Q3TR Table 15; Q3T2507 (86.5) |
| Qwen3-30B-A3B | thinking | MATH-500 | 98.0 | - | Q3TR Table 15 |
| Qwen3-30B-A3B | thinking | LiveCodeBench v5 (2024.10-2025.02) | 62.6 | thinking prompt | Q3TR Table 15; Q3BLOG (62.6) |
| Qwen3-30B-A3B | thinking | LiveCodeBench v6 (25.02-25.05) | 57.4 | - | Q3T2507 |
| Qwen3-30B-A3B | thinking | MMLU-Pro | 78.5 | not stated | Q3T2507 only |
| Qwen3-30B-A3B | thinking | AIME'24 / AIME'25 | 80.4 / 70.9 | 64 samples, mean | Q3TR Table 15; Q3BLOG |
| Qwen3-30B-A3B | thinking | MMLU, GSM8K, MATH(full), HumanEval, MBPP, EvalPlus, ARC-C | MISSING | - | - |

Third-party reference only (VLLM, BF16 Qwen/Qwen3-30B-A3B, vLLM 0.28, `--reasoning-parser qwen3`, temp 0.6/top-p 0.95/top-k 20,
mean of 3 seeds, lighteval/lm-eval tasks): gsm8k_platinum_cot_llama strict-match 95.18; mmlu_pro_chat 75.41;
ifeval inst_level_strict_acc 89.33 (NOTE: instruction-level, not prompt-level); math_500 91.47; gpqa_diamond 65.32; aime25 70.83.
DISAGREEMENT: VLLM MATH-500 91.5 vs official 98.0; MMLU-Pro 75.4 vs official 78.5 (different harness/prompt/max-len).

## 3. Qwen3-30B-A3B-Base

Protocol (Q3TR sec 3.3): MMLU 5-shot; MMLU-Redux 5-shot; MMLU-Pro 5-shot CoT; GPQA 5-shot CoT (subset not stated);
GSM8K 4-shot CoT; MATH 4-shot CoT; EvalPlus 0-shot = average of HumanEval, MBPP, HumanEval+, MBPP+;
MBPP 3-shot ("MBPP-3shot"); BBH 3-shot CoT; SuperGPQA 5-shot CoT; CRUX-O 1-shot.

| Model | Mode | Benchmark | Score | Protocol | Source |
|---|---|---|---|---|---|
| Qwen3-30B-A3B-Base | base | MMLU | 81.38 | 5-shot | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | MMLU-Redux | 81.17 | 5-shot | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | MMLU-Pro | 61.49 | 5-shot CoT | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | GPQA | 43.94 | 5-shot CoT | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | GSM8K | 91.81 | 4-shot CoT | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | MATH | 59.04 | 4-shot CoT | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | EvalPlus | 71.45 | 0-shot, avg of HE/MBPP/HE+/MBPP+ | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | MBPP | 74.40 | 3-shot | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | BBH | 81.54 | 3-shot CoT | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | SuperGPQA | 35.72 | 5-shot CoT | Q3TR Table 5 |
| Qwen3-30B-A3B-Base | base | HumanEval (alone), ARC-C, IFEval, LCB | MISSING | - | - |

## 4. Qwen3-30B-A3B-Instruct-2507 / -Thinking-2507 (July 2025 refresh; separate checkpoints, NOT the hybrid model)

Listed in case the local deployment is a 2507 checkpoint. Instruct-2507 is non-thinking only; recommended
temp 0.7, top-p 0.8, top-k 20, min-p 0. Thinking-2507: output length 81,920 for reasoning/coding tasks, 32,768 otherwise.

| Model | Mode | Benchmark | Score | Source |
|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 | non-thinking only | MMLU-Pro | 78.4 | Q3I2507 |
| Qwen3-30B-A3B-Instruct-2507 | non-thinking only | MMLU-Redux | 89.3 | Q3I2507 |
| Qwen3-30B-A3B-Instruct-2507 | non-thinking only | GPQA (Diamond) | 70.4 | Q3I2507 |
| Qwen3-30B-A3B-Instruct-2507 | non-thinking only | IFEval | 84.7 | Q3I2507 |
| Qwen3-30B-A3B-Instruct-2507 | non-thinking only | LiveCodeBench v6 (25.02-25.05) | 43.2 | Q3I2507 |
| Qwen3-30B-A3B-Instruct-2507 | non-thinking only | AIME25 | 61.3 | Q3I2507 |
| Qwen3-30B-A3B-Thinking-2507 | thinking only | MMLU-Pro / MMLU-Redux / GPQA | 80.9 / 91.4 / 73.4 | Q3T2507 |
| Qwen3-30B-A3B-Thinking-2507 | thinking only | IFEval / LCB v6 / AIME25 | 88.9 / 66.0 / 85.0 | Q3T2507 |

---

## 5. Qwen3-8B (hybrid) - non-thinking and thinking

Same Qwen3 protocol as sections 1-2.

| Model | Mode | Benchmark | Score | Protocol | Source |
|---|---|---|---|---|---|
| Qwen3-8B | non-thinking | MMLU-Redux | 79.5 | - | Q3TR Table 18 |
| Qwen3-8B | non-thinking | GPQA-Diamond | 39.3 | 10 samples, mean | Q3TR Table 18 |
| Qwen3-8B | non-thinking | IFEval | 83.0 | strict-prompt | Q3TR Table 18 |
| Qwen3-8B | non-thinking | MATH-500 | 87.4 | - | Q3TR Table 18 |
| Qwen3-8B | non-thinking | LiveCodeBench v5 | 22.8 | - | Q3TR Table 18 |
| Qwen3-8B | non-thinking | AIME'24 / AIME'25 | 29.1 / 20.9 | 64 samples | Q3TR Table 18 |
| Qwen3-8B | thinking | MMLU-Redux | 87.5 | - | Q3TR Table 17 |
| Qwen3-8B | thinking | GPQA-Diamond | 62.0 | 10 samples | Q3TR Table 17 |
| Qwen3-8B | thinking | IFEval | 85.0 | strict-prompt | Q3TR Table 17 |
| Qwen3-8B | thinking | MATH-500 | 97.4 | - | Q3TR Table 17 |
| Qwen3-8B | thinking | LiveCodeBench v5 | 57.5 | - | Q3TR Table 17 |
| Qwen3-8B | thinking | AIME'24 / AIME'25 | 76.0 / 67.3 | 64 samples | Q3TR Table 17 |
| Qwen3-8B | any | MMLU, MMLU-Pro, GSM8K, MATH(full), HumanEval, MBPP, EvalPlus, ARC-C | MISSING | - | - |

Intra-report discrepancy: Q3TR Table 21 (distillation ablation, Qwen3-8B thinking) gives MATH500 97.0, LCB v5 60.3,
MMLU-Redux 88.3, GPQA-D 63.3 - an ablation checkpoint, not the released-model numbers of Table 17.

## 6. Qwen3-8B-Base

Protocol identical to section 3.

| Model | Mode | Benchmark | Score | Source |
|---|---|---|---|---|
| Qwen3-8B-Base | base | MMLU (5-shot) | 76.89 | Q3TR Table 6 |
| Qwen3-8B-Base | base | MMLU-Redux (5-shot) | 76.17 | Q3TR Table 6 |
| Qwen3-8B-Base | base | MMLU-Pro (5-shot CoT) | 56.73 | Q3TR Table 6 |
| Qwen3-8B-Base | base | GPQA (5-shot CoT) | 44.44 | Q3TR Table 6 |
| Qwen3-8B-Base | base | GSM8K (4-shot CoT) | 89.84 | Q3TR Table 6 |
| Qwen3-8B-Base | base | MATH (4-shot CoT) | 60.80 | Q3TR Table 6 |
| Qwen3-8B-Base | base | EvalPlus (0-shot avg) | 67.65 | Q3TR Table 6 |
| Qwen3-8B-Base | base | MBPP (3-shot) | 69.80 | Q3TR Table 6 |
| Qwen3-8B-Base | base | BBH (3-shot CoT) | 78.40 | Q3TR Table 6 |
| Qwen3-8B-Base | base | HumanEval alone, ARC-C | MISSING | - |

(Same table, baselines: Llama-3-8B-Base MMLU 66.60 / GSM8K 55.30 / MATH 20.50 / EvalPlus 44.13;
Qwen2.5-7B-Base MMLU 74.16 / MMLU-Redux 71.06 / MMLU-Pro 45.00 / GSM8K 85.36 / MATH 49.80 / EvalPlus 62.18.)

---

## 7. Llama-3.1-8B-Instruct (official = Meta; Qwen numbers are Qwen re-evaluations)

| Model | Mode | Benchmark | Score | Protocol as stated | Source |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | instruct | MMLU | 69.4 | 5-shot, macro_avg/acc, generate choice char, max 10 tok (micro avg 69.44) | L31MC instruct table; L31ED |
| Llama-3.1-8B-Instruct | instruct | MMLU (CoT) | 73.0 | 0-shot CoT, max 1024 tok | L31MC |
| Llama-3.1-8B-Instruct | instruct | MMLU-Pro (CoT) | 48.3 | 5-shot CoT, macro_avg (micro 47.0) | L31MC; L31ED |
| Llama-3.1-8B-Instruct | instruct | IFEval | 80.4 | AVERAGE of prompt-level and instruction-level, strict and loose (NOT strict-prompt) | L31MC; L31ED |
| Llama-3.1-8B-Instruct | instruct | ARC-Challenge | 83.4 | 0-shot, generate choice char, max 100 tok | L31MC; L31ED |
| Llama-3.1-8B-Instruct | instruct | GPQA | 30.4 | 0-shot, exact match, MAIN set (not Diamond) | L31MC; L31ED |
| Llama-3.1-8B-Instruct | instruct | HumanEval | 72.6 | 0-shot pass@1, max 1024 tok | L31MC; L31ED |
| Llama-3.1-8B-Instruct | instruct | MBPP EvalPlus (base) | 72.8 | 0-shot pass@1 | L31MC ("MBPP ++ base version"); L31ED |
| Llama-3.1-8B-Instruct | instruct | GSM8K (CoT) | 84.5 | 8-shot CoT, em_maj1@1 | L31MC; L31ED |
| Llama-3.1-8B-Instruct | instruct | MATH (CoT) | 51.9 | 0-shot CoT, full MATH, sympy + judge equality, max 5120 tok | L31MC; L31ED |
| Llama-3.1-8B-Instruct | instruct | MMLU-Redux | 61.7 | Qwen3 protocol | Q3TR Table 18 |
| Llama-3.1-8B-Instruct | instruct | MMLU-Redux | 67.2 | Qwen2.5 protocol | Q25TR Table 8 |
| Llama-3.1-8B-Instruct | instruct | GPQA-Diamond | 32.8 | 10 samples | Q3TR Table 18 (Q25TR Table 8 "GPQA" also 32.8) |
| Llama-3.1-8B-Instruct | instruct | IFEval strict-prompt | 75.0 | strict-prompt | Q3TR Table 18 |
| Llama-3.1-8B-Instruct | instruct | IFEval strict-prompt | 75.9 | strict-prompt | Q25TR Table 8 |
| Llama-3.1-8B-Instruct | instruct | MATH-500 | 54.8 | - | Q3TR Table 18 |
| Llama-3.1-8B-Instruct | instruct | LiveCodeBench v5 | 10.8 | - | Q3TR Table 18 |
| Llama-3.1-8B-Instruct | instruct | LiveCodeBench 2305-2409 | 8.3 | - | Q25TR Table 8 |
| Llama-3.1-8B-Instruct | instruct | MBPP | 69.6 | - | Q25TR Table 8 |
| Llama-3.1-8B-Instruct | instruct | HumanEval / GSM8K / MATH | 72.6 / 84.5 / 51.9 | (copied Meta values) | Q25TR Table 8 |
| Llama-3.1-8B-Instruct | instruct | MMLU-Pro | 48.3 | (copied Meta value) | Q25TR Table 8 |
| Llama-3.1-8B (base) | base | MMLU / MMLU-Pro (CoT) / ARC-C | 66.7 / 37.1 / 79.7 | 5-shot acc_char / 5-shot CoT / 25-shot acc_char | L31MC base table |

DISAGREEMENTS: IFEval 80.4 (Meta, 4-metric average) vs 75.0/75.9 (strict-prompt) - metric difference.
MMLU-Redux 61.7 (Qwen3) vs 67.2 (Qwen2.5) - same model, different Qwen harness. GPQA 30.4 (main set) vs 32.8 (Diamond).

## 8. Qwen2.5-7B-Instruct

Protocol (Q25TR 5.2.1): IFEval = strict-prompt; LiveCodeBench 2305-2409; shots not stated.

| Model | Mode | Benchmark | Score | Source |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | instruct | MMLU-Pro | 56.3 | Q25TR Table 8 |
| Qwen2.5-7B-Instruct | instruct | MMLU-Redux | 75.4 | Q25TR Table 8; Q3TR Table 18 (75.4, agrees) |
| Qwen2.5-7B-Instruct | instruct | GPQA / GPQA-Diamond | 36.4 | Q25TR Table 8; Q3TR Table 18 (36.4, agrees) |
| Qwen2.5-7B-Instruct | instruct | MATH (full) | 75.5 | Q25TR Table 8 |
| Qwen2.5-7B-Instruct | instruct | MATH-500 | 77.6 | Q3TR Table 18 |
| Qwen2.5-7B-Instruct | instruct | GSM8K | 91.6 | Q25TR Table 8 |
| Qwen2.5-7B-Instruct | instruct | HumanEval | 84.8 | Q25TR Table 8 |
| Qwen2.5-7B-Instruct | instruct | MBPP | 79.2 | Q25TR Table 8 |
| Qwen2.5-7B-Instruct | instruct | IFEval strict-prompt | 71.2 | Q25TR Table 8; Q3TR Table 18 (71.2, agrees) |
| Qwen2.5-7B-Instruct | instruct | LiveCodeBench 2305-2409 | 28.7 | Q25TR Table 8 |
| Qwen2.5-7B-Instruct | instruct | LiveCodeBench v5 | 14.4 | Q3TR Table 18 |
| Qwen2.5-7B-Instruct | instruct | MMLU (plain), ARC-C | MISSING (instruct) | - |
| Qwen2.5-7B (base) | base | MMLU 5-shot / ARC-C 25-shot / GSM8K 4-shot / HumanEval 0-shot / MBPP 0-shot | 74.2 / 63.7 / 85.4 / 57.9 / 74.9 | Q25TR Table 4 |

## 9. Gemma 3 12B IT and Gemma 2 9B IT (Google official = G3TR)

Protocol (G3TR Table 21): all IT evals sampling, 0-shot except MBPP 3-shot; LiveCodeBench = average over 8 samples, CoT;
GSM8K and GPQA Diamond CoT; IFEval "Accuracy" (prompt/instruction level not specified). Table 6 is zero-shot.

| Model | Mode | Benchmark | Score | Source |
|---|---|---|---|---|
| Gemma-3-12B-IT | instruct | MMLU (0-shot) | 71.9 | G3TR Table 18 |
| Gemma-3-12B-IT | instruct | MMLU-Pro | 60.6 | G3TR Table 6 |
| Gemma-3-12B-IT | instruct | GPQA Diamond | 40.9 | G3TR Table 6; Q3TR Table 18 (40.9, agrees) |
| Gemma-3-12B-IT | instruct | MATH | 83.8 | G3TR Tables 6, 18 |
| Gemma-3-12B-IT | instruct | MATH-500 | 85.6 | Q3TR Table 18 |
| Gemma-3-12B-IT | instruct | GSM8K (0-shot CoT) | 94.4 | G3TR Table 18 |
| Gemma-3-12B-IT | instruct | HumanEval (0-shot pass@1) | 85.4 | G3TR Table 18 |
| Gemma-3-12B-IT | instruct | MBPP (3-shot pass@1) | 73.0 | G3TR Table 18 |
| Gemma-3-12B-IT | instruct | IFEval | 88.9 | G3TR Table 18 |
| Gemma-3-12B-IT | instruct | IFEval strict-prompt | 80.2 | Q3TR Table 18 |
| Gemma-3-12B-IT | instruct | LiveCodeBench | 24.6 (Table 6) / 32.0 (Table 18) | G3TR - two different values in the same report |
| Gemma-3-12B-IT | instruct | LiveCodeBench v5 | 25.7 | Q3TR Table 18 |
| Gemma-3-12B-IT | instruct | MMLU-Redux | 77.8 | Q3TR Table 18 |
| Gemma-2-9B-IT | instruct | MMLU / MMLU-Pro / GPQA-D | 71.3 / 46.8 / 28.8 | G3TR Tables 18, 6 |
| Gemma-2-9B-IT | instruct | GSM8K / MATH / HumanEval / MBPP / IFEval | 88.1 / 49.4 / 40.2 / 59.2 / 88.4 | G3TR Table 18 |
| Gemma-2-9B-IT | instruct | MMLU-Redux / GPQA / MATH / GSM8K / HumanEval / MBPP / IFEval / LCB 2305-2409 | 72.8 / 32.8 / 44.3 / 76.7 / 68.9 / 74.9 / 70.1 / 18.9 | Q25TR Table 8 (Qwen re-eval) |

DISAGREEMENTS: Gemma-3-12B IFEval 88.9 (Google) vs 80.2 (Qwen strict-prompt). Gemma-2-9B HumanEval 40.2 (Google) vs
68.9 (Qwen2.5 report) and GSM8K 88.1 vs 76.7 - large harness differences. Ministral 8B not collected (no official
instruct numbers on these benchmarks found in a parseable primary source).

---

## Protocol notes

- Qwen3 post-trained evals (Q3TR 4.7): thinking temp 0.6/top-p 0.95/top-k 20; non-thinking temp 0.7/top-p 0.8/top-k 20/presence
  penalty 1.5; max output 32,768 (AIME 38,912). GPQA-Diamond: 10 samples/question averaged. AIME: 64 samples averaged.
  IFEval: strict-prompt accuracy. LiveCodeBench: v5 window 2024.10-2025.02; non-thinking uses the official LCB prompt.
  MMLU-Redux cited as Gema et al. 2024 - no shots/version/prompt given (MMLU-Redux 1.0 = 30 subjects x 100 = 3,000 Qs;
  2.0 = 57 subjects x 100 = 5,700 Qs). Multilingual sets subsampled to 10%.
- Qwen3 model cards' benchmarking advice: math prompts add "Please reason step by step, and put your final answer within \boxed{}.";
  MCQ prompts add: Please show your choice in the `answer` field with only the choice letter, e.g., `"answer": "C"`.
- Qwen3 base evals (Q3TR 3.3): MMLU 5-shot, MMLU-Redux 5-shot, MMLU-Pro 5-shot CoT, GPQA 5-shot CoT, GSM8K 4-shot CoT, MATH 4-shot CoT,
  EvalPlus 0-shot (avg HumanEval/MBPP/HumanEval+/MBPP+), MBPP 3-shot, BBH 3-shot CoT. These are base-model protocols and are NOT
  comparable to a chat-template evaluation of the post-trained model.
- Non-thinking official benchmarks for Qwen3-30B-A3B that we can reproduce locally: MMLU-Redux (84.1), GPQA-Diamond (54.8),
  IFEval strict-prompt (83.7), MATH-500 (89.8), LiveCodeBench v5 (29.8) [all Q3TR Table 16], MMLU-Pro (69.1, Q3I2507 only).
  GSM8K, HumanEval, MBPP, ARC-C and plain MMLU have NO official post-trained Qwen3-30B-A3B number; for these, only the 8B-class
  baselines (Llama/Gemma/Qwen2.5 official) and our own BF16-vs-quant delta are usable.
- Architecture (Q3BLOG table, Qwen3-30B-A3B-Base card): 48 layers, 128 experts total, 8 activated per token, 30.5B total / 3.3B active.
  All published numbers use the trained top-8 routing. No official numbers exist for reduced expert counts (e.g. top-6) or
  for quantized checkpoints; any such run must be compared against its own BF16/top-8 baseline under the same harness.
- IFEval metric matters: strict-prompt (Qwen) < 4-metric average (Meta) < instruction-level strict (vLLM third-party). Always report
  prompt_level_strict_acc for comparison with Qwen tables.
- Sampling: Qwen numbers are sampled (not greedy) and some are averages of several samples; expect +-1-2 pts noise on small sets
  (GPQA-D 198 Qs, IFEval 541, MATH-500 500).

## Dataset sources (checked 2026-12-30 with small requests)

HF repo gating from https://huggingface.co/api/datasets/<id>. datasets-server `/splits` worked anonymously for all
non-gated sets; `/rows` worked but returned HTTP 429 (rate limit) when called rapidly - space requests ~5 s apart.
Row URL form: https://datasets-server.huggingface.co/rows?dataset=<id>&config=<config>&split=<split>&offset=0&length=100

| Benchmark | Plain JSON/JSONL source | HF datasets-server (config / split / rows) | Gated? |
|---|---|---|---|
| MMLU-Redux 2.0 | no JSON/CSV in repo (arrow only per subject) -> use datasets-server | edinburgh-dawg/mmlu-redux-2.0, config = subject name (57), split test, 100 rows each; fields question, choices, answer, error_type, source, correct_answer, potential_reason | no |
| MMLU-Redux 1.0 | per-subject CSV, e.g. https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux/resolve/main/anatomy/test.csv (some subjects only arrow) | edinburgh-dawg/mmlu-redux, 30 subject configs, split test, 100 rows each | no |
| MATH-500 | https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl (also https://raw.githubusercontent.com/openai/prm800k/main/prm800k/math_splits/test.jsonl) | HuggingFaceH4/MATH-500, default/test, 500 rows; problem, solution, answer, subject, level, unique_id | no |
| GSM8K | https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl | openai/gsm8k, main/test, 1319 rows; question, answer (HF files are parquet) | no |
| ARC-Challenge | https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip (zip; contents not inspected) | allenai/ai2_arc, ARC-Challenge/test, 1172 rows; id, question, choices, answerKey (HF files parquet) | no |
| HumanEval | https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz (gzipped JSONL) | openai/openai_humaneval, openai_humaneval/test, 164 rows | no |
| HumanEval+ | https://huggingface.co/datasets/evalplus/humanevalplus/resolve/main/test.jsonl | evalplus/humanevalplus, default/test, 164 rows | no |
| MBPP+ | (parquet only in HF repo) | evalplus/mbppplus, default/test, 378 rows | no |
| GPQA-Diamond | official: https://huggingface.co/datasets/Idavidrein/gpqa gpqa_diamond.csv (401 without token) or GitHub https://github.com/idavidrein/gpqa/raw/main/dataset.zip (password-protected zip; password is given in the repo README) | official repo NOT accessible via datasets-server without auth. Unofficial mirror fingertap/GPQA-Diamond default/test 198 rows (only question, answer fields; not verified against official) | YES (gated=auto: accept terms on HF, agree not to publish examples) |
| IFEval | https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl or https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/data/input_data.jsonl (541 lines) | google/IFEval, default/train, 541 rows; key, prompt, instruction_id_list, kwargs | no |
| IFEval checker (official) | https://github.com/google-research/google-research/tree/master/instruction_following_eval : evaluation_main.py, instructions.py, instructions_registry.py, instructions_util.py; requirements: absl, langdetect, nltk, immutabledict. Input = JSONL of {"prompt","response"}; outputs strict and loose, prompt- and instruction-level | - | no |
| MMLU-Pro | (parquet only) | TIGER-Lab/MMLU-Pro | no |
