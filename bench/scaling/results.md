# model.py output (generated)

Fitted: eff=0.667 (of spec VRAM BW), ov=0.656, T0=1.97 ms/step at 48 layers, Ttok=1.58 ms per extra verify token (at 48 layers), beta_live=4.73
Calibration error: RMS 0.15%, max 0.26% over 12 runs (5 free parameters)
Part-11-only fit predicting Part 7: +0.2%, -0.1%, -0.3%, -0.2%, -0.3%, -0.2%
Sensitivity refit Ttok=0: RMS 2.85% (eff 0.516, ov 0.81, T0 0.00, Ttok 0.00, beta 3.45)
Sensitivity refit ov=0: RMS 0.30% (eff 0.648, ov 0.00, T0 2.21, Ttok 1.67, beta 7.25)
Sensitivity refit ov=0.9: RMS 1.36% (eff 0.530, ov 0.90, T0 0.00, Ttok 1.07, beta 3.45)
Hit curve 1-(1-f)^beta: trace main beta=7.25 (RMSE 1.0 pt), diverse beta=5.52 (RMSE 2.7 pt); live fit beta=4.73 -> hit at f=0.42: 92.4% (measured live lookup hit 89.9%)
beta base 4.73; pessimistic 3.61; alpha base 0.67, pessimistic 0.85
Unified-memory eff from published points: gpu 0.58, spark 0.79, strix 0.52, apple 0.50
CPU expert-compute eff (ktransformers R1 point): 0.48 of theoretical RAM BW
Check: PRO 6000 gpt-oss-120b predicted 217 tok/s with 3050-fitted eff/T0 (published 196.3)
Check: 8x H200 DeepSeek-R1 FP8 no-spec step 5.0 ms (202 tok/s); InferenceX best per-token latency 5.7 ms

| run | measured | predicted | err % |
|---|---:|---:|---:|
| k1 top8 no draft | 67.0 | 67.0 | -0.0 |
| d1 c5347 | 93.5 | 93.5 | -0.0 |
| d2 c5347 | 89.5 | 89.7 | +0.2 |
| d2 c4579 tune | 83.7 | 83.6 | -0.1 |
| d2 c4835 tune | 85.6 | 85.8 | +0.2 |
| d2 c5091 tune | 88.1 | 87.9 | -0.3 |
| d2 c4900 p7 | 85.4 | 85.5 | +0.2 |
| d2 c5150 p7 | 87.5 | 87.5 | -0.0 |
| d2 c5400 p7 | 89.4 | 89.2 | -0.2 |
| d2 c5600 p7 | 90.5 | 90.5 | -0.0 |
| d2 c5800 p7 | 91.7 | 91.6 | -0.1 |
| d2 c6000 p7 | 92.6 | 92.7 | +0.1 |

## Per model and quant (4k context; base = measured Leader accept, beta live, alpha 0.67)

### gpt-oss-120b / MXFP4 (native): 65.2 GB, experts 61 GB at 4.24 bit (13.2 MB each), dense in VRAM 3.2 GB, read/token 5.1 GB
KV GB at 4k/32k/128k: 0.16 / 1.21 / 4.84
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 172 tok/s (d=1, hit 94%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 172 tok/s (d=1, hit 94%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3060 12GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [multi-GPU, not built]: $5,616, 133 tok/s (d=2, hit 99%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 172 tok/s (d=1, hit 94%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 172 tok/s (d=1, hit 94%)
- [base] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 121 tok/s (d=1)
- [base] Baseline >=100 no drafter: 8x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $9,736, 100 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 442 tok/s (d=0)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 90 | 33; $10k 172 | 145; $20k 172 | 203; $40k 172 | 234
- [base] context on that GDX box (no drafter at 4k: 149 tok/s): 4k 172 tok/s, cache 26.8 GB, hit 94%; 32k 155 tok/s, cache 25.8 GB, hit 93%; 128k 115 tok/s, cache 22.1 GB, hit 88%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 187 tok/s (d=2, hit 93%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [CPU miss path, not built]: $4,956, 101 tok/s (d=2, hit 82%)
- [opt] GDX any (incl. multi-GPU) >=100: RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [CPU miss path, not built]: $4,956, 101 tok/s (d=2, hit 82%)
- [opt] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 187 tok/s (d=2, hit 93%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 187 tok/s (d=2, hit 93%)
- [opt] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 134 tok/s (d=2)
- [opt] Baseline >=100 no drafter: 8x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $9,736, 100 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 473 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k 101 | 37; $10k 187 | 176; $20k 187 | 236; $40k 187 | 271
- [opt] context on that GDX box (no drafter at 4k: 149 tok/s): 4k 187 tok/s, cache 26.4 GB, hit 93%; 32k 172 tok/s, cache 25.4 GB, hit 92%; 128k 135 tok/s, cache 21.7 GB, hit 88%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 145 tok/s (d=1, hit 88%)
- [pess] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 145 tok/s (d=1, hit 88%)
- [pess] GDX any (incl. multi-GPU) >=100: 4x RTX 3060 12GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [multi-GPU, not built]: $5,616, 125 tok/s (d=1, hit 97%)
- [pess] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 145 tok/s (d=1, hit 88%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 151 tok/s (d=1, hit 88%)
- [pess] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 115 tok/s (d=1)
- [pess] Baseline >=100 no drafter: 8x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $9,736, 100 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 442 tok/s (d=0)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k 76 | 30; $10k 145 | 140; $20k 151 | 199; $40k 151 | 229
- [pess] context on that GDX box (no drafter at 4k: 134 tok/s): 4k 145 tok/s, cache 26.8 GB, hit 88%; 32k 132 tok/s, cache 25.8 GB, hit 86%; 128k 99 tok/s, cache 22.1 GB, hit 80%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 173 tok/s (d=1, hit 99%)
- [altfit] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [CPU miss path, not built]: $4,956, 101 tok/s (d=1, hit 93%)
- [altfit] GDX any (incl. multi-GPU) >=100: RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [CPU miss path, not built]: $4,956, 101 tok/s (d=1, hit 93%)
- [altfit] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 173 tok/s (d=1, hit 99%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 173 tok/s (d=1, hit 99%)
- [altfit] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 119 tok/s (d=1)
- [altfit] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 149 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 409 tok/s (d=0)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k 101 | 33; $10k 173 | 141; $20k 173 | 195; $40k 173 | 224
- [altfit] context on that GDX box (no drafter at 4k: 148 tok/s): 4k 173 tok/s, cache 26.8 GB, hit 99%; 32k 155 tok/s, cache 25.8 GB, hit 98%; 128k 113 tok/s, cache 22.1 GB, hit 96%

### Qwen3-Next-80B-A3B / UD-Q4_K_XL: 46.1 GB, experts 43 GB at 4.49 bit (1.8 MB each), dense in VRAM 2.5 GB, read/token 3.4 GB
KV GB at 4k/32k/128k: 0.14 / 0.84 / 3.26
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 141 tok/s (d=1, hit 94%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 141 tok/s (d=1, hit 94%)
- [base] GDX any (incl. multi-GPU) >=100: 2x RTX 4060 Ti 16GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM [multi-GPU, not built]: $4,048, 102 tok/s (d=2, hit 99%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 226 tok/s (d=1, hit 99%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 226 tok/s (d=1, hit 99%)
- [base] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 157 tok/s (d=1)
- [base] Baseline >=100 no drafter: Mac Studio M5 Ultra 96GB: $6,799, 127 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 347 tok/s (d=0)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 141 | 51; $10k 226 | 157; $20k 226 | 229; $40k 226 | 229
- [base] context on that GDX box (no drafter at 4k: 117 tok/s): 4k 141 tok/s, cache 19.6 GB, hit 94%; 32k 127 tok/s, cache 18.9 GB, hit 93%; 128k 96 tok/s, cache 16.5 GB, hit 90%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 158 tok/s (d=2, hit 94%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 158 tok/s (d=2, hit 94%)
- [opt] GDX any (incl. multi-GPU) >=100: 2x RTX 3060 12GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM [multi-GPU, not built; CPU miss path, not built]: $3,768, 116 tok/s (d=3, hit 92%)
- [opt] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 245 tok/s (d=2, hit 99%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 245 tok/s (d=2, hit 99%)
- [opt] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 176 tok/s (d=2)
- [opt] Baseline >=100 no drafter: Mac Studio M5 Ultra 96GB: $6,799, 127 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 379 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k 158 | 59; $10k 245 | 182; $20k 245 | 253; $40k 245 | 253
- [opt] context on that GDX box (no drafter at 4k: 117 tok/s): 4k 158 tok/s, cache 19.4 GB, hit 94%; 32k 145 tok/s, cache 18.7 GB, hit 93%; 128k 114 tok/s, cache 16.3 GB, hit 89%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 121 tok/s (d=1, hit 89%)
- [pess] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 121 tok/s (d=1, hit 89%)
- [pess] GDX any (incl. multi-GPU) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 121 tok/s (d=1, hit 89%)
- [pess] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 214 tok/s (d=1, hit 97%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 214 tok/s (d=1, hit 97%)
- [pess] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 153 tok/s (d=1)
- [pess] Baseline >=100 no drafter: Mac Studio M5 Ultra 96GB: $6,799, 127 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 347 tok/s (d=0)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k 124 | 47; $10k 214 | 153; $20k 214 | 225; $40k 214 | 225
- [pess] context on that GDX box (no drafter at 4k: 106 tok/s): 4k 121 tok/s, cache 19.6 GB, hit 89%; 32k 109 tok/s, cache 18.9 GB, hit 87%; 128k 81 tok/s, cache 16.5 GB, hit 82%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 142 tok/s (d=1, hit 99%)
- [altfit] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 142 tok/s (d=1, hit 99%)
- [altfit] GDX any (incl. multi-GPU) >=100: 2x RTX 3060 12GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM [multi-GPU, not built; CPU miss path, not built]: $3,768, 103 tok/s (d=2, hit 98%)
- [altfit] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 216 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 216 tok/s (d=1, hit 100%)
- [altfit] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 152 tok/s (d=1)
- [altfit] Baseline >=100 no drafter: Mac Studio M5 Ultra 96GB: $6,799, 123 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 326 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k 142 | 50; $10k 216 | 152; $20k 216 | 217; $40k 216 | 217
- [altfit] context on that GDX box (no drafter at 4k: 116 tok/s): 4k 142 tok/s, cache 19.6 GB, hit 99%; 32k 127 tok/s, cache 18.9 GB, hit 98%; 128k 94 tok/s, cache 16.5 GB, hit 97%

### Qwen3-Next-80B-A3B / UD-Q3_K_XL: 35.6 GB, experts 33 GB at 3.40 bit (1.3 MB each), dense in VRAM 2.5 GB, read/token 3.2 GB
KV GB at 4k/32k/128k: 0.14 / 0.84 / 3.26
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 165 tok/s (d=1, hit 99%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 165 tok/s (d=1, hit 99%)
- [base] GDX any (incl. multi-GPU) >=100: 2x RTX 3060 12GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM [multi-GPU, not built]: $3,768, 119 tok/s (d=2, hit 98%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 238 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 238 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 4x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4: $6,376, 147 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4: $6,376, 108 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 348 tok/s (d=0)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 165 | 55; $10k 238 | 191; $20k 238 | 238; $40k 238 | 238
- [base] context on that GDX box (no drafter at 4k: 134 tok/s): 4k 165 tok/s, cache 19.6 GB, hit 99%; 32k 148 tok/s, cache 18.9 GB, hit 98%; 128k 112 tok/s, cache 16.5 GB, hit 96%

### Qwen3-Next-80B-A3B / UD-Q2_K_XL: 30.1 GB, experts 27 GB at 2.83 bit (1.1 MB each), dense in VRAM 2.5 GB, read/token 3.1 GB
KV GB at 4k/32k/128k: 0.14 / 0.84 / 3.26
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 48 GB RAM: $4,116, 173 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 48 GB RAM: $4,116, 173 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: 2x RTX 3060 12GB (used) + AM5 (Ryzen 9 9950X) + 48 GB RAM [multi-GPU, not built]: $3,496, 127 tok/s (d=2, hit 99%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 48 GB RAM: $8,116, 243 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 48 GB RAM: $8,116, 243 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 4x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4: $6,376, 150 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4: $6,376, 109 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 349 tok/s (d=0)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 173 | 58; $10k 243 | 194; $20k 243 | 243; $40k 243 | 243
- [base] context on that GDX box (no drafter at 4k: 140 tok/s): 4k 173 tok/s, cache 19.6 GB, hit 100%; 32k 155 tok/s, cache 18.9 GB, hit 100%; 128k 118 tok/s, cache 16.5 GB, hit 99%

### GLM-4.5-Air / UD-Q4_K_XL: 67.7 GB, experts 62 GB at 4.98 bit (10.8 MB each), dense in VRAM 5.2 GB, read/token 9.1 GB
KV GB at 4k/32k/128k: 0.77 / 6.17 / 24.70
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: 2x RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM [multi-GPU, not built]: $6,832, 103 tok/s (d=1, hit 99%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 93 tok/s (d=1, hit 90%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 98 tok/s (d=1, hit 90%)
- [base] Baseline >=100 with drafter: 8x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $9,736, 101 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 105 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 337 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 46 | 18; $10k 93 | 101; $20k 98 | 141; $40k 98 | 169
- [base] context on that GDX box (no drafter at 4k: 79 tok/s): 4k 93 tok/s, cache 24.1 GB, hit 90%; 32k 65 tok/s, cache 18.7 GB, hit 82%; 128k no fit
- [opt] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 105 tok/s (d=2, hit 90%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 105 tok/s (d=2, hit 90%)
- [opt] GDX any (incl. multi-GPU) >=100: 2x RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM [multi-GPU, not built]: $6,832, 120 tok/s (d=3, hit 99%)
- [opt] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 105 tok/s (d=2, hit 90%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 113 tok/s (d=2, hit 90%)
- [opt] Baseline >=100 with drafter: 8x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $9,736, 125 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 105 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 368 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k 53 | 21; $10k 105 | 125; $20k 113 | 169; $40k 113 | 201
- [opt] context on that GDX box (no drafter at 4k: 79 tok/s): 4k 105 tok/s, cache 23.7 GB, hit 90%; 32k 76 tok/s, cache 18.3 GB, hit 81%; 128k no fit
- [pess] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [pess] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [pess] GDX any (incl. multi-GPU) >=100: 4x RTX 5070 Ti 16GB + EPYC 7003 (used, DDR4) + 96 GB RAM [multi-GPU, not built]: $10,656, 130 tok/s (d=1, hit 100%)
- [pess] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 71 tok/s (d=1, hit 83%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 86 tok/s (d=1, hit 83%)
- [pess] Baseline >=100 with drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 133 tok/s (d=1)
- [pess] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 105 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 335 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k 38 | 16; $10k 71 | 97; $20k 86 | 137; $40k 86 | 166
- [pess] context on that GDX box (no drafter at 4k: 69 tok/s): 4k 71 tok/s, cache 24.1 GB, hit 83%; 32k 46 tok/s, cache 19.0 GB, hit 73%; 128k no fit
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [altfit] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 102 tok/s (d=1, hit 97%)
- [altfit] GDX any (incl. multi-GPU) >=100: 2x RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM [multi-GPU, not built]: $6,832, 104 tok/s (d=1, hit 100%)
- [altfit] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 93 tok/s (d=1, hit 97%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 102 tok/s (d=1, hit 97%)
- [altfit] Baseline >=100 with drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 132 tok/s (d=2)
- [altfit] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 101 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 317 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k 54 | 18; $10k 97 | 98; $20k 102 | 136; $40k 102 | 163
- [altfit] context on that GDX box (no drafter at 4k: 81 tok/s): 4k 102 tok/s, cache 24.1 GB, hit 97%; 32k 79 tok/s, cache 18.7 GB, hit 93%; 128k no fit

### GLM-4.5-Air / UD-Q3_K_XL: 54.8 GB, experts 49 GB at 3.95 bit (8.5 MB each), dense in VRAM 5.2 GB, read/token 8.3 GB
KV GB at 4k/32k/128k: 0.77 / 6.17 / 24.70
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 117 tok/s (d=1, hit 96%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 117 tok/s (d=1, hit 96%)
- [base] GDX any (incl. multi-GPU) >=100: 2x RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM [multi-GPU, not built]: $6,832, 117 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 117 tok/s (d=1, hit 96%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 117 tok/s (d=1, hit 96%)
- [base] Baseline >=100 with drafter: 8x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $9,736, 105 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 109 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 341 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 59 | 20; $10k 117 | 105; $20k 117 | 147; $40k 117 | 173
- [base] context on that GDX box (no drafter at 4k: 97 tok/s): 4k 117 tok/s, cache 24.1 GB, hit 96%; 32k 82 tok/s, cache 18.7 GB, hit 90%; 128k no fit

### GLM-4.5-Air / UD-Q2_K_XL: 47.4 GB, experts 42 GB at 3.35 bit (7.3 MB each), dense in VRAM 5.2 GB, read/token 7.8 GB
KV GB at 4k/32k/128k: 0.77 / 6.17 / 24.70
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 131 tok/s (d=1, hit 98%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 131 tok/s (d=1, hit 98%)
- [base] GDX any (incl. multi-GPU) >=100: 2x RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM [multi-GPU, not built]: $6,288, 122 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 131 tok/s (d=1, hit 98%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 131 tok/s (d=1, hit 98%)
- [base] Baseline >=100 with drafter: 4x RTX 5060 Ti 16GB + used EPYC 7003, 256 GB DDR4: $8,376, 108 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 111 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 343 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 68 | 22; $10k 131 | 108; $20k 131 | 170; $40k 131 | 176
- [base] context on that GDX box (no drafter at 4k: 107 tok/s): 4k 131 tok/s, cache 24.1 GB, hit 98%; 32k 93 tok/s, cache 18.7 GB, hit 94%; 128k no fit

### Qwen3.5-122B-A10B / UD-Q4_K_XL: 77.0 GB, experts 73 GB at 5.03 bit (5.9 MB each), dense in VRAM 3.6 GB, read/token 5.9 GB
KV GB at 4k/32k/128k: 0.18 / 0.88 / 3.30
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 127 tok/s (d=1, hit 88%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 127 tok/s (d=1, hit 88%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3060 12GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [multi-GPU, not built]: $5,616, 106 tok/s (d=2, hit 97%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 127 tok/s (d=1, hit 88%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 131 tok/s (d=1, hit 88%)
- [base] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 103 tok/s (d=1)
- [base] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 121 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 338 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 68 | 29; $10k 127 | 115; $20k 131 | 165; $40k 131 | 188
- [base] context on that GDX box (no drafter at 4k: 112 tok/s): 4k 127 tok/s, cache 26.4 GB, hit 88%; 32k 120 tok/s, cache 25.7 GB, hit 87%; 128k 100 tok/s, cache 23.3 GB, hit 84%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 137 tok/s (d=2, hit 87%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 137 tok/s (d=2, hit 87%)
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX 3060 12GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [multi-GPU, not built]: $5,616, 122 tok/s (d=3, hit 97%)
- [opt] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 137 tok/s (d=2, hit 87%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 144 tok/s (d=2, hit 87%)
- [opt] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 112 tok/s (d=2)
- [opt] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 121 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 368 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k 76 | 32; $10k 137 | 140; $20k 144 | 188; $40k 144 | 213
- [opt] context on that GDX box (no drafter at 4k: 112 tok/s): 4k 137 tok/s, cache 25.9 GB, hit 87%; 32k 130 tok/s, cache 25.2 GB, hit 87%; 128k 112 tok/s, cache 22.8 GB, hit 83%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [pess] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 117 tok/s (d=1, hit 80%)
- [pess] GDX any (incl. multi-GPU) >=100: 2x RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM [multi-GPU, not built]: $6,832, 108 tok/s (d=1, hit 95%)
- [pess] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 98 tok/s (d=0, hit 81%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 117 tok/s (d=1, hit 80%)
- [pess] Baseline >=100 with drafter: 8x RTX 3060 12GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $9,736, 111 tok/s (d=2)
- [pess] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 121 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 337 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k 57 | 26; $10k 98 | 111; $20k 117 | 159; $40k 117 | 184
- [pess] context on that GDX box (no drafter at 4k: 102 tok/s): 4k 117 tok/s, cache 26.4 GB, hit 80%; 32k 111 tok/s, cache 25.7 GB, hit 79%; 128k 95 tok/s, cache 23.3 GB, hit 75%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 124 tok/s (d=1, hit 96%)
- [altfit] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 124 tok/s (d=1, hit 96%)
- [altfit] GDX any (incl. multi-GPU) >=100: 4x RTX 3060 12GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [multi-GPU, not built]: $5,616, 104 tok/s (d=2, hit 99%)
- [altfit] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 124 tok/s (d=1, hit 96%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 96 GB RAM [CPU miss path, not built]: $14,240, 134 tok/s (d=1, hit 96%)
- [altfit] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 101 tok/s (d=1)
- [altfit] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 117 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 317 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k 78 | 28; $10k 127 | 111; $20k 134 | 158; $40k 134 | 180
- [altfit] context on that GDX box (no drafter at 4k: 109 tok/s): 4k 124 tok/s, cache 26.4 GB, hit 96%; 32k 116 tok/s, cache 25.7 GB, hit 96%; 128k 94 tok/s, cache 23.3 GB, hit 94%

### Qwen3.5-122B-A10B / UD-Q3_K_XL: 57.0 GB, experts 53 GB at 3.65 bit (4.3 MB each), dense in VRAM 3.6 GB, read/token 5.3 GB
KV GB at 4k/32k/128k: 0.18 / 0.88 / 3.30
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 167 tok/s (d=1, hit 96%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 167 tok/s (d=1, hit 96%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3060 12GB (used) + EPYC 7003 (used, DDR4) + 96 GB RAM [multi-GPU, not built]: $5,616, 118 tok/s (d=2, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 167 tok/s (d=1, hit 96%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 96 GB RAM: $8,932, 167 tok/s (d=1, hit 96%)
- [base] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 114 tok/s (d=1)
- [base] Baseline >=100 no drafter: 4x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4: $11,416, 125 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 340 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 91 | 33; $10k 167 | 130; $20k 167 | 197; $40k 167 | 197
- [base] context on that GDX box (no drafter at 4k: 143 tok/s): 4k 167 tok/s, cache 26.5 GB, hit 96%; 32k 156 tok/s, cache 25.7 GB, hit 96%; 128k 128 tok/s, cache 23.3 GB, hit 94%

### Qwen3.5-122B-A10B / UD-Q2_K_XL: 41.8 GB, experts 38 GB at 2.60 bit (3.1 MB each), dense in VRAM 3.6 GB, read/token 4.8 GB
KV GB at 4k/32k/128k: 0.18 / 0.88 / 3.30
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 117 tok/s (d=1, hit 96%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 117 tok/s (d=1, hit 96%)
- [base] GDX any (incl. multi-GPU) >=100: RTX 3090 24GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $4,388, 117 tok/s (d=1, hit 96%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 192 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 64 GB RAM: $8,388, 192 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: Mac Studio M5 Ultra 96GB: $6,799, 125 tok/s (d=1)
- [base] Baseline >=100 no drafter: 2x RTX 3090 24GB (used) + AM5 x8/x8, 96 GB DDR5: $6,832, 127 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 343 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 117 | 38; $10k 192 | 162; $20k 192 | 205; $40k 192 | 205
- [base] context on that GDX box (no drafter at 4k: 94 tok/s): 4k 117 tok/s, cache 18.5 GB, hit 96%; 32k 107 tok/s, cache 17.8 GB, hit 95%; 128k 84 tok/s, cache 15.3 GB, hit 92%

### MiniMax-M2 / UD-Q4_K_XL: 131.6 GB, experts 129 GB at 4.58 bit (8.1 MB each), dense in VRAM 2.5 GB, read/token 6.6 GB
KV GB at 4k/32k/128k: 1.04 / 8.32 / 33.29
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 124 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 124 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 120 tok/s (d=1, hit 99%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 125 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 125 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 106 tok/s (d=2)
- [base] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 122 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 266 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 22 | -; $10k 52 | -; $20k 125 | 106; $40k 125 | 145
- [base] context on that GDX box (no drafter at 4k: 110 tok/s): 4k 124 tok/s, cache 90.7 GB, hit 100%; 32k 85 tok/s, cache 83.4 GB, hit 99%; 128k 41 tok/s, cache 58.4 GB, hit 94%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 135 tok/s (d=2, hit 100%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 135 tok/s (d=2, hit 100%)
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 142 tok/s (d=3, hit 99%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 136 tok/s (d=2, hit 100%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 136 tok/s (d=2, hit 100%)
- [opt] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 132 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 122 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 290 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k 24 | -; $10k 59 | -; $20k 136 | 132; $40k 136 | 164
- [opt] context on that GDX box (no drafter at 4k: 110 tok/s): 4k 135 tok/s, cache 90.2 GB, hit 100%; 32k 101 tok/s, cache 82.9 GB, hit 99%; 128k 52 tok/s, cache 58.0 GB, hit 94%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 111 tok/s (d=1, hit 99%)
- [pess] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 111 tok/s (d=1, hit 99%)
- [pess] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 114 tok/s (d=1, hit 98%)
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 115 tok/s (d=1, hit 99%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 115 tok/s (d=1, hit 99%)
- [pess] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 104 tok/s (d=2)
- [pess] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 122 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 265 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k 19 | -; $10k 41 | -; $20k 115 | 104; $40k 115 | 141
- [pess] context on that GDX box (no drafter at 4k: 104 tok/s): 4k 111 tok/s, cache 90.7 GB, hit 99%; 32k 75 tok/s, cache 83.4 GB, hit 98%; 128k 34 tok/s, cache 58.4 GB, hit 89%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 120 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 120 tok/s (d=1, hit 100%)
- [altfit] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 117 tok/s (d=1, hit 100%)
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 120 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 120 tok/s (d=1, hit 100%)
- [altfit] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 102 tok/s (d=2)
- [altfit] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 116 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 250 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k 23 | -; $10k 67 | -; $20k 120 | 102; $40k 120 | 139
- [altfit] context on that GDX box (no drafter at 4k: 106 tok/s): 4k 120 tok/s, cache 90.7 GB, hit 100%; 32k 84 tok/s, cache 83.4 GB, hit 100%; 128k 41 tok/s, cache 58.4 GB, hit 99%

### MiniMax-M2 / UD-Q3_K_XL: 101.5 GB, experts 99 GB at 3.51 bit (6.2 MB each), dense in VRAM 2.5 GB, read/token 5.6 GB
KV GB at 4k/32k/128k: 1.04 / 8.32 / 33.29
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 128 GB RAM: $18,508, 140 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 128 GB RAM: $18,508, 140 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: 2x RTX 4090 24GB (used) + EPYC 7003 (used, DDR4) + 128 GB RAM [multi-GPU, not built]: $10,208, 101 tok/s (d=1, hit 92%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 128 GB RAM: $18,876, 140 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 128 GB RAM: $18,876, 140 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 108 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x RTX 5090 32GB (used) + used EPYC 7003, 256 GB DDR4: $27,416, 112 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 269 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 28 | 25; $10k 74 | 38; $20k 140 | 108; $40k 140 | 154
- [base] context on that GDX box (no drafter at 4k: 123 tok/s): 4k 140 tok/s, cache 90.7 GB, hit 100%; 32k 94 tok/s, cache 83.4 GB, hit 100%; 128k 47 tok/s, cache 58.4 GB, hit 99%

### MiniMax-M2 / UD-Q2_K_XL: 85.8 GB, experts 83 GB at 2.95 bit (5.2 MB each), dense in VRAM 2.5 GB, read/token 5.1 GB
KV GB at 4k/32k/128k: 1.04 / 8.32 / 33.29
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 128 GB RAM: $9,476, 104 tok/s (d=1, hit 84%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 128 GB RAM: $9,476, 104 tok/s (d=1, hit 84%)
- [base] GDX any (incl. multi-GPU) >=100: 2x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 128 GB RAM [multi-GPU, not built]: $7,008, 113 tok/s (d=1, hit 96%)
- [base] GDX as built, fastest <= $25k: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 128 GB RAM: $9,476, 104 tok/s (d=1, hit 84%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX 5090 32GB (used) + EPYC 9175F (SP5) + 128 GB RAM [CPU miss path, not built]: $15,520, 111 tok/s (d=1, hit 84%)
- [base] Baseline >=100 with drafter: 1x RTX PRO 6000 96GB + AM5, 64 GB DDR5: $17,788, 147 tok/s (d=1)
- [base] Baseline >=100 no drafter: 1x RTX PRO 6000 96GB + AM5, 64 GB DDR5: $17,788, 130 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 270 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 33 | 27; $10k 104 | 41; $20k 111 | 147; $40k 111 | 158
- [base] context on that GDX box (no drafter at 4k: 94 tok/s): 4k 104 tok/s, cache 26.7 GB, hit 84%; 32k 65 tok/s, cache 19.4 GB, hit 72%; 128k no fit

### Qwen3-235B-A22B / UD-Q4_K_XL: 134.3 GB, experts 129 GB at 4.54 bit (10.7 MB each), dense in VRAM 5.1 GB, read/token 13.1 GB
KV GB at 4k/32k/128k: 0.79 / 6.31 / 25.23
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 128 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 128 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 128 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 72 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 72 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 121 tok/s (d=1)
- [base] Baseline >=100 no drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 102 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 177 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 11 | -; $10k 27 | -; $20k 72 | 69; $40k 72 | 90
- [base] context on that GDX box (no drafter at 4k: 122 tok/s): 4k 128 tok/s, cache 133.3 GB, hit 100%; 32k 114 tok/s, cache 127.8 GB, hit 100%; 128k 82 tok/s, cache 108.9 GB, hit 100%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 139 tok/s (d=1, hit 100%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 139 tok/s (d=1, hit 100%)
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $27,112, 109 tok/s (d=3, hit 100%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 81 tok/s (d=2, hit 100%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 81 tok/s (d=2, hit 100%)
- [opt] Baseline >=100 with drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 103 tok/s (d=2)
- [opt] Baseline >=100 no drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 102 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 194 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k 12 | -; $10k 30 | -; $20k 81 | 87; $40k 81 | 103
- [opt] context on that GDX box (no drafter at 4k: 122 tok/s): 4k 139 tok/s, cache 132.9 GB, hit 100%; 32k 127 tok/s, cache 127.4 GB, hit 100%; 128k 99 tok/s, cache 108.5 GB, hit 100%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 124 tok/s (d=1, hit 100%)
- [pess] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 124 tok/s (d=1, hit 100%)
- [pess] GDX any (incl. multi-GPU) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 124 tok/s (d=1, hit 100%)
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 65 tok/s (d=1, hit 98%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 65 tok/s (d=1, hit 98%)
- [pess] Baseline >=100 with drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 119 tok/s (d=1)
- [pess] Baseline >=100 no drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 102 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 176 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k 9 | -; $10k 21 | -; $20k 65 | 67; $40k 65 | 86
- [pess] context on that GDX box (no drafter at 4k: 122 tok/s): 4k 124 tok/s, cache 133.3 GB, hit 100%; 32k 110 tok/s, cache 127.8 GB, hit 100%; 128k 79 tok/s, cache 108.9 GB, hit 100%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 121 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 121 tok/s (d=1, hit 100%)
- [altfit] GDX any (incl. multi-GPU) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 121 tok/s (d=1, hit 100%)
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 70 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 70 tok/s (d=1, hit 100%)
- [altfit] Baseline >=100 with drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 115 tok/s (d=1)
- [altfit] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 156 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 166 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k 12 | -; $10k 34 | -; $20k 70 | 67; $40k 70 | 86
- [altfit] context on that GDX box (no drafter at 4k: 114 tok/s): 4k 121 tok/s, cache 133.3 GB, hit 100%; 32k 108 tok/s, cache 127.8 GB, hit 100%; 128k 78 tok/s, cache 108.9 GB, hit 100%

### Qwen3-235B-A22B / UD-Q3_K_XL: 104.2 GB, experts 99 GB at 3.48 bit (8.2 MB each), dense in VRAM 5.1 GB, read/token 11.2 GB
KV GB at 4k/32k/128k: 0.79 / 6.31 / 25.23
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: not reachable
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 128 GB RAM: $18,876, 83 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 128 GB RAM: $18,876, 83 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 1x H200 NVL 141GB + AM5, 64 GB DDR5: $42,788, 138 tok/s (d=1)
- [base] Baseline >=100 no drafter: 1x H200 NVL 141GB + AM5, 64 GB DDR5: $42,788, 131 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 179 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 14 | -; $10k 39 | 21; $20k 83 | 70; $40k 83 | 96
- [base] context on that GDX box (no drafter at 4k: 72 tok/s): 4k 83 tok/s, cache 88.3 GB, hit 100%; 32k 68 tok/s, cache 82.8 GB, hit 100%; 128k 44 tok/s, cache 63.9 GB, hit 99%

### Qwen3-235B-A22B / UD-Q2_K_XL: 88.8 GB, experts 83 GB at 2.93 bit (6.9 MB each), dense in VRAM 5.1 GB, read/token 10.3 GB
KV GB at 4k/32k/128k: 0.79 / 6.31 / 25.23
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: not reachable
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 128 GB RAM: $18,876, 88 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 128 GB RAM: $18,876, 88 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 1x H200 NVL 141GB + AM5, 64 GB DDR5: $42,788, 144 tok/s (d=1)
- [base] Baseline >=100 no drafter: 1x H200 NVL 141GB + AM5, 64 GB DDR5: $42,788, 137 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 181 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 17 | 15; $10k 51 | 23; $20k 88 | 71; $40k 88 | 100
- [base] context on that GDX box (no drafter at 4k: 76 tok/s): 4k 88 tok/s, cache 88.3 GB, hit 100%; 32k 71 tok/s, cache 82.8 GB, hit 100%; 128k 46 tok/s, cache 63.9 GB, hit 100%

### DeepSeek-V4-Flash / FP4+FP8 (native): 159.6 GB, experts 153 GB at 4.41 bit (13.9 MB each), dense in VRAM 6.5 GB, read/token 10.0 GB
KV GB at 4k/32k/128k: 0.03 / 0.23 / 0.91
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 111 tok/s (d=1, hit 98%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 111 tok/s (d=1, hit 98%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 135 tok/s (d=2, hit 98%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 116 tok/s (d=1, hit 98%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 116 tok/s (d=1, hit 98%)
- [base] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 137 tok/s (d=2)
- [base] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 130 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 356 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 20 | -; $10k 47 | -; $20k 116 | 137; $40k 116 | 162
- [base] context on that GDX box (no drafter at 4k: 91 tok/s): 4k 111 tok/s, cache 87.6 GB, hit 98%; 32k 109 tok/s, cache 87.4 GB, hit 98%; 128k 105 tok/s, cache 86.7 GB, hit 98%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 127 tok/s (d=2, hit 98%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 127 tok/s (d=2, hit 98%)
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 163 tok/s (d=3, hit 97%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 133 tok/s (d=2, hit 98%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 133 tok/s (d=2, hit 98%)
- [opt] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 172 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 130 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 388 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k 23 | -; $10k 54 | -; $20k 133 | 172; $40k 133 | 188
- [opt] context on that GDX box (no drafter at 4k: 91 tok/s): 4k 127 tok/s, cache 87.2 GB, hit 98%; 32k 126 tok/s, cache 87.0 GB, hit 98%; 128k 122 tok/s, cache 86.4 GB, hit 98%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 102 tok/s (d=1, hit 95%)
- [pess] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 102 tok/s (d=1, hit 95%)
- [pess] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 123 tok/s (d=1, hit 94%)
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 102 tok/s (d=1, hit 95%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 102 tok/s (d=1, hit 95%)
- [pess] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 134 tok/s (d=2)
- [pess] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 130 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 354 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k 18 | -; $10k 39 | -; $20k 102 | 134; $40k 102 | 157
- [pess] context on that GDX box (no drafter at 4k: 89 tok/s): 4k 102 tok/s, cache 87.6 GB, hit 95%; 32k 101 tok/s, cache 87.4 GB, hit 95%; 128k 97 tok/s, cache 86.7 GB, hit 95%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 113 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 113 tok/s (d=1, hit 100%)
- [altfit] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 134 tok/s (d=2, hit 100%)
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 115 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 115 tok/s (d=1, hit 100%)
- [altfit] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 133 tok/s (d=2)
- [altfit] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 124 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 335 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k 20 | -; $10k 58 | -; $20k 115 | 133; $40k 115 | 155
- [altfit] context on that GDX box (no drafter at 4k: 91 tok/s): 4k 113 tok/s, cache 87.6 GB, hit 100%; 32k 111 tok/s, cache 87.4 GB, hit 100%; 128k 107 tok/s, cache 86.7 GB, hit 100%

### DeepSeek-V4-Flash / UD-Q3_K_XL: 129.4 GB, experts 125 GB at 3.60 bit (11.3 MB each), dense in VRAM 4.4 GB, read/token 7.4 GB
KV GB at 4k/32k/128k: 0.03 / 0.23 / 0.91
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 147 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 147 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 157 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 148 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 148 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 144 tok/s (d=2)
- [base] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 152 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 365 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 26 | -; $10k 68 | -; $20k 148 | 144; $40k 148 | 184
- [base] context on that GDX box (no drafter at 4k: 124 tok/s): 4k 147 tok/s, cache 89.6 GB, hit 100%; 32k 145 tok/s, cache 89.4 GB, hit 100%; 128k 138 tok/s, cache 88.8 GB, hit 100%

### DeepSeek-V4-Flash / UD-Q2_K_XL: 96.8 GB, experts 92 GB at 2.66 bit (8.4 MB each), dense in VRAM 4.4 GB, read/token 6.6 GB
KV GB at 4k/32k/128k: 0.03 / 0.23 / 0.91
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 128 GB RAM: $9,476, 110 tok/s (d=1, hit 79%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX 5090 32GB (used) + AM5 (Ryzen 9 9950X) + 128 GB RAM: $9,476, 110 tok/s (d=1, hit 79%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3060 12GB (used) + EPYC 7003 (used, DDR4) + 128 GB RAM [multi-GPU, not built]: $5,768, 102 tok/s (d=2, hit 91%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 128 GB RAM: $18,876, 164 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 128 GB RAM: $18,876, 164 tok/s (d=1, hit 100%)
- [base] Baseline >=100 with drafter: 8x RTX 4060 Ti 16GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $10,856, 113 tok/s (d=2)
- [base] Baseline >=100 no drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 100 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 369 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 34 | 27; $10k 110 | 42; $20k 164 | 147; $40k 164 | 195
- [base] context on that GDX box (no drafter at 4k: 96 tok/s): 4k 110 tok/s, cache 25.7 GB, hit 79%; 32k 109 tok/s, cache 25.5 GB, hit 78%; 128k 103 tok/s, cache 24.8 GB, hit 77%

### GLM-4.5 / UD-Q4_K_XL: 204.4 GB, experts 192 GB at 4.57 bit (13.5 MB each), dense in VRAM 11.8 GB, read/token 21.4 GB
KV GB at 4k/32k/128k: 1.54 / 12.35 / 49.39
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $46,052, 101 tok/s (d=1, hit 99%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $46,052, 101 tok/s (d=1, hit 99%)
- [base] GDX any (incl. multi-GPU) >=100: H200 NVL 141GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $46,052, 101 tok/s (d=1, hit 99%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 44 tok/s (d=1, hit 92%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 44 tok/s (d=1, hit 92%)
- [base] Baseline >=100 with drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 111 tok/s (d=1)
- [base] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 163 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 173 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 15 | -; $20k 39 | 31; $40k 45 | 31
- [base] context on that GDX box (no drafter at 4k: 88 tok/s): 4k 101 tok/s, cache 125.6 GB, hit 99%; 32k 81 tok/s, cache 114.8 GB, hit 99%; 128k 44 tok/s, cache 77.8 GB, hit 91%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 108 tok/s (d=2, hit 99%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 108 tok/s (d=2, hit 99%)
- [opt] GDX any (incl. multi-GPU) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 108 tok/s (d=2, hit 99%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 50 tok/s (d=2, hit 92%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 50 tok/s (d=2, hit 92%)
- [opt] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 102 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 163 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 189 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 17 | -; $20k 46 | 37; $40k 54 | 37
- [opt] context on that GDX box (no drafter at 4k: 85 tok/s): 4k 108 tok/s, cache 125.2 GB, hit 99%; 32k 89 tok/s, cache 114.3 GB, hit 99%; 128k 37 tok/s, cache 77.3 GB, hit 91%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [pess] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [pess] GDX any (incl. multi-GPU) >=100: not reachable
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 35 tok/s (d=1, hit 86%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 35 tok/s (d=1, hit 86%)
- [pess] Baseline >=100 with drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 108 tok/s (d=1)
- [pess] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 163 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 172 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 13 | -; $20k 31 | 29; $40k 40 | 29
- [pess] context on that GDX box (no drafter at 4k: 31 tok/s): 4k 35 tok/s, cache 80.6 GB, hit 86%; 32k 26 tok/s, cache 69.8 GB, hit 80%; 128k 10 tok/s, cache 33.2 GB, hit 50%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [altfit] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [altfit] GDX any (incl. multi-GPU) >=100: not reachable
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 44 tok/s (d=1, hit 98%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 256 GB RAM [CPU miss path, not built]: $19,116, 45 tok/s (d=1, hit 98%)
- [altfit] Baseline >=100 with drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 105 tok/s (d=1)
- [altfit] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 151 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 163 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 17 | -; $20k 45 | 31; $40k 47 | 31
- [altfit] context on that GDX box (no drafter at 4k: 36 tok/s): 4k 44 tok/s, cache 80.6 GB, hit 98%; 32k 32 tok/s, cache 69.8 GB, hit 96%; 128k 12 tok/s, cache 32.8 GB, hit 74%

### GLM-4.5 / UD-Q3_K_XL: 158.7 GB, experts 146 GB at 3.48 bit (10.3 MB each), dense in VRAM 11.8 GB, read/token 19.2 GB
KV GB at 4k/32k/128k: 1.54 / 12.35 / 49.39
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 113 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 113 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 113 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 56 tok/s (d=1, hit 98%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 56 tok/s (d=1, hit 98%)
- [base] Baseline >=100 with drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 115 tok/s (d=1)
- [base] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 165 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 176 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 20 | -; $20k 56 | 67; $40k 56 | 79
- [base] context on that GDX box (no drafter at 4k: 98 tok/s): 4k 113 tok/s, cache 125.7 GB, hit 100%; 32k 92 tok/s, cache 114.9 GB, hit 100%; 128k 52 tok/s, cache 77.8 GB, hit 97%

### GLM-4.5 / UD-Q2_K_XL: 135.2 GB, experts 123 GB at 2.92 bit (8.6 MB each), dense in VRAM 11.8 GB, read/token 18.0 GB
KV GB at 4k/32k/128k: 1.54 / 12.35 / 49.39
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 117 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 117 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $43,812, 117 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 63 tok/s (d=1, hit 99%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 63 tok/s (d=1, hit 99%)
- [base] Baseline >=100 with drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 117 tok/s (d=1)
- [base] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 166 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 177 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 25 | -; $20k 63 | 68; $40k 63 | 82
- [base] context on that GDX box (no drafter at 4k: 101 tok/s): 4k 117 tok/s, cache 125.7 GB, hit 100%; 32k 95 tok/s, cache 114.9 GB, hit 100%; 128k 59 tok/s, cache 77.8 GB, hit 99%

### Llama-4-Maverick / UD-Q4_K_XL: 232.1 GB, experts 222 GB at 4.59 bit (72.2 MB each), dense in VRAM 9.6 GB, read/token 11.3 GB
KV GB at 4k/32k/128k: 1.40 / 2.81 / 7.64
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 190 tok/s (d=1, hit 98%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 9175F (SP5) + 256 GB RAM [CPU miss path, not built]: $30,040, 101 tok/s (d=2, hit 89%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $11,416, 120 tok/s (d=2, hit 87%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 98 tok/s (d=2, hit 89%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 98 tok/s (d=2, hit 89%)
- [base] Baseline >=100 with drafter: 8x RTX 5090 32GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $51,816, 137 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 118 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 322 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 55 | -; $20k 92 | -; $40k 101 | 66
- [base] context on that GDX box (no drafter at 4k: 158 tok/s): 4k 190 tok/s, cache 128.0 GB, hit 98%; 32k 180 tok/s, cache 126.6 GB, hit 98%; 128k 153 tok/s, cache 121.8 GB, hit 98%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $19,116, 102 tok/s (d=3, hit 89%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 256 GB RAM [CPU miss path, not built]: $19,116, 108 tok/s (d=3, hit 89%)
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $11,416, 144 tok/s (d=3, hit 87%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 114 tok/s (d=3, hit 89%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 114 tok/s (d=3, hit 89%)
- [opt] Baseline >=100 with drafter: 8x RTX 5090 32GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $51,816, 173 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 118 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 350 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 64 | -; $20k 108 | -; $40k 118 | 78
- [opt] context on that GDX box (no drafter at 4k: 67 tok/s): 4k 102 tok/s, cache 82.3 GB, hit 89%; 32k 97 tok/s, cache 80.9 GB, hit 88%; 128k 84 tok/s, cache 76.1 GB, hit 86%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 166 tok/s (d=1, hit 96%)
- [pess] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 166 tok/s (d=1, hit 96%)
- [pess] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $11,416, 108 tok/s (d=2, hit 79%)
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 86 tok/s (d=1, hit 82%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 86 tok/s (d=1, hit 82%)
- [pess] Baseline >=100 with drafter: 8x RTX 5090 32GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $51,816, 136 tok/s (d=2)
- [pess] Baseline >=100 no drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 118 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 321 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 49 | -; $20k 80 | -; $40k 92 | 63
- [pess] context on that GDX box (no drafter at 4k: 144 tok/s): 4k 166 tok/s, cache 128.0 GB, hit 96%; 32k 158 tok/s, cache 126.6 GB, hit 95%; 128k 134 tok/s, cache 121.8 GB, hit 94%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 189 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 9175F (SP5) + 256 GB RAM [CPU miss path, not built]: $30,040, 101 tok/s (d=2, hit 97%)
- [altfit] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $11,416, 116 tok/s (d=2, hit 96%)
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 96 tok/s (d=2, hit 97%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 256 GB RAM [CPU miss path, not built]: $19,116, 98 tok/s (d=2, hit 97%)
- [altfit] Baseline >=100 with drafter: 8x RTX 5090 32GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $51,816, 133 tok/s (d=2)
- [altfit] Baseline >=100 no drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 114 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 302 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 60 | -; $20k 98 | -; $40k 101 | 65
- [altfit] context on that GDX box (no drafter at 4k: 156 tok/s): 4k 189 tok/s, cache 128.0 GB, hit 100%; 32k 179 tok/s, cache 126.6 GB, hit 100%; 128k 153 tok/s, cache 121.8 GB, hit 100%

### Llama-4-Maverick / UD-Q3_K_XL: 179.6 GB, experts 169 GB at 3.50 bit (55.1 MB each), dense in VRAM 9.6 GB, read/token 10.9 GB
KV GB at 4k/32k/128k: 1.40 / 2.81 / 7.64
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $19,116, 107 tok/s (d=2, hit 96%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $19,116, 107 tok/s (d=2, hit 96%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $11,416, 130 tok/s (d=2, hit 95%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 111 tok/s (d=2, hit 96%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 111 tok/s (d=2, hit 96%)
- [base] Baseline >=100 with drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 150 tok/s (d=2)
- [base] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 111 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 323 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 18 | -; $10k 67 | -; $20k 107 | 69; $40k 111 | 150
- [base] context on that GDX box (no drafter at 4k: 77 tok/s): 4k 107 tok/s, cache 83.0 GB, hit 96%; 32k 100 tok/s, cache 81.6 GB, hit 96%; 128k 83 tok/s, cache 76.8 GB, hit 94%

### Llama-4-Maverick / UD-Q2_K_XL: 152.7 GB, experts 142 GB at 2.95 bit (46.4 MB each), dense in VRAM 9.6 GB, read/token 10.7 GB
KV GB at 4k/32k/128k: 1.40 / 2.81 / 7.64
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 115 tok/s (d=2, hit 98%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 192 GB RAM: $18,812, 115 tok/s (d=2, hit 98%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 192 GB RAM [multi-GPU, not built]: $11,112, 134 tok/s (d=2, hit 98%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 116 tok/s (d=2, hit 98%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 192 GB RAM: $19,964, 116 tok/s (d=2, hit 98%)
- [base] Baseline >=100 with drafter: 8x RTX 3090 24GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $19,816, 127 tok/s (d=2)
- [base] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 112 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 324 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 29 | -; $10k 75 | -; $20k 116 | 127; $40k 116 | 152
- [base] context on that GDX box (no drafter at 4k: 81 tok/s): 4k 115 tok/s, cache 83.0 GB, hit 98%; 32k 108 tok/s, cache 81.6 GB, hit 98%; 128k 88 tok/s, cache 76.8 GB, hit 97%

### Qwen3.5-397B-A17B / UD-Q4_K_XL: 245.3 GB, experts 238 GB at 4.93 bit (7.8 MB each), dense in VRAM 6.5 GB, read/token 11.2 GB
KV GB at 4k/32k/128k: 0.22 / 1.10 / 4.12
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $44,724, 147 tok/s (d=1, hit 98%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $44,724, 147 tok/s (d=1, hit 98%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 7003 (used, DDR4) + 384 GB RAM [multi-GPU, not built]: $28,024, 120 tok/s (d=1, hit 96%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 49 tok/s (d=1, hit 89%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 67 tok/s (d=1, hit 89%)
- [base] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 135 tok/s (d=1)
- [base] Baseline >=100 no drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 104 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 267 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 24 | -; $20k 67 | -; $40k 80 | 59
- [base] context on that GDX box (no drafter at 4k: 135 tok/s): 4k 147 tok/s, cache 132.4 GB, hit 98%; 32k 143 tok/s, cache 131.5 GB, hit 98%; 128k 129 tok/s, cache 128.5 GB, hit 97%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $44,724, 159 tok/s (d=2, hit 98%)
- [opt] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $44,724, 159 tok/s (d=2, hit 98%)
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 384 GB RAM [multi-GPU, not built]: $12,024, 100 tok/s (d=3, hit 86%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 52 tok/s (d=2, hit 88%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 76 tok/s (d=2, hit 88%)
- [opt] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 160 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 104 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 290 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 27 | -; $20k 76 | -; $40k 91 | 67
- [opt] context on that GDX box (no drafter at 4k: 135 tok/s): 4k 159 tok/s, cache 131.7 GB, hit 98%; 32k 155 tok/s, cache 130.8 GB, hit 98%; 128k 143 tok/s, cache 127.8 GB, hit 97%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $44,724, 100 tok/s (d=0, hit 95%)
- [pess] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $44,724, 113 tok/s (d=1, hit 95%)
- [pess] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 7003 (used, DDR4) + 384 GB RAM [multi-GPU, not built]: $28,024, 104 tok/s (d=1, hit 91%)
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 28 tok/s (d=0, hit 81%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 52 tok/s (d=1, hit 81%)
- [pess] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 132 tok/s (d=1)
- [pess] Baseline >=100 no drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 104 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 265 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 21 | -; $20k 52 | -; $40k 70 | 56
- [pess] context on that GDX box (no drafter at 4k: 100 tok/s): 4k 100 tok/s, cache 132.7 GB, hit 95%; 32k 97 tok/s, cache 131.8 GB, hit 95%; 128k 88 tok/s, cache 128.8 GB, hit 94%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $44,724, 159 tok/s (d=1, hit 100%)
- [altfit] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $44,724, 159 tok/s (d=1, hit 100%)
- [altfit] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 7003 (used, DDR4) + 384 GB RAM [multi-GPU, not built]: $28,024, 122 tok/s (d=1, hit 99%)
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 60 tok/s (d=1, hit 96%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 79 tok/s (d=1, hit 96%)
- [altfit] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 130 tok/s (d=1)
- [altfit] Baseline >=100 no drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 143 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 250 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 26 | -; $20k 79 | -; $40k 84 | 58
- [altfit] context on that GDX box (no drafter at 4k: 144 tok/s): 4k 159 tok/s, cache 132.4 GB, hit 100%; 32k 154 tok/s, cache 131.5 GB, hit 100%; 128k 139 tok/s, cache 128.5 GB, hit 100%

### Qwen3.5-397B-A17B / UD-Q3_K_XL: 178.7 GB, experts 171 GB at 3.55 bit (5.6 MB each), dense in VRAM 6.5 GB, read/token 9.9 GB
KV GB at 4k/32k/128k: 0.22 / 1.10 / 4.12
- [base] GDX as built (1 GPU, PCIe misses) >=100: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 103 tok/s (d=1, hit 97%)
- [base] GDX 1 GPU incl. CPU miss path >=100: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 103 tok/s (d=1, hit 97%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 3090 24GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $11,416, 108 tok/s (d=2, hit 96%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 103 tok/s (d=1, hit 97%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 103 tok/s (d=1, hit 97%)
- [base] Baseline >=100 with drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 137 tok/s (d=1)
- [base] Baseline >=100 no drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 110 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 270 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 20 | -; $10k 44 | -; $20k 96 | 71; $40k 103 | 137
- [base] context on that GDX box (no drafter at 4k: 85 tok/s): 4k 103 tok/s, cache 87.4 GB, hit 97%; 32k 99 tok/s, cache 86.5 GB, hit 96%; 128k 85 tok/s, cache 83.5 GB, hit 96%

### Qwen3-Coder-480B-A35B / UD-Q4_K_XL: 275.6 GB, experts 267 GB at 4.57 bit (26.9 MB each), dense in VRAM 7.7 GB, read/token 21.0 GB
KV GB at 4k/32k/128k: 1.04 / 8.32 / 33.29
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: 2x H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM [multi-GPU, not built]: $80,024, 139 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 13 tok/s (d=1, hit 84%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 29 tok/s (d=1, hit 84%)
- [base] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 104 tok/s (d=1)
- [base] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 108 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 237 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 9 | -; $20k 29 | -; $40k 40 | 31
- [base] context on that GDX box (no drafter at 4k: 12 tok/s): 4k 13 tok/s, cache 85.2 GB, hit 84%; 32k 11 tok/s, cache 77.9 GB, hit 80%; 128k 6 tok/s, cache 52.9 GB, hit 65%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [opt] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 9175F (SP5) + 384 GB RAM [CPU miss path, not built]: $60,160, 101 tok/s (d=2, hit 96%)
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 9175F (SP5) + 384 GB RAM [multi-GPU, not built]: $43,460, 105 tok/s (d=3, hit 92%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 15 tok/s (d=2, hit 83%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 32 tok/s (d=2, hit 83%)
- [opt] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 124 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 108 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 258 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 10 | -; $20k 32 | -; $40k 46 | 35
- [opt] context on that GDX box (no drafter at 4k: 77 tok/s): 4k 101 tok/s, cache 129.6 GB, hit 96%; 32k 90 tok/s, cache 122.3 GB, hit 94%; 128k 63 tok/s, cache 97.3 GB, hit 88%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [pess] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [pess] GDX any (incl. multi-GPU) >=100: 2x H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM [multi-GPU, not built]: $80,024, 134 tok/s (d=1, hit 100%)
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 8 tok/s (d=0, hit 75%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 21 tok/s (d=1, hit 75%)
- [pess] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 101 tok/s (d=1)
- [pess] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 108 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 233 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 8 | -; $20k 21 | -; $40k 32 | 28
- [pess] context on that GDX box (no drafter at 4k: 8 tok/s): 4k 8 tok/s, cache 85.7 GB, hit 75%; 32k 7 tok/s, cache 78.4 GB, hit 71%; 128k 4 tok/s, cache 53.4 GB, hit 55%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [altfit] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [altfit] GDX any (incl. multi-GPU) >=100: 2x H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM [multi-GPU, not built]: $80,024, 133 tok/s (d=1, hit 100%)
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 21 tok/s (d=1, hit 94%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 39 tok/s (d=1, hit 94%)
- [altfit] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 101 tok/s (d=1)
- [altfit] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 104 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 223 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 10 | -; $20k 39 | -; $40k 46 | 30
- [altfit] context on that GDX box (no drafter at 4k: 19 tok/s): 4k 21 tok/s, cache 85.2 GB, hit 94%; 32k 16 tok/s, cache 77.9 GB, hit 92%; 128k 8 tok/s, cache 52.9 GB, hit 80%

### Qwen3-Coder-480B-A35B / UD-Q3_K_XL: 212.7 GB, experts 204 GB at 3.49 bit (20.6 MB each), dense in VRAM 7.7 GB, read/token 17.9 GB
KV GB at 4k/32k/128k: 1.04 / 8.32 / 33.29
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 116 tok/s (d=1, hit 99%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 116 tok/s (d=1, hit 99%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $27,416, 103 tok/s (d=1, hit 98%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 49 tok/s (d=1, hit 92%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 49 tok/s (d=1, hit 92%)
- [base] Baseline >=100 with drafter: 8x RTX 5090 32GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $51,816, 102 tok/s (d=2)
- [base] Baseline >=100 no drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 125 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 244 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 8 | -; $10k 16 | -; $20k 45 | 36; $40k 53 | 36
- [base] context on that GDX box (no drafter at 4k: 105 tok/s): 4k 116 tok/s, cache 130.2 GB, hit 99%; 32k 95 tok/s, cache 122.9 GB, hit 99%; 128k 53 tok/s, cache 98.0 GB, hit 95%

### Qwen3-Coder-480B-A35B / UD-Q2_K_XL: 180.3 GB, experts 172 GB at 2.94 bit (17.3 MB each), dense in VRAM 7.7 GB, read/token 16.3 GB
KV GB at 4k/32k/128k: 1.04 / 8.32 / 33.29
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 138 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 138 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $27,416, 113 tok/s (d=1, hit 99%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 62 tok/s (d=1, hit 96%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 62 tok/s (d=1, hit 96%)
- [base] Baseline >=100 with drafter: 2x RTX PRO 6000 96GB + AM5 x8/x8, 96 GB DDR5: $33,632, 100 tok/s (d=1)
- [base] Baseline >=100 no drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 129 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 247 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 9 | -; $10k 20 | -; $20k 56 | 40; $40k 62 | 100
- [base] context on that GDX box (no drafter at 4k: 124 tok/s): 4k 138 tok/s, cache 130.2 GB, hit 100%; 32k 115 tok/s, cache 123.0 GB, hit 100%; 128k 69 tok/s, cache 98.0 GB, hit 98%

### DeepSeek-V3/R1 / UD-Q4_K_XL: 386.9 GB, experts 375 GB at 4.59 bit (25.3 MB each), dense in VRAM 11.1 GB, read/token 22.8 GB
KV GB at 4k/32k/128k: 0.29 / 2.30 / 9.21
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [multi-GPU, not built]: $66,232, 105 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM: $20,332, 8 tok/s (d=1, hit 69%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [CPU miss path, not built]: $20,332, 22 tok/s (d=1, hit 69%)
- [base] Baseline >=100 with drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 140 tok/s (d=1)
- [base] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 109 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 240 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 9 | -; $20k 11 | -; $40k 24 | 30
- [base] context on that GDX box (no drafter at 4k: 7 tok/s): 4k 8 tok/s, cache 82.4 GB, hit 69%; 32k 8 tok/s, cache 80.4 GB, hit 68%; 128k 7 tok/s, cache 73.5 GB, hit 64%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [opt] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [multi-GPU, not built]: $66,232, 127 tok/s (d=3, hit 100%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM: $20,332, 9 tok/s (d=2, hit 69%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [CPU miss path, not built]: $20,332, 25 tok/s (d=2, hit 69%)
- [opt] Baseline >=100 with drafter: 8x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4, x8 risers: $127,016, 126 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 109 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 261 tok/s (d=1)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 11 | -; $20k 13 | -; $40k 28 | 36
- [opt] context on that GDX box (no drafter at 4k: 7 tok/s): 4k 9 tok/s, cache 81.9 GB, hit 69%; 32k 9 tok/s, cache 79.9 GB, hit 68%; 128k 8 tok/s, cache 72.9 GB, hit 64%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [pess] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [pess] GDX any (incl. multi-GPU) >=100: 4x RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [multi-GPU, not built]: $66,232, 102 tok/s (d=1, hit 100%)
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM: $20,332, 6 tok/s (d=0, hit 59%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [CPU miss path, not built]: $20,332, 17 tok/s (d=1, hit 59%)
- [pess] Baseline >=100 with drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 138 tok/s (d=1)
- [pess] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 109 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 236 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 8 | -; $20k 10 | -; $40k 19 | 28
- [pess] context on that GDX box (no drafter at 4k: 6 tok/s): 4k 6 tok/s, cache 83.0 GB, hit 59%; 32k 5 tok/s, cache 81.0 GB, hit 58%; 128k 5 tok/s, cache 74.1 GB, hit 55%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [altfit] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [altfit] GDX any (incl. multi-GPU) >=100: 4x RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [multi-GPU, not built]: $66,232, 101 tok/s (d=1, hit 100%)
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM: $20,332, 12 tok/s (d=1, hit 83%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [CPU miss path, not built]: $20,332, 29 tok/s (d=1, hit 83%)
- [altfit] Baseline >=100 with drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 134 tok/s (d=1)
- [altfit] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 105 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 226 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 10 | -; $20k 12 | -; $40k 32 | 30
- [altfit] context on that GDX box (no drafter at 4k: 11 tok/s): 4k 12 tok/s, cache 82.4 GB, hit 83%; 32k 11 tok/s, cache 80.4 GB, hit 83%; 128k 9 tok/s, cache 73.5 GB, hit 79%

### DeepSeek-V3/R1 / UD-Q3_K_XL: 300.0 GB, experts 288 GB at 3.53 bit (19.4 MB each), dense in VRAM 11.1 GB, read/token 20.1 GB
KV GB at 4k/32k/128k: 0.29 / 2.30 / 9.21
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: 2x H200 NVL 141GB + EPYC 7003 (used, DDR4) + 384 GB RAM [multi-GPU, not built]: $80,024, 149 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 15 tok/s (d=1, hit 80%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 33 tok/s (d=1, hit 80%)
- [base] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 111 tok/s (d=1)
- [base] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 111 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 246 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 12 | -; $20k 33 | -; $40k 46 | 35
- [base] context on that GDX box (no drafter at 4k: 15 tok/s): 4k 15 tok/s, cache 82.4 GB, hit 80%; 32k 15 tok/s, cache 80.4 GB, hit 79%; 128k 13 tok/s, cache 73.5 GB, hit 75%

### DeepSeek-V3/R1 / UD-Q2_K_XL: 255.7 GB, experts 244 GB at 2.98 bit (16.4 MB each), dense in VRAM 11.1 GB, read/token 18.7 GB
KV GB at 4k/32k/128k: 0.29 / 2.30 / 9.21
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + Threadripper 9960X (TRX50) + 384 GB RAM: $58,410, 115 tok/s (d=1, hit 97%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + Threadripper 9960X (TRX50) + 384 GB RAM: $58,410, 115 tok/s (d=1, hit 97%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 9175F (SP5) + 384 GB RAM [multi-GPU, not built]: $43,460, 105 tok/s (d=1, hit 94%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM: $19,724, 26 tok/s (d=1, hit 86%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 384 GB RAM [CPU miss path, not built]: $19,724, 42 tok/s (d=1, hit 86%)
- [base] Baseline >=100 with drafter: 4x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4: $65,016, 115 tok/s (d=2)
- [base] Baseline >=100 no drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 126 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 249 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 14 | -; $20k 42 | -; $40k 53 | 38
- [base] context on that GDX box (no drafter at 4k: 101 tok/s): 4k 115 tok/s, cache 127.5 GB, hit 97%; 32k 109 tok/s, cache 125.4 GB, hit 97%; 128k 91 tok/s, cache 118.5 GB, hit 96%

### DeepSeek-V3/R1 / UD-IQ1_S: 192.3 GB, experts 182 GB at 2.22 bit (12.2 MB each), dense in VRAM 10.1 GB, read/token 15.8 GB
KV GB at 4k/32k/128k: 0.29 / 2.30 / 9.21
- [base] GDX as built (1 GPU, PCIe misses) >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 148 tok/s (d=1, hit 100%)
- [base] GDX 1 GPU incl. CPU miss path >=100: H200 NVL 141GB + EPYC 7003 (used, DDR4) + 256 GB RAM: $44,116, 148 tok/s (d=1, hit 100%)
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX 5090 32GB (used) + EPYC 7003 (used, DDR4) + 256 GB RAM [multi-GPU, not built]: $27,416, 119 tok/s (d=2, hit 99%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 69 tok/s (d=1, hit 95%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + AM5 (Ryzen 9 9950X) + 256 GB RAM: $21,052, 69 tok/s (d=1, hit 95%)
- [base] Baseline >=100 with drafter: 8x RTX 5090 32GB (used) + used EPYC 7003, 256 GB DDR4, x8 risers: $51,816, 107 tok/s (d=2)
- [base] Baseline >=100 no drafter: 2x H200 NVL 141GB + AM5 x8/x8, 96 GB DDR5: $78,632, 134 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 255 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k 10 | -; $10k 26 | -; $20k 63 | 45; $40k 69 | 45
- [base] context on that GDX box (no drafter at 4k: 129 tok/s): 4k 148 tok/s, cache 128.5 GB, hit 100%; 32k 140 tok/s, cache 126.5 GB, hit 100%; 128k 116 tok/s, cache 119.6 GB, hit 99%

### Kimi-K2 / INT4 (K2-Thinking native): 594.2 GB, experts 571 GB at 4.50 bit (24.8 MB each), dense in VRAM 21.1 GB, read/token 32.9 GB
KV GB at 4k/32k/128k: 0.29 / 2.30 / 9.21
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: 4x H200 NVL 141GB + EPYC 7003 (used, DDR4) + 768 GB RAM [multi-GPU, not built]: $152,448, 131 tok/s (d=2, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM: $21,548, 5 tok/s (d=1, hit 47%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM [CPU miss path, not built]: $21,548, 14 tok/s (d=1, hit 47%)
- [base] Baseline >=100 with drafter: 8x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4, x8 risers: $292,016, 110 tok/s (d=2)
- [base] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 209 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 227 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k - | -; $20k - | -; $40k 14 | -
- [base] context on that GDX box (no drafter at 4k: 4 tok/s): 4k 5 tok/s, cache 72.3 GB, hit 47%; 32k 4 tok/s, cache 70.3 GB, hit 46%; 128k 4 tok/s, cache 63.4 GB, hit 43%
- [opt] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [opt] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [opt] GDX any (incl. multi-GPU) >=100: 4x RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM [multi-GPU, not built]: $67,448, 111 tok/s (d=3, hit 99%)
- [opt] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM: $21,548, 5 tok/s (d=2, hit 47%)
- [opt] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM [CPU miss path, not built]: $21,548, 16 tok/s (d=3, hit 47%)
- [opt] Baseline >=100 with drafter: 8x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4, x8 risers: $127,016, 120 tok/s (d=3)
- [opt] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 209 tok/s (d=0)
- [opt] Baseline fastest: 8x H200 (NVLink): $315,000, 247 tok/s (d=2)
- [opt] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k - | -; $20k - | -; $40k 16 | -
- [opt] context on that GDX box (no drafter at 4k: 4 tok/s): 4k 5 tok/s, cache 71.6 GB, hit 47%; 32k 5 tok/s, cache 69.6 GB, hit 46%; 128k 5 tok/s, cache 62.7 GB, hit 42%
- [pess] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [pess] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [pess] GDX any (incl. multi-GPU) >=100: 4x H200 NVL 141GB + EPYC 7003 (used, DDR4) + 768 GB RAM [multi-GPU, not built]: $152,448, 129 tok/s (d=1, hit 100%)
- [pess] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM: $21,548, 4 tok/s (d=0, hit 39%)
- [pess] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM [CPU miss path, not built]: $21,548, 12 tok/s (d=1, hit 39%)
- [pess] Baseline >=100 with drafter: 8x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4, x8 risers: $292,016, 109 tok/s (d=2)
- [pess] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 209 tok/s (d=0)
- [pess] Baseline fastest: 8x H200 (NVLink): $315,000, 224 tok/s (d=1)
- [pess] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k - | -; $20k - | -; $40k 12 | -
- [pess] context on that GDX box (no drafter at 4k: 4 tok/s): 4k 4 tok/s, cache 73.1 GB, hit 39%; 32k 4 tok/s, cache 71.0 GB, hit 38%; 128k 3 tok/s, cache 64.1 GB, hit 35%
- [altfit] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [altfit] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [altfit] GDX any (incl. multi-GPU) >=100: 2x H200 NVL 141GB + EPYC 9175F (SP5) + 768 GB RAM [multi-GPU, not built]: $110,820, 102 tok/s (d=1, hit 99%)
- [altfit] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM: $21,548, 6 tok/s (d=1, hit 63%)
- [altfit] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 768 GB RAM [CPU miss path, not built]: $21,548, 17 tok/s (d=1, hit 63%)
- [altfit] Baseline >=100 with drafter: 8x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4, x8 risers: $292,016, 107 tok/s (d=2)
- [altfit] Baseline >=100 no drafter: 8x H200 (NVLink): $315,000, 195 tok/s (d=0)
- [altfit] Baseline fastest: 8x H200 (NVLink): $315,000, 214 tok/s (d=1)
- [altfit] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k - | -; $20k - | -; $40k 17 | -
- [altfit] context on that GDX box (no drafter at 4k: 5 tok/s): 4k 6 tok/s, cache 72.3 GB, hit 63%; 32k 5 tok/s, cache 70.3 GB, hit 61%; 128k 5 tok/s, cache 63.4 GB, hit 57%

### Kimi-K2 / UD-Q3_K_XL: 452.1 GB, experts 444 GB at 3.50 bit (19.3 MB each), dense in VRAM 7.2 GB, read/token 16.5 GB
KV GB at 4k/32k/128k: 0.29 / 2.30 / 9.21
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [multi-GPU, not built]: $66,232, 117 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM: $20,332, 8 tok/s (d=1, hit 64%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [CPU miss path, not built]: $20,332, 25 tok/s (d=1, hit 64%)
- [base] Baseline >=100 with drafter: 8x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4, x8 risers: $127,016, 105 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 115 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 251 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 12 | -; $20k 15 | -; $40k 28 | 40
- [base] context on that GDX box (no drafter at 4k: 8 tok/s): 4k 8 tok/s, cache 86.4 GB, hit 64%; 32k 8 tok/s, cache 84.4 GB, hit 63%; 128k 8 tok/s, cache 77.5 GB, hit 60%

### Kimi-K2 / UD-Q2_K_XL: 381.9 GB, experts 374 GB at 2.95 bit (16.2 MB each), dense in VRAM 7.2 GB, read/token 15.0 GB
KV GB at 4k/32k/128k: 0.29 / 2.30 / 9.21
- [base] GDX as built (1 GPU, PCIe misses) >=100: not reachable
- [base] GDX 1 GPU incl. CPU miss path >=100: not reachable
- [base] GDX any (incl. multi-GPU) >=100: 4x RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [multi-GPU, not built]: $66,232, 121 tok/s (d=1, hit 100%)
- [base] GDX as built, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM: $20,332, 12 tok/s (d=1, hit 71%)
- [base] GDX 1 GPU incl. CPU path, fastest <= $25k: RTX PRO 6000 96GB + EPYC 7003 (used, DDR4) + 512 GB RAM [CPU miss path, not built]: $20,332, 33 tok/s (d=1, hit 71%)
- [base] Baseline >=100 with drafter: 8x RTX PRO 6000 96GB + used EPYC 7003, 256 GB DDR4, x8 risers: $127,016, 106 tok/s (d=2)
- [base] Baseline >=100 no drafter: 4x H200 NVL 141GB + used EPYC 7003, 256 GB DDR4: $150,016, 116 tok/s (d=0)
- [base] Baseline fastest: 8x H200 (NVLink): $315,000, 254 tok/s (d=1)
- [base] best tok/s by budget, GDX(1 GPU) | baseline: $5k - | -; $10k 14 | -; $20k 17 | -; $40k 36 | 44
- [base] context on that GDX box (no drafter at 4k: 12 tok/s): 4k 12 tok/s, cache 86.4 GB, hit 71%; 32k 12 tok/s, cache 84.4 GB, hit 70%; 128k 11 tok/s, cache 77.5 GB, hit 67%

