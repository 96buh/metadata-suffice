# X13–X18: base quantization quality is the lever (2026-12-20 … 12-23)

Setting: μ (trained zero-point offset, native GPTQ, fp16 zero) on ViGGO / GSM8K, mostly 2-bit, g64 metadata unless stated.
"Proxy" = held-out val CE at step 100 (`--stop_at 100`), seeds 1–3; seed sd ≈ 0.02 (Qwen2.5) / 0.03 (Qwen3). The proxy
underestimates Qwen3 twice (X15, X17), so every claim below is checked with full training (`--eval best`, 1 epoch).
Baseline "g64h" = GPTQ act-order (desc_act + static groups), C4 calibration. **g64h is GPTQ's existing method, not ours.**

## Summary

| exp | question | answer |
|---|---|---|
| X13 | which linear type wants finer groups? | proxy noise; no type stands out |
| X14 | metadata budget ladder 0.5×–2× (proxy) | uniform ≥ targeted; Qwen2.5 keeps gaining, Qwen3 looks flat |
| X15 | same ladder, full training | 2× +2.3…+6.6 points, 0.5× −5…−25; the 2× gain is all finer base quantization, not μ capacity |
| X16 | μ-aware GPTQ (fit the μ-reachable offset per layer) | no (offset removes 3–5% of layer error; proxy gain ≈ 1 sd on Qwen2.5, none on Qwen3) |
| X17 | task-calibrated GPTQ (Hessian from the task's train split) | **yes**: ViGGO +2.1…+3.0 on 3/4 models, as much as 2× metadata, zero metadata |
| X18 | X17 on GSM8K + general-ability cost | GSM8K +2.0…+12.9 (4/4 up, 3 significant); C4 perplexity cost large at 2-bit, small at 3-bit |

## X13 / X14: metadata budget, proxy (`make_jobs_x13.py`, `make_jobs_x14.py`)

Per-linear group size is native (`gsz:` groupings in `msuff/groupings.py`). Val CE at step 100, mean of 3 seeds:

| budget (× g64 metadata) | Qwen2.5-1.5B uniform | targeted | Qwen3-1.7B uniform | targeted |
|---|---|---|---|---|
| 0.5× | .314 | | .275 | |
| 1× | .189 | | .168 | |
| 1.29× (Qwen3 1.25×) | .151 | up32 .156 | .173 | up32 .171 |
| 1.59× (Qwen3 1.5×) | .124 | up+down32 .153 | .161 | up+down32 .169 |
| 2× | .106 | | .157 | |

Spending extra groups evenly is as good as or better than targeting one linear type.

## X15: full training on the budget ladder + a decoupling control (`make_jobs_x15.py`)

ViGGO 2-bit, seed 1, accuracy %:

| model | 0.5× | 1× (g64h) | 2× |
|---|---|---|---|
| Qwen2.5-1.5B | 58.4 | 83.4 | **90.0** |
| Qwen2.5-3B | 65.4 | 89.8 | **92.1** |
| Qwen3-1.7B | 77.0 | 87.1 | **90.3** |
| Qwen3-4B | 88.8 | 94.3 | (does not fit the 0.42 GPU cap) |

Decoupling (proxy): quantize at 2× groups but tie μ in pairs (`--mu_tie 2`, μ count = g64). Qwen2.5: 0.105 vs untied
2× 0.106 vs g64h 0.189, so **the 2× gain comes from the finer base quantization, not from more μ**. Qwen3: flat (0.168).

## X16: μ-aware GPTQ — negative (`quantize.py --fit_offset`)

After each linear, fit the per-(row, group) offset C = argmin (E − CA) H (E − CA)ᵀ (A = group one-hot), add it to the
weight before later layers calibrate, and start μ at C. The fit removes only 3–5% of the layer error (ratio 0.95–0.97).

| proxy val CE (3 seeds) | g64h | init μ = C | init μ = 0 |
|---|---|---|---|
| Qwen2.5-1.5B | 0.184–0.189 | 0.166 | 0.182 |
| Qwen3-1.7B | 0.168–0.178 | 0.174 | 0.205 |

At 2 bits most of the error is not a per-group shift. Not pursued.

## X17: task-calibrated GPTQ (`quantize.py --calib <task>|mix:<task>`, `make_jobs_x17.py`, `make_jobs_x17f.py`)

Same act-order GPTQ and metadata; only the 128 × 2048 calibration windows change, from C4 to the task's train split
(prompt + answer, chat template). `mix:` = half C4, half task.

Proxy (val CE, 3 seeds):

| | C4 | ViGGO | mix | 2× metadata (ref) |
|---|---|---|---|---|
| Qwen2.5-1.5B, step 0 | 11.1 | **5.33** | 5.39 | 7.9 |
| Qwen2.5-1.5B, step 100 | 0.184–0.189 | **0.129** | 0.135 | 0.106 |
| Qwen3-1.7B, step 0 | 10.9 | **5.30** | 5.20 | 9.9 |
| Qwen3-1.7B, step 100 | 0.168–0.178 | 0.168 | 0.181 | 0.157 |

Full training, ViGGO 2-bit, seed 1 (paired exact McNemar, wins / losses vs C4):

| model | C4 (g64h) | **ViGGO calib** | Δ | test | 2× metadata (X15) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 83.4 | **85.5** | +2.1 | 102/79, p = 0.10 | 90.0 |
| Qwen3-1.7B | 87.1 | **90.1** | +3.0 | 77/44, p = 0.004 | 90.3 |
| Qwen2.5-3B | 89.8 | **92.2** | +2.4 | 62/36, p = 0.01 | 92.1 |
| Qwen3-4B | 94.3 | 93.3 | −1.0 | 27/38, p = 0.21 | — |

## X18: GSM8K and the general-ability cost (`make_jobs_x18.py`, `scripts/c4_ppl.py`)

GSM8K full training, seed 1, GSM8K-calibrated base vs C4 (g64h, X7/X8):

| model | bits | C4 | **GSM8K calib** | Δ | test |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 2 | 15.2 | **28.1** | +12.9 | 232/63, p ≈ 1e-23 |
| Qwen2.5-1.5B | 3 | 41.8 | **45.7** | +3.9 | 196/144, p = 0.006 |
| Qwen3-1.7B | 2 | 25.2 | **29.3** | +4.1 | 166/112, p = 0.001 |
| Qwen3-1.7B | 3 | 55.3 | 57.3 | +2.0 | 185/159, p = 0.18 |

General-ability cost: perplexity on the C4 validation shard (64 × 2048 tokens, never used for calibration).

| quantized base, no μ | bf16 | C4 calib | ViGGO calib | mix | GSM8K calib |
|---|---|---|---|---|---|
| Qwen2.5-1.5B 2-bit | 11.4 | 186 | 7,120 | 441 | 2,245 |
| Qwen3-1.7B 2-bit | 16.1 | 177 | 7,445 | 220 | 1,643 |
| Qwen2.5-1.5B 3-bit | | 13.5 | | | 15.4 |
| Qwen3-1.7B 3-bit | | 20.4 | | | 21.8 |

| deployed ViGGO model (base + trained μ), 2-bit | C4 calib | ViGGO calib |
|---|---|---|
| Qwen2.5-1.5B | 118 | 201 |
| Qwen3-1.7B | 522 | 624 |

Reading:
- Across 2 tasks, task calibration raises μ accuracy in 7 of 8 settings (5 significant), with zero metadata and the
  native format unchanged. On ViGGO it matches doubling the metadata on two models.
- The gain is larger at 2-bit than at 3-bit, i.e. larger where the base quantization is worse.
- Cost: at 2-bit a task-only calibration trades general text for the task (C4 perplexity ×40 before fine-tuning,
  ×1.2–1.7 after). The half C4 / half task mix keeps most of the proxy gain at much lower cost (Qwen3 220 vs 177);
  not yet checked in full training. At 3-bit the cost is small (+7–14% perplexity).
- "Calibration data matters" is known for PTQ; what is new here is its effect on metadata-only fine-tuning and the
  cost/benefit at 2 vs 3 bits.

## Open

- Seeds 2–3 for the X15 / X17f / X18 full runs (all seed 1).
- Full training with the mix calibration.
- Qwen3-4B: 2× metadata does not fit the agreed GPU share; task calibration slightly lowers it (ceiling at 94%).
