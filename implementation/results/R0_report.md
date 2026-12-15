# R0 — native-format baselines: LoRA merged, then GPTQ again (2026-12-15)

Question: on a device that runs only plain GPTQ, LoRA cannot be deployed as a side branch. The native alternatives to
μ are "fine-tune, merge, quantize". Does μ beat them?

Setup: Qwen3-1.7B instruct, group 64, LoRA r64 lr 2e-4, 1 epoch, seed 1 (one seed). Re-quantization = the same GPTQ as the
base checkpoints (C4 calibration, 128 × 2048). Scripts: `scripts/requant.py`, `scripts/make_jobs_r0.py`.
- **fp16 → GPTQ**: LoRA on the dense bf16 model, merged, then GPTQ (fine-tune, then PTQ).
- **QLoRA → re-GPTQ**: LoRA on the w{b}g64 base, merged into the dequantized weights, then GPTQ at w{b}g64 again.
- μ: E0 (3 seeds, best ckpt). Unmerged LoRA: the R0 source runs (not deployable natively).

## Task accuracy (%; ViGGO acc, GSM8K strict acc)

| bits | task | **μ (native)** | fp16 → GPTQ | QLoRA → re-GPTQ | LoRA unmerged (not native) |
|---|---|---|---|---|---|
| 4 | ViGGO | **94.0** | 92.2 | 4.9 | 94.2 |
| 3 | ViGGO | **93.9** | 76.9 | 1.2 | 94.4 |
| 2 | ViGGO | fails unless g32 (E0b) | 0.0 | 0.0 | 90.6 |
| 4 | GSM8K | **60.3** | 55.9 | 13.6 (loose 66.7) | 61.5 |
| 3 | GSM8K | **51.9** | 23.0 | 1.7 (loose 43.0) | 53.4 |
| 2 | GSM8K | fails (E0b) | 0.0 | 0.0 | 26.3 |

The base model's GSM8K loose acc is 68.1 (4-bit). The ViGGO-trained re-quantized models keep 59.9 (fp16, 4-bit) and 67.6 (QLoRA, 4-bit).

## Findings
1. **μ beats both native alternatives at 3 and 4 bits.** Against fp16 → GPTQ, μ is ahead by +1.8 / +4.4 points at 4 bits
   and by +17 / +29 points at 3 bits. Quantizing after fine-tuning loses most of the adaptation where the grid is coarse.
2. **QLoRA → re-GPTQ erases the adaptation.** The LoRA update is smaller than the grid step, so GPTQ rounds the weights back
   onto nearly the same codes. The model then behaves like the base: GSM8K loose 66.7 vs base 68.1, but the trained
   answer format is gone, so strict acc is 13.6.
3. **At 2 bits every native route fails.** μ's 2-bit weakness is the price of keeping the native 2-bit format, not a
   μ-specific defect. Only the unmerged LoRA branch works at 2 bits.
4. The patch is also smaller: μ is about 44 MB per task (fp16 offsets), whereas the merge routes ship a whole quantized
   model per task.

Caveats: one seed. The re-quantization uses generic C4 calibration; calibrating GPTQ on task data is a stronger, fairer
fp16 → GPTQ baseline and has not been run yet.
