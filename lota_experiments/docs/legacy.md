# LoTA-QAF reruns

Use the GPU setup in the [experiment guide](../README.md) first. Run from `lota_experiments/` in the prepared LoTA-QAF environment with `LOTA_ROOT` and `PYTHONPATH` set. Each invocation creates a **new** directory. Store it outside the source tree. Model weights, data and locally generated checkpoints can take tens of GB.

## Four-bit adaptation (E1)

```bash
python -m lota_experiments.legacy adapt --task viggo --method mu --seed 42 --out outputs/e1-viggo-mu-42
```

Compare `scores.json` with [adaptation.csv](../results/adaptation.csv). Use the following options for the other rows.

| Option | Values |
| --- | --- |
| `--task` | `viggo` (Qwen2.5-1.5B-Instruct, 1,083 test examples) or `gsm8k` (Qwen3-1.7B non-thinking, 1,319 test examples) |
| `--method` | `base` (frozen), `lota` (tuned LoTA), `mu` (direct offset), `scale` (scale only) |
| `--seed` | 42, 43 or 44. Run the frozen baseline once. |

All runs use asymmetric GPTQ with group size 64. The trained methods use one epoch, an effective batch of 64 and the final checkpoint. The LoTA path uses the team's patched trainer with threshold 40 and initial filter ratio 0.92. Offset and scale training use paged AdamW on response tokens with 3% warmup. Offset learning rate is 0.008. Scale learning rate is 0.0001 for ViGGO and 0.00002 for GSM8K. The upstream evaluator scores batches of eight. GSM8K numeric scoring separately compares the last number with the gold answer.

## Two-bit allocation and export (E3 and E6)

```bash
python -m lota_experiments.legacy deploy --allocation mu --out outputs/e3-mu
python -m lota_experiments.legacy deploy --allocation damage --out outputs/e3-damage
python -m lota_experiments.legacy deploy --allocation marginal --out outputs/e3-marginal
```

Each command trains offsets on Qwen2.5-1.5B-Instruct for one ViGGO epoch (5,103 examples, seed 42). The `mu` control keeps all codes. The other runs use full-precision input moments from validation indices 0 through 63 to select 100,000 code changes before training. These runs write the code patch to `codes.cfpatch`.

- [allocation.csv](../results/allocation.csv) records the final cross-entropy from all 714 validation examples (`training.json`) and strict generation counts from validation indices 64 through 191 (`scores.json`, `grouped_mu`). The full validation loss includes calibration examples.
- [deployment.csv](../results/deployment.csv) compares grouped offsets and FP16 zero points on those same 128 examples. The damage run also removes offsets and projects to integer zero points with fitted scales. The original FP16 logit probe uses four formatted prompts. The integer probe uses four raw inputs. Compare each with the corresponding offset reference.

The commands regenerate scores from the selected configurations. They skip historical hyperparameter searches, intermediate validation logs and timing trials. Check the dataset splits, tokenizer, GPTQ checkpoint and software versions before interpreting a difference. Re-quantizing the model or changing GPU kernels can change the generated answers and file hashes.
