# LoTA experiment entry points

Run from `lota_experiments/` on Linux with uv, GNU Make and Bash. The first two commands work without model weights.

```bash
make reproduce
make check
```

The first command [rebuilds eight figures and the tables](../analysis/README.md), checks paired answers and repeats rank allocation from archived scores. Without TeX use `make -C analysis tables`. The second runs the core and analysis checks in separate locked environments. CUDA tests require a supported GPU.

## Training prerequisites

The training commands below require the team's separate LoTA-QAF environment. The checkout does not include that runtime, its model weights or the datasets. Set `LOTA_ROOT` to the prepared runtime. It must contain `LoTA-QAF/`, `scripts/exp/`, the Qwen3 registration and the patched PEFT and GPTQModel loaders. Use Python 3.10, PyTorch 2.6, Transformers 4.51.3, PEFT 0.15.1, GPTQModel 65136db and FlashAttention 2.7.4.post1.

For the original setup, use the Qwen3-1.7B non-thinking template and Qwen2.5-1.5B-Instruct. The quantizer must accept the CPU cache and attention options shown below. LoTA training needs the seed forwarded into the trainer and the `--final_model_only` option. Keep this environment separate from msuff.

```bash
source "$LOTA_ROOT/scripts/env.sh"
export PYTHONPATH="$PWD/src:$LOTA_ROOT/scripts/exp:$LOTA_ROOT/scripts:$LOTA_ROOT/LoTA-QAF"
python "$LOTA_ROOT/scripts/download.py"
python "$LOTA_ROOT/scripts/exp/prepare_val.py"
bash "$LOTA_ROOT/scripts/run.sh" quantize qwen3-1.7b 4 --calibration_enable_gpu_cache false --calibration_attention sdpa
```

Repeat the `source` and `export` lines when starting a new shell. For a short training check using an existing compatible checkpoint, run

```bash
python -m lota_experiments.runner --source "$LOTA_ROOT" --task viggo --method kmeans \
    --steps 1 --eval-limit 4 --output outputs/smoke
```

Omit the two limits for the original 32 steps. Choose any task and method in [runs.csv](../results/grouping/runs.csv), or use `--method base` for frozen evaluation. Compare `summary.json` and `predictions.json` against the archived scores. BoolQ downloads its training split separately. The runner validates prompt lengths, row counts and a fingerprint covering the packed model. If quantization differs, `--allow-new-base` explicitly transfers the saved maps to the new base and records `same_base: false`. Treat this as a new run.

To measure gradient coverage and response loss before training, run

```bash
python -m lota_experiments.probe --source "$LOTA_ROOT" --task viggo --bits 4 --seed 7301 --out outputs/probe
```

Use `viggo` or `gsm8k`, 2 or 4 bits, and split IDs 7301 through 7303. Each run checks the original token hashes, searches on 32 prompts and evaluates 32 different prompts. Compare the scores and loss changes in `scores.json` with [probe.csv](../results/grouping/probe.csv). The training runner uses the archived task maps. This probe does not replace those files.

For two-bit probes and the [adaptation, allocation and export experiments](legacy.md), prepare the relevant checkpoints first.

```bash
bash "$LOTA_ROOT/scripts/run.sh" quantize qwen3-1.7b 2 --calibration_enable_gpu_cache false --calibration_attention sdpa
for bits in 2 4; do
    bash "$LOTA_ROOT/scripts/run.sh" quantize qwen2.5-1.5b "$bits" --calibration_enable_gpu_cache false
done
```
