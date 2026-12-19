# A grouping rule from the annealing paths (hmass), and a trained check (X7)

Qwen3-1.7B, 1 seed. The goal is a grouping rule for μ (= LoRA with A frozen to a column-grouping matrix, only B trains).
In the native format μ's grouping is also the base's quantization grouping (g_idx), so the base is re-GPTQ'd with it.

## 1. What improving moves have in common (`scripts/grouping_paths.py`, `paths_w2.json`, `paths_w3.json`)

Start from g64 and anneal the diag(H)-weighted RTN error. Log every proposed and every improving move. Layers 2/13/25,
21 matrices.

- **Columns join groups of similar importance h = diag(H).** dh is the change in each column's distance to its group's
  median log h; it turns negative in 20/21 matrices at 2-bit and 21/21 at 3-bit.
- **Important columns end in small groups.** corr(group size, group log h) is −0.78 … −0.94 (2-bit), except
  layer 2 down_proj.
- **Moved columns often set their old group's range.** ext_src about doubles, 0.04 → 0.08.
- **Magnitude similarity plays no part.** dmag ≈ 0, which explains why magsort fails.
- **Exception, layer 2 down_proj:** half of the gain comes from isolating the top-1% magnitude columns (activation
  outliers).

## 2. Rule: hmass(β) (`msuff/groupings.py`)

Sort columns by h. Cut them into in/64 groups (same metadata as g64) of equal Σ h^β; minimum group size 8.
- β = 0 gives equal sizes (act-order sorted).
- β > 0 gives small groups for the important columns.

**Held-out layers 6/19/27, 2-bit** (`hmass_w2_heldout.json`). GPTQ error, both visited in act-order, g64h = 1:

| g32 (2× metadata) | hmass0.25 | hmass0.5 | sorted, equal sizes | anneal | hmass1 |
|---|---|---|---|---|---|
| 0.753 | **0.832** | 0.835 | 0.856 | 0.964 | 1.001 |

- Against plain g64 (the current base), hmass0.25 has 28% less error.
- o_proj ≈ 1, no gain, matching its flat paths.

## 3. Trained check (X7, `scripts/make_jobs_x7.py`)

μ setup: lr 1e-1 (2-bit) / 1e-2 (3-bit), every linear. The g64 column is X6 (same settings).
Accuracy %; GSM8K loose in brackets.

| cell | g64 | g64h (act-order) | sorted, equal sizes | **hmass0.25** | LoRA r64 unmerged (R0, not native) |
|---|---|---|---|---|---|
| ViGGO 2-bit | 86.1 | 87.1 | 89.6 | **91.0** | 90.6 |
| GSM8K 2-bit | 21.7 (22.0) | 25.2 (25.3) | 24.7 (24.9) | **26.5 (26.7)** | 26.3 |
| GSM8K 3-bit | 53.9 (54.4) | 55.3 (55.8) | 54.7 (55.2) | **56.6 (56.9)** | 53.4 |

Paired exact McNemar tests, hmass0.25 against each column (wins / losses / p):

| cell | vs g64 | vs g64h | vs sorted, equal sizes |
|---|---|---|---|
| ViGGO 2-bit | 85/32, p = 1e-6 | 79/36, p = 8e-5 | 49/33, p = 0.10 |
| GSM8K 2-bit | 162/99, p = 1e-4 | 146/129, p = 0.34 | 140/117, p = 0.17 |
| GSM8K 3-bit | 172/137, p = 0.05 | 174/158, p = 0.41 | 174/150, p = 0.20 |

Reading:
- hmass0.25 is best in every cell, at the same metadata, and still in the native format (fp16 zero).
- Against today's base (g64) the gain is clear: +4.9, +4.8 and +2.7 points.
- Against act-order g64h the gain is clear on ViGGO and only a trend on GSM8K.
- With 1 seed, the part due to unequal sizes (vs sorted, equal sizes) is still a trend.
