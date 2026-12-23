# Grouping headroom (2026-12-16)

Question: at the same metadata budget as uniform g64 (G = in/64 groups, shared by all rows through GPTQ's g_idx), can a
different column grouping lower the base's quantization error? Script: `scripts/grouping_headroom.py`. Setup: Qwen3-1.7B,
layers 2 / 13 / 25, all 7 linears (21 matrices), H from 16 C4 windows. Error = tr(E H Eᵀ) / tr(W H Wᵀ), mean ratio vs g64.
Annealing: 20k moves (swap or move a column, group sizes 8 or more), diag(H)-weighted RTN objective, ~12 s per matrix on CPU.

| grouping | 2-bit RTN | 2-bit GPTQ, same order* | 3-bit RTN | 3-bit GPTQ, same order* |
|---|---|---|---|---|
| g64 (base) | 1.00 | 1.00 | 1.00 | 1.00 |
| g32 (2x metadata) | 0.80 | 0.76 | 0.79 | 0.77 |
| g128 (0.5x) | 1.24 | 1.27 | 1.20 | 1.23 |
| act-order equal groups | 1.07 | 1.81 | 1.09 | 2.25 |
| sorted by max abs value | 1.03 | 1.29 | 1.06 | 1.49 |
| **annealed** | **0.70** | **0.93** | **0.64** | **0.92** |

*GPTQ visits groups by decreasing sum of diag(H) and columns inside a group by decreasing diag(H), for every grouping.

Findings
1. GPTQ's error depends strongly on the column visiting order: 2–16x for the same g64 grouping at 2 bits. Visiting the g64
   groups in importance order alone lowers the error by 18% (0.817 of g64 in its natural order). This is GPTQ act-order with
   static groups, which is known, and it is free: our base checkpoints do not use it yet.
2. Without error feedback (RTN), annealed grouping beats g32 at half its metadata (0.70 / 0.64).
3. Under GPTQ most of that headroom disappears: annealed grouping is 0.93 / 0.92 of g64, against 0.76 for g32.
   It wins on 17/21 (2-bit) and 16/21 (3-bit) matrices. The gain is large on q/k/v and down_proj, zero on gate/up, and
   o_proj gets worse. The annealing objective (RTN) does not match what GPTQ leaves behind.
4. Simple value-based or act-order groupings with equal sizes are worse than g64.
- 2026-12-23: section 5 of hmass.md corrects the hmass claim (Qwen3-1.7B only); base-quality results in ../X13_X18_report.md
