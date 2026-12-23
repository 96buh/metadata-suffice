# Rebuild eight figures and their supporting tables

Run from the repository root with GNU Make and uv. The analysis uses Python 3.12 on CPU. First use requires access to PyPI or a populated uv cache.

```sh
make -C lota_experiments/analysis check
make -C lota_experiments/analysis reproduce
```

Use `tables` for the LaTeX fragments and paired counts or `figures` for those files and five Matplotlib plots. The full `reproduce` target also compiles three TikZ layouts. On Debian the additional dependencies are `fonts-liberation2 latexmk texlive-latex-extra texlive-pictures texlive-fonts-recommended`. Outputs go to `analysis/generated/`. Different fonts or TeX versions can change PDF bytes.

The [manifest](inputs/manifest.json) verifies 57 inputs, including 38 files already in the repository, five summaries derived from the public runs and 14 additional diagnostics. The checks compare 111 scores with archived evaluations.

The grouping comparison uses only the Qwen3-1.7B X7 section of [hmass.md](../../implementation/results/grouping/hmass.md). Its hash covers that section, so appending new studies does not change the archived comparison. Paired tests use the recorded win and loss counts. See section 5 of the same file for the later four-model comparison and the limits of the X7 finding.
