from pathlib import Path

import evidence
import pandas as pd
import pytest


def test_inputs() -> None:
    assert len(evidence.INPUTS) == 57
    evidence.verify()
    assert evidence.boundary()["Failures"].tolist() == [26, 4, 0, 0]


def test_probes() -> None:
    df = evidence.probes_summary().set_index("key")
    assert df.loc["ce_q", "rho"] == pytest.approx(0.82, abs=0.01)
    assert df.loc["ce_q", "mae"] == pytest.approx(2.97, abs=0.05)
    assert df.loc["ce_q", "dev_acc"] == pytest.approx(82.5, abs=0.05)
    assert df.loc["ce_q", "ho_acc"] == pytest.approx(83.33, abs=0.05)
    assert df.loc["dce", "rho"] == pytest.approx(0.73, abs=0.01)
    assert df.loc["kl", "rho"] == pytest.approx(0.70, abs=0.01)
    assert df.loc["kl", "ho_acc"] == pytest.approx(100.0)
    assert df.loc["dmg", "rho"] == pytest.approx(0.62, abs=0.01)
    assert df.loc["bits2", "dev_acc"] == pytest.approx(85.0)
    assert df.loc["bits2", "ho_acc"] == pytest.approx(100.0)


def test_transfer_matrix() -> None:
    mat = evidence.transfer_matrix("kmeans")
    assert mat.at["viggo", "viggo"] == pytest.approx(49.82, abs=0.02)
    assert mat.at["viggo", "gsm8k"] == pytest.approx(28.67, abs=0.02)
    assert mat.at["gsm8k", "gsm8k"] == pytest.approx(62.25, abs=0.02)
    assert mat.at["gsm8k", "viggo"] == pytest.approx(36.24, abs=0.02)
    assert mat.at["boolq", "boolq"] == pytest.approx(51.86, abs=0.02)
    assert mat.at["boolq", "viggo"] == pytest.approx(21.56, abs=0.02)


def test_comparison() -> None:
    data = evidence.e4().set_index(["Setting", "Method"])
    assert data.loc[("2b g128", "Offset"), "Seeds"] == 2
    assert data.loc[("2b g128", "LoRA r1"), "Mean"] == pytest.approx(82.4, abs=0.05)
    assert data.loc[("3b g64", "Offset"), "SD"] == pytest.approx(0.6, abs=0.05)


def test_missing_is_not_zero() -> None:
    frame = evidence.deployment().set_index("Patch")
    assert pd.isna(frame.at["mu", "Integer"])
    assert frame.at["damage", "Integer"] == 0
    tex = evidence.deployment_table_tex()
    assert tex.count("Untested") == 2


def test_adaptation_scoring() -> None:
    scores = evidence.adaptation().set_index("Method")
    assert scores.at["Frozen", "GSM8K"] == "70.7"
    assert scores.at["Group offsets", "ViGGO"] == "85.3 ± 2.5"


def test_mixed_precision_mb_derived() -> None:
    tex = evidence.e3m_table_tex()
    assert "183--185" in tex
    assert "183--186" not in tex


def test_allocation_excludes_offset_bytes() -> None:
    table = evidence.allocation().set_index("Method")
    assert table.at["Offset", "Bytes"] == 0
    assert table.at["Damage", "Bytes"] == 500044


def test_precision_cutoff_is_applied_before_rounding() -> None:
    cells = evidence.heatmap()
    assert cells.count("n/a") == 16
    assert cells.count("fill=orange!") == 30
    assert "2.01" in cells
    assert "2.03" in cells


def test_matching_generation_runs() -> None:
    data = evidence.grouping().set_index(["task", "method"])
    assert data.at[("gsm8k", "kmeans"), "gain"] == 17
    assert data.at[("gsm8k", "kmeans"), "loss"] == 10
    assert data.at[("gsm8k", "kmeans"), "p"] == pytest.approx(0.247789, abs=1e-6)
    assert data.at[("viggo", "original"), "correct"] == 84
    assert data.at[("boolq", "anneal"), "correct"] == 108


def test_heldout_rank_results_and_missing_scores() -> None:
    rank = evidence.load("grouping_matches").query("task == 'gsm8k_rank'")
    assert len(rank) == 118
    assert rank.original.sum() == 72
    assert rank.fixed.sum() == 73
    assert rank.variable.sum() == 69
    assert rank.kmeans.isna().all()
    tex = evidence.storage()
    assert "Seeds" not in tex and "82.4" in tex


def test_teaser_uses_only_matched_settings() -> None:
    grid = evidence.overview_grid()
    assert grid.shape == (4, 32)
    assert grid.count(axis=1).to_dict() == {2: 28, 3: 20, 4: 12, 8: 4}
    shared = grid.loc[[2, 3, 4]].dropna(axis=1)
    assert shared.shape == (3, 12)
    assert shared.ge(evidence.PASS_MARGIN).sum(axis=1).tolist() == [0, 10, 12]
    common = grid.dropna(axis=1)
    assert common.ge(evidence.PASS_MARGIN).sum(axis=1).tolist() == [0, 4, 4, 4]
    assert set(common.columns.get_level_values("gs")) == {64}
    tex = evidence.overview_counts()
    assert tex.count(r"\hit{") == 22
    assert tex.count(r"\miss{") == 14
    assert all(label in tex for label in ("0/12", "10/12", "12/12"))
    assert "8-bit" not in tex


def test_task_specific_coverage_across_search_samples() -> None:
    trials = evidence.load("transfer_by_split").query("method == 'kmeans'")
    matrix = trials.pivot(index=["target", "split"], columns="source", values="capture")
    assert matrix.shape == (9, 3)
    assert matrix.notna().all().all()
    for target, rows in matrix.groupby(level="target"):
        assert len(rows) == 3
        assert (rows[target] > rows.drop(columns=target).max(axis=1)).all()
    expected = evidence.transfer_matrix().sort_index().sort_index(axis=1)
    pd.testing.assert_frame_equal(matrix.groupby(level="target").mean(), expected)


def test_projection_and_cross_task_controls() -> None:
    controls = evidence.projection_controls()
    means = controls.groupby(level="bits").mean()
    assert means.at[2, "Original"] == pytest.approx(1.72, abs=0.01)
    assert means.at[2, "$k$-means"] == pytest.approx(41.61, abs=0.01)
    assert means.at[4, "$k$-means"] == pytest.approx(56.28, abs=0.01)
    cross = evidence.load("transfer_windows").query("bits == 2 and method == 'kmeans'")
    paired = cross.assign(own=cross.task == cross.source).pivot(
        index=["task", "seed"], columns="own", values="capture"
    )
    assert len(paired) == 6 and (paired[True] > paired[False]).all()
    assert paired[False].mean() == pytest.approx(30.06, abs=0.01)
    forward = evidence.load("forward_windows").query("bits == 2 and method == 'kmeans'")
    assert forward.drop_vs_original.gt(0).groupby(forward.radius).sum().to_dict() == {
        0.005: 4,
        0.02: 6,
    }


def test_block_energy_uses_diagnostic_prompts() -> None:
    scores = evidence.energy_summary()
    assert scores["Block 2"].round(1).tolist() == [91.4, 90.5, 91.8]
    assert scores["Equal"].round(1).tolist() == [55.3, 70.0, 67.0]
    assert scores["Omit 2"].round(1).tolist() == [60.9, 75.7, 68.1]
    for task in scores.index:
        assert scores.at[task, "Pooled"] == pytest.approx(evidence.transfer_matrix().at[task, task])
    data = evidence.load("matrix_energy")
    own = data[data.target == data.source]
    rates = own.assign(ratio=own.energy / own.full)
    values = rates.groupby(["target", "layer", "method"]).ratio.mean().unstack()
    assert len(values) == 63 and (values.kmeans > values.original).all()
    later = data[(data.method == "kmeans") & (data.block != 2)]
    sums = later.groupby(["target", "source", "split"])[["energy", "full"]].sum()
    coverage = (100 * sums.energy / sums.full).groupby(["target", "source"]).mean().unstack()
    assert (coverage.idxmax(axis=1) == coverage.index).all()


def test_first_update_and_export_comparisons() -> None:
    pilot = evidence.load("initial_step").set_index("method")
    ratios = pilot.local_output_l2 / evidence.as_float(pilot.at["original", "local_output_l2"])
    assert ratios.at["kmeans"] == pytest.approx(3.03, abs=0.005)
    assert ratios.at["anneal"] == pytest.approx(2.74, abs=0.005)
    sizes = evidence.load("group_sizes").query("method == 'kmeans'")
    assert (sizes.minimum.min(), sizes.maximum.max()) == (8, 344)
    assert r"\textbf" not in evidence.deployment_table_tex()


def test_probe_scores_and_tolerance_sensitivity() -> None:
    tex = evidence.probes_table()
    assert "33/40 & 20/24" in tex
    assert tex.count("24/24") == 2
    assert "Dev." not in tex and "MAE" not in tex
    gaps = evidence.load("e2_cells").gap
    assert [gaps.ge(-margin).sum() for margin in (1, 2, 3)] == [20, 34, 39]


def test_coverage_plot_includes_the_same_original_groups() -> None:
    matrix = evidence.coverage_comparison()
    assert matrix.columns.to_list() == ["original", "viggo", "gsm8k", "boolq"]
    raw = evidence.load("matrix_energy").query("method == 'original' and source == target")
    sums = raw.groupby(["target", "split"])[["energy", "full"]].sum()
    expected = (100 * sums.energy / sums.full).groupby(level="target").mean()
    assert matrix.original.to_list() == pytest.approx(expected.loc[matrix.index].to_list())
    assert matrix.idxmax(axis=1).tolist() == matrix.index.tolist()


def test_source_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(evidence.INPUTS["adaptation"], "sha256", "0" * 64)
    with pytest.raises(ValueError, match=r"adaptation\.csv"):
        evidence.verify()


def test_repository_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(evidence.INPUTS["adaptation"], "path", "../outside.csv")
    with pytest.raises(ValueError, match="outside the repository"):
        evidence.snapshot("adaptation")


@pytest.mark.parametrize("name", ["e3_flips", "e3m_mixed", "e4_full"])
def test_archived_run_scores(name: str) -> None:
    runs = evidence.REPO / "implementation/results/runs"
    for row in evidence.load(name).to_dict("records"):
        (folder,) = runs.glob(f"*/{row['run_id']}")
        frozen = row.get("method") == "none"
        scores = folder / ("eval_base.json" if frozen else "eval_best.json")
        test = pd.read_json(scores, typ="series")
        assert 100 * test["acc"] == pytest.approx(row["acc"], abs=1e-6)
        if not frozen:
            summary = pd.read_json(folder / "summary.json", typ="series")
            assert summary["patch_bytes"] == row["patch_bytes"]
            assert summary["best_val_ce"] == pytest.approx(row["best_val_ce"], abs=1e-5)


def test_x7_excludes_other_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = evidence.snapshot("hmass.md").read_text()
    x7 = evidence.x7_results()
    source = tmp_path / "results.md"
    monkeypatch.setitem(evidence.INPUTS["hmass.md"], "path", source.name)
    monkeypatch.setattr(evidence, "REPO", tmp_path)
    source.write_text(original + "\n## 6. More results\n\n| cell | scores |")
    assert evidence.x7_results() == x7
    source.write_text("## Missing")
    with pytest.raises(ValueError, match="X7"):
        evidence.x7_results()
