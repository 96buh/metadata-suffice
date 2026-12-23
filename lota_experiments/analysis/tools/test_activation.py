import activation
import evidence
import pytest


def test_task_scores_and_exact_paired_tests() -> None:
    scores, pairs = activation.trained()
    assert scores[activation.RULE].tolist() == [91.0, 26.5, 56.6]
    assert scores.Original.tolist() == [86.1, 21.7, 53.9]
    baseline = pairs.xs("Original", level="control").reindex(activation.CASES)
    assert (baseline.win - baseline.loss).tolist() == [53, 63, 35]
    assert baseline.p.tolist() == pytest.approx([1.0128e-6, 1.157878e-4, 0.0529134], rel=1e-4)
    assert pairs.xs("Sorted", level="control").p.gt(0.05).all()
    assert activation.exact(0, 0) == 1
    assert activation.exact(0, 5) == activation.exact(5, 0) == 0.0625
    assert "0.053" in activation.paired_table(pairs)
    assert "196 of 196" in activation.design_table(scores)
    reference = evidence.load("r0_native").set_index(["task", "bits"])
    for case, score in scores["LoRA (rank 64)"].items():
        task, bits = str(case).split()
        assert score == reference.at[(task.lower(), int(bits[0])), "lora_unmerged"]


def test_search_is_distinct_from_exponent_selection() -> None:
    search = activation.paths()
    assert set(search.block) == {2, 13, 25}
    assert set(activation.matrices("hmass_w2_heldout").block) == {6, 19, 27}
    closer = search["enrich.dh.improving"].lt(0)
    assert closer.groupby(level="bits").sum().to_dict() == {2: 19, 3: 21}
    assert search["end.corr_size_logh"].groupby(level="bits").median().tolist() == pytest.approx(
        [-0.875, -0.872], abs=0.0005
    )
    r = activation.ratios()
    improvement = 100 * (1 - r["hmass0.25"] / r.actorder)
    assert improvement.gt(0).sum() == 19
    assert improvement.median() == pytest.approx(1.5, abs=0.05)
    assert improvement.max() == pytest.approx(16.9, abs=0.05)
    assert improvement[improvement.lt(0)].sort_values().round(1).tolist() == [-1.1, -0.3]
    assert r[["actorder", "hmass0.25", "hmass0.5", "hmass1"]].mean().tolist() == pytest.approx(
        [0.856, 0.832, 0.835, 1.001], abs=0.0005
    )
    assert (r["hmass1"] < 1).sum() == 8


def test_sorting_can_increase_mean_error_despite_majority_improvement() -> None:
    for bits, maximum in [(2, 20.8166), (3, 30.33)]:
        ratios = activation.ratios(f"w{bits}").actorder
        assert ratios.lt(1).sum() == 18
        assert ratios.mean() > 1
        assert ratios.idxmax() == "model.layers.2.mlp.down_proj"
        assert ratios.max() == pytest.approx(maximum, abs=0.001)


def test_precision_result_survives_partial_range_caveat() -> None:
    cells = evidence.load("e2_cells")
    clean = cells.loc[cells.gs.ne(256)]
    assert clean.groupby("bits").size().tolist() == [20, 12, 12, 4]
    assert clean.gap.ge(evidence.PASS_MARGIN).groupby(clean.bits).sum().tolist() == [2, 10, 12, 4]
    pairs = clean.query("bits==2").pivot(index=["task", "model"], columns="gs", values="gap")
    assert pairs[64].gt(pairs[128]).all()
    assert pairs[[128, 64]].mean().round(1).tolist() == [-11, -5.2]
    for metric, expected in [("mu", 9.3), ("lora", 3.5)]:
        wide = clean.query("bits == 2").pivot(index=["task", "model"], columns="gs", values=metric)
        delta = wide[64] - wide[128]
        assert delta.gt(0).all()
        assert delta.mean() == pytest.approx(expected, abs=0.05)
    assert evidence.heatmap().count("draw=black!85") == 30


def test_teaser_uses_common_task_scores_and_sorted_control() -> None:
    frame, _ = activation.trained()
    tex = activation.overview_scores(frame)
    assert r"{ViGGO}{86.1}{89.6}{91.0}{+4.9}" in tex
    assert r"{GSM8K}{21.7}{24.7}{26.5}{+4.8}" in tex
    assert tex.count(r"\accuracyrow") == 2
    with pytest.raises(ValueError):
        activation.overview_scores(frame.iloc[1:])


def test_design_distinguishes_regrouping_from_training() -> None:
    scores, _ = activation.trained()
    design = activation.design_table(scores)
    assert "After GPTQ & Before GPTQ (ours)" in design
    assert "Matrices regrouped & 21 of 196 & 196 of 196" in design
    assert "Offset training & 32 updates & One epoch" in design
    assert "Evaluation per task & 128 prompts & Full test set" in design


def test_reconstruction_reference_and_order_controls() -> None:
    frame = activation.ratios()
    assert frame.g64.eq(1).all()
    assert frame["hmass0.25"].lt(frame.g64).sum() == 20
    assert frame["hmass0.25"].lt(frame.actorder).sum() == 19
    _, pairs = activation.trained()
    order = pairs.xs("Reordered", level="control")
    assert evidence.as_float(order.at["ViGGO 2-bit", "p"]) < 0.001
    assert order.at["GSM8K 2-bit", "p"] == pytest.approx(0.335, abs=0.0005)
    sorted_pairs = pairs.xs("Sorted", level="control").reindex(activation.CASES)
    assert (sorted_pairs.win - sorted_pairs.loss).tolist() == [16, 23, 24]
