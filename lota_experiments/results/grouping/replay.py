from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from lota_experiments.grouping.rank import allocate, optimum

ROOT = Path(__file__).resolve().parent


def replay_scores() -> None:
    flags = pd.read_csv(ROOT / "matches.csv").set_index(["task", "row_id"], verify_integrity=True)
    runs = pd.read_csv(ROOT / "runs.csv").set_index(["task", "method"], verify_integrity=True)
    expected_runs = runs.to_dict(orient="index")
    splits = pd.read_json(ROOT / "splits.json", typ="series")
    for label, rows in flags.groupby(level="task"):
        task = str(label)
        config = splits[task.removesuffix("_rank").removesuffix("_pilot")]
        key = {"gsm8k_rank": "rank_evaluation", "viggo_pilot": "pilot_evaluation"}.get(
            task, "evaluation"
        )
        expected = config[key]
        if sorted(rows.index.get_level_values("row_id")) != sorted(expected):
            raise ValueError(f"Evaluation row mismatch for {task}")
        if set(expected) & set(config["monitor"]) or not set(config["search"]) <= set(
            config["train"]
        ):
            raise ValueError(f"Split overlap or unexpected calibration for {task}")
        if key != "evaluation" and set(expected) & set(config["evaluation"]):
            raise ValueError("Reused primary evaluation IDs")
        print(f"\n{task}  n={len(rows)}")
        for method in rows.dropna(axis=1, how="all"):
            values = rows[method]
            if not values.isin([0, 1]).all():
                raise ValueError("Missing or invalid score")
            if method != "base":
                row = expected_runs.pop((task, str(method)))
                if row["correct"] != values.sum() or row["n"] != len(values):
                    raise ValueError(f"Incorrect score for {task}/{method}")
            reference = "fixed" if method == "variable" else "original"
            gained = ((values == 1) & (rows[reference] == 0)).tolist().count(True)
            lost = ((values == 0) & (rows[reference] == 1)).tolist().count(True)
            n = gained + lost
            p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n)
            print(
                f"{method:14} {int(values.sum()):3}  {gained:+d}/-{lost} vs {reference}, p={p:.4g}"
            )

    if expected_runs:
        raise ValueError(f"Missing scores for {list(expected_runs)}")


def replay_ranks() -> None:
    options = pd.read_csv(ROOT / "rank_options.csv", float_precision="round_trip")
    with np.load(ROOT / "maps.npz", allow_pickle=False) as maps:
        for task, df in options.groupby("task"):
            scores = df.pivot(index="layer", columns="step", values="fit").sort_index()
            fixed = df[df.step == 0].set_index("layer").loc[scores.index]
            cost = fixed.params.to_numpy() // 2
            state = allocate(cost, scores.to_numpy())
            selected = df[df.chosen].set_index("layer", verify_integrity=True).loc[scores.index]
            np.testing.assert_array_equal(state, selected.step)
            np.testing.assert_allclose(selected.fit.sum(), optimum(cost, scores.to_numpy()))
            if fixed.params.sum() != selected.params.sum():
                raise ValueError("Changed offset budget")
            for layer, g in fixed["rank"].items():
                for group in ["original", f"{task}/anneal", f"{task}/kmeans", f"{task}/variable"]:
                    labels = maps[f"{group}/{layer}"]
                    rank = selected.at[layer, "rank"] if group.endswith("/variable") else g
                    if (
                        labels.shape != (g * 64,)
                        or len(np.bincount(labels)) != rank
                        or np.bincount(labels).min() < 8
                    ):
                        raise ValueError(f"Invalid assignment for {group}/{layer}")
            before = 100 * fixed.held_fit.sum() / fixed.held_full.sum()
            after = 100 * selected.held_fit.sum() / selected.held_full.sum()
            print(f"{task}  {selected.params.sum()} offsets, held {before:.2f}% to {after:.2f}%")


if __name__ == "__main__":
    replay_ranks()
    replay_scores()
