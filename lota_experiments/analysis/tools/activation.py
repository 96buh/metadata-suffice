from io import StringIO
from itertools import product
from math import comb

import evidence
import pandas as pd

CASES = ["ViGGO 2-bit", "GSM8K 2-bit", "GSM8K 3-bit"]
HEADERS = [r"\shortstack{ViGGO\\2-bit}", r"\shortstack{GSM8K\\2-bit}", r"\shortstack{GSM8K\\3-bit}"]
CONTROLS = ["Original", "Reordered", "Sorted"]
RULE = "Activation-Balanced Grouping"


def matrices(name: str) -> pd.DataFrame:
    blob = pd.read_json(evidence.snapshot(f"{name}.json"), typ="series")
    rows = blob["per_linear"]
    frame = pd.json_normalize(list(rows.values()))
    frame.index = pd.Index(list(rows), name="matrix")
    frame["block"] = frame.index.str.split(".").str[2].astype(int)
    frame["projection"] = frame.index.str.split(".").str[-1]
    blocks = [6, 19, 27] if name == "hmass_w2_heldout" else [2, 13, 25]
    if (
        frame.groupby("block").projection.nunique().to_dict() != dict.fromkeys(blocks, 7)
        or len(frame) != 21
    ):
        raise ValueError(f"Unexpected projection sample in {name}")
    return frame


def paths() -> pd.DataFrame:
    return pd.concat({b: matrices(f"paths_w{b}") for b in (2, 3)}, names=["bits"])


def ratios(name: str = "hmass_w2_heldout") -> pd.DataFrame:
    raw = matrices(name)
    data = raw.filter(regex=r"\.gptq_h$").div(raw["g64.gptq_h"], axis=0)
    data.columns = data.columns.str.removesuffix(".gptq_h")
    data["original"] = raw["g64.gptq"] / raw["g64.gptq_h"]
    if data.isna().any().any() or not data.gt(0).all().all():
        raise ValueError("Invalid GPTQ reconstruction errors")
    return data


def exact(wins: int, losses: int) -> float:
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n)


def trained() -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = []
    for part in evidence.x7_results().split("\n\n"):
        if part.startswith("| cell |"):
            frame = pd.read_csv(
                StringIO(part.replace("**", "")),
                sep="|",
                skiprows=[1],
                skipinitialspace=True,
                dtype=str,
            ).iloc[:, 1:-1]
            frame.columns = frame.columns.str.strip()
            frame.index = frame.pop("cell").str.strip()
            if frame.index.tolist() != CASES:
                raise ValueError("Unexpected X7 task order")
            tables.append(frame)
    scores, pairs = tables
    if scores.columns[:4].tolist() != [
        "g64",
        "g64h (act-order)",
        "sorted, equal sizes",
        "hmass0.25",
    ]:
        raise ValueError("Unexpected activation controls")
    if pairs.columns.tolist() != ["vs g64", "vs g64h", "vs sorted, equal sizes"]:
        raise ValueError("Unexpected paired comparisons")
    scores.columns = [*CONTROLS, RULE, "LoRA (rank 64)"]
    scores = scores.apply(lambda col: col.str.split().str[0].astype(float))
    counts = pairs.set_axis(CONTROLS, axis=1).melt(
        ignore_index=False, var_name="control", value_name="counts"
    )
    df = counts["counts"].str.extract(r"^(?P<win>\d+)/(?P<loss>\d+),").astype(int)
    df["control"] = counts["control"]
    df["p"] = [exact(won, lost) for won, lost in zip(df.win, df.loss, strict=True)]
    df = df.reset_index().set_index(["cell", "control"]).sort_index()
    for cell, control in product(CASES, CONTROLS):
        key = (cell, control)
        n = 1083 if cell.startswith("ViGGO") else 1319
        diff = float(scores.at[cell, RULE]) - float(scores.at[cell, control])
        net = evidence.as_float(df.at[key, "win"]) - evidence.as_float(df.at[key, "loss"])
        if abs(diff - 100 * net / n) > 0.1:
            raise ValueError(f"Discordant counts contradict accuracy for {cell}, {control}")
    return scores, df


def design_table(scores: pd.DataFrame) -> str:
    runs = evidence.load("grouping_runs")
    pilot = runs.loc[runs.task.isin(evidence.TASKS) & runs.method.isin(evidence.LABELS)]
    steps = pilot.steps.unique().item()
    maps = evidence.load("matrix_energy").layer.nunique()
    bits = sorted(set(scores.index.str.extract(r"(\d+)-bit")[0]))
    prompts = pilot.n.unique().item()
    protocol = pd.DataFrame(
        {
            "Offset groups": [
                "Grouped by",
                "Goal",
                "Matrices regrouped",
                "Bits per weight",
                "Offset training",
                "Evaluation per task",
            ],
            "After GPTQ": [
                "Task gradients",
                "Align updates",
                f"{maps} of 196",
                "4",
                f"{steps} updates",
                f"{prompts} prompts",
            ],
            "Before GPTQ (ours)": [
                "Input activity",
                "Reduce rounding error",
                "196 of 196",
                " or ".join(bits),
                "One epoch",
                "Full test set",
            ],
        }
    )
    return protocol.to_latex(index=False, escape=False, column_format="@{}lC{66pt}C{77pt}@{}")


def overview_scores(scores: pd.DataFrame) -> str:
    rows = scores.loc[scores.index.str.endswith(" 2-bit"), ["Original", "Sorted", RULE]]
    if rows.index.to_list() != CASES[:2]:
        raise ValueError("Check the two-bit comparisons")
    return "\n".join(
        rf"\accuracyrow{{{y}}}{{{case.split()[0]}}}{{{original:.1f}}}{{{equal:.1f}}}"
        rf"{{{adaptive:.1f}}}{{{adaptive - original:+.1f}}}"
        for y, (case, original, equal, adaptive) in zip(
            [76, 23], rows.itertuples(name=None), strict=True
        )
    )


def task_table(scores: pd.DataFrame) -> str:
    table = scores.T.rename(
        index={
            "Original": "Original, adjacent",
            "Reordered": "Reordered, adjacent",
            "Sorted": "Sorted, equal sizes",
            RULE: "Ours, variable sizes",
        }
    )
    table.columns = HEADERS
    for col in table:
        best = table[col].max()
        table[col] = [rf"\textbf{{{x:.1f}}}" if x == best else f"{x:.1f}" for x in table[col]]
    table.index.name = "Method"
    tex = table.reset_index().to_latex(
        index=False, escape=False, column_format="@{}lC{40pt}C{40pt}C{40pt}@{}"
    )
    return tex.replace("LoRA (rank 64) &", r"\midrule" + "\nLoRA (rank 64) &")


def paired_table(pairs: pd.DataFrame) -> str:
    def entry(cell: str, control: str) -> str:
        key = (cell, control)
        p = evidence.as_float(pairs.at[key, "p"])
        win, loss = (
            int(evidence.as_float(pairs.at[key, "win"])),
            int(evidence.as_float(pairs.at[key, "loss"])),
        )
        value = f"{p:.3f}" if p >= 0.001 else "<0.001"
        return f"{win}/{loss} ($" + value + "$)"

    rows = [[entry(cell, c) for cell in CASES] for c in CONTROLS]
    table = pd.DataFrame(rows, index=CONTROLS, columns=HEADERS)
    return (
        table.rename_axis("Control")
        .reset_index()
        .to_latex(index=False, escape=False, column_format="@{}lC{58pt}C{58pt}C{58pt}@{}")
    )


def errors_table() -> str:
    data = ratios()
    labels = {
        "original": "Original",
        "g64": "Reordered",
        "anneal": "Annealed",
        "actorder": r"Sorted ($\beta=0$)",
        "hmass0.25": r"Ours ($\beta=1/4$)",
        "hmass0.5": r"Variable ($\beta=1/2$)",
        "hmass1": r"Variable ($\beta=1$)",
        "g32": "Groups of 32",
    }
    tab = data[list(labels)].rename(columns=labels)
    lower = tab.lt(1).sum().astype(str) + f"/{len(tab)}"
    lower.loc["Reordered"] = "--"
    frame = pd.DataFrame(
        {
            "Mean": tab.mean(),
            "Median": tab.median(),
            r"\shortstack{Lower than\\Reordered}": lower,
        }
    )
    frame = frame.rename_axis("Partition").reset_index()
    tex = frame.to_latex(
        index=False, escape=False, float_format="%.3f", column_format="@{}lC{37pt}C{37pt}C{37pt}@{}"
    )
    return tex.replace("Groups of 32 &", r"\midrule" + "\nGroups of 32 &")


def main() -> None:
    evidence.verify()
    evidence.OUT.mkdir(exist_ok=True)
    scores, pairs = trained()
    for key, tex in {
        "overview_scores": overview_scores(scores),
        "design": design_table(scores),
        "activation": task_table(scores),
        "activation_pairs": paired_table(pairs),
        "activation_errors": errors_table(),
    }.items():
        (evidence.OUT / f"{key}.tex").write_text(tex)


if __name__ == "__main__":
    main()
