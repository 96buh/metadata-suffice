import hashlib
import json
import math
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pandas as pd


class InputFile(TypedDict):
    path: str
    sha256: str


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
INPUTS: dict[str, InputFile] = json.loads((ROOT / "inputs/manifest.json").read_text())
OUT = ROOT / "generated"

DEV_MODELS = ("q3-1.7b", "q25-1.5b")
TASKS = {"viggo": "ViGGO", "gsm8k": "GSM8K", "boolq": "BoolQ"}
LABELS = {"original": "Original", "anneal": "Annealing", "kmeans": r"$k$-means"}
PASS_MARGIN = -2.0


def as_float(val: object) -> float:
    return float(cast(float | int | str, val))


def snapshot(key: str) -> Path:
    path = (REPO / INPUTS[key]["path"]).resolve()
    if not path.is_relative_to(REPO):
        raise ValueError(f"Input outside the repository: {key}")
    return path


def x7_results() -> str:
    text = snapshot("hmass.md").read_text()
    section = text.partition("## 3. Trained check (X7,")[2].partition("\n## ")[0]
    if not section:
        raise ValueError("Missing X7 measurements")
    return section.strip()


def verify() -> None:
    for key, entry in INPUTS.items():
        payload = x7_results().encode() if key == "hmass.md" else snapshot(key).read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Archived data changed: {entry['path']}")


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(snapshot(name), float_precision="round_trip")


def spearman(x: pd.Series, y: pd.Series) -> float:
    return float(x.rank().corr(y.rank()))


def boundary() -> pd.DataFrame:
    cells = load("e2_cells")
    keys = ["model", "task", "bits", "gs"]
    if len(cells) != 64 or cells.duplicated(keys).any():
        raise ValueError("Unexpected boundary grid")
    np.testing.assert_allclose(cells["gap"], cells["mu"] - cells["lora"], atol=1e-10)
    return (
        cells.assign(failed=cells["gap"].lt(PASS_MARGIN))
        .groupby("bits", sort=True)["failed"]
        .agg(["size", "sum"])
        .reset_index()
        .set_axis(["Bits", "Cells", "Failures"], axis=1)
    )


def probes_summary() -> pd.DataFrame:
    cells = load("e2_cells")
    dev = cells[cells["model"].isin(DEV_MODELS)]
    ho = cells[~cells["model"].isin(DEV_MODELS)]
    specs = [
        ("ce_q", "Frozen model loss"),
        ("dce", "Loss change"),
        ("kl", "KL divergence"),
        ("dmg", "Weight error"),
        ("meta_minus_lora", "Residual difference"),
    ]
    rows: list[dict[str, object]] = []
    for col, label in specs:
        preds: list[float] = []
        trues: list[float] = []
        for task in ("viggo", "gsm8k"):
            a = dev[dev["task"] == task]
            b = ho[ho["task"] == task]
            ax = np.log(np.maximum(a[col].to_numpy(dtype=float), 1e-12))
            bx = np.log(np.maximum(b[col].to_numpy(dtype=float), 1e-12))
            slope, intercept = np.polyfit(ax, a["gap"].to_numpy(dtype=float), 1)
            preds.extend((intercept + slope * bx).tolist())
            trues.extend(b["gap"].to_list())
        rho = spearman(pd.Series(preds), pd.Series(trues))
        mae = float(np.mean(np.abs(np.array(preds) - np.array(trues))))
        best_th = 0.0
        best_dacc = -1.0
        for th in sorted(dev[col].unique()):
            dacc = float(((dev[col] >= th) == (dev["gap"] < PASS_MARGIN)).mean())
            if dacc > best_dacc:
                best_dacc = dacc
                best_th = float(th)
        hacc = float(((ho[col] >= best_th) == (ho["gap"] < PASS_MARGIN)).mean())
        rows.append(
            {
                "key": col,
                "Probe": label,
                "rho": rho,
                "mae": mae,
                "dev_acc": 100.0 * best_dacc,
                "ho_acc": 100.0 * hacc,
                "threshold": best_th,
            }
        )
    dacc_b2 = float(((dev["bits"] == 2) == (dev["gap"] < PASS_MARGIN)).mean())
    hacc_b2 = float(((ho["bits"] == 2) == (ho["gap"] < PASS_MARGIN)).mean())
    rows.append(
        {
            "key": "bits2",
            "Probe": "Two-bit rule",
            "rho": float("nan"),
            "mae": float("nan"),
            "dev_acc": 100.0 * dacc_b2,
            "ho_acc": 100.0 * hacc_b2,
            "threshold": float("nan"),
        }
    )
    return pd.DataFrame(rows)


def probes_table() -> str:
    df = probes_summary()
    cells = load("e2_cells")
    development = cells.model.isin(DEV_MODELS).sum()
    unseen = len(cells) - development
    best_rho = df["rho"].max()
    best_mae = df["mae"].min()
    best_dev = df["dev_acc"].max()
    best_ho = df["ho_acc"].max()
    out_rows = []
    for _, r in df.iterrows():
        rho_s = "--" if pd.isna(r["rho"]) else f"{r['rho']:.2f}"
        mae_s = "--" if pd.isna(r["mae"]) else f"{r['mae']:.1f}"
        dev_s = f"{round(r['dev_acc'] * development / 100)}/{development}"
        ho_s = f"{round(r['ho_acc'] * unseen / 100)}/{unseen}"
        if not pd.isna(r["rho"]) and abs(float(r["rho"]) - float(best_rho)) < 1e-9:
            rho_s = rf"\textbf{{{rho_s}}}"
        if not pd.isna(r["mae"]) and abs(float(r["mae"]) - float(best_mae)) < 1e-9:
            mae_s = rf"\textbf{{{mae_s}}}"
        if abs(float(r["dev_acc"]) - float(best_dev)) < 1e-9:
            dev_s = rf"\textbf{{{dev_s}}}"
        if abs(float(r["ho_acc"]) - float(best_ho)) < 1e-9:
            ho_s = rf"\textbf{{{ho_s}}}"
        out_rows.append([r["Probe"], rho_s, mae_s, dev_s, ho_s])
    tex = pd.DataFrame(out_rows).to_latex(
        index=False, header=False, escape=False, column_format="@{}lC{29pt}C{29pt}C{46pt}C{35pt}@{}"
    )
    headers = [
        r"\toprule",
        r" & \multicolumn{2}{c}{Gap prediction} & \multicolumn{2}{c}{Correct decisions} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Predictor & Rank $\rho$ & Error & Development & Unseen \\",
    ]
    tex = tex.replace(r"\toprule", "\n".join(headers))
    return tex.replace("Two-bit rule", r"\midrule" + "\n" + "Two-bit rule")


def r0_table() -> str:
    df = load("r0_native")
    sub = df[df["bits"].isin([3, 4])].set_index(["task", "bits"])
    methods = [
        ("lora_unmerged", "LoRA, rank 64 (branch)", True),
        ("fp16_gptq", r"Dense LoRA $\to$ GPTQ", False),
        ("qlora_regptq", r"LoRA on GPTQ $\to$ GPTQ", False),
        ("mu", "Offsets (real zero points)", False),
    ]
    cols = [("viggo", 3), ("viggo", 4), ("gsm8k", 3), ("gsm8k", 4)]
    native_best = {
        c: max(as_float(sub.loc[c, m]) for m, _, is_ref in methods if not is_ref) for c in cols
    }
    lines = [
        r"\begin{tabular}{@{}lC{24pt}C{24pt}C{24pt}C{24pt}@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{ViGGO (\%)} & \multicolumn{2}{c}{GSM8K (\%)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & 3-bit & 4-bit & 3-bit & 4-bit \\",
        r"\midrule",
    ]
    for m, label, is_ref in methods:
        if m == "fp16_gptq":
            lines.append(r"\midrule")
        vals = []
        for c in cols:
            v = as_float(sub.loc[c, m])
            s = f"{v:.1f}"
            if not is_ref and abs(v - native_best[c]) < 1e-9:
                s = rf"\textbf{{{s}}}"
            vals.append(s)
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def transfer_matrix(method: str = "kmeans") -> pd.DataFrame:
    df = load("trends_transfer")
    sub = df[df["method"] == method]
    order = ["viggo", "gsm8k", "boolq"]
    piv = sub.pivot(index="target", columns="source", values="capture").loc[order, order]
    return piv


def coverage_comparison() -> pd.DataFrame:
    transfer = transfer_matrix()
    original = load("grouping_capture").set_index("target", verify_integrity=True)
    baseline = original.loc[transfer.index, "original"]
    np.testing.assert_allclose(
        np.diag(transfer.to_numpy(dtype=float)),
        original.loc[transfer.index, "kmeans"],
        atol=1e-6,
    )
    return transfer.assign(original=baseline).loc[:, ["original", *transfer.columns]]


def e4() -> pd.DataFrame:
    rows = []
    for key in sorted(INPUTS):
        if not (key.startswith("e4/") and key.endswith("/summary.json")):
            continue
        path = snapshot(key)
        name = path.parent.name
        summary = pd.read_json(path, typ="series")
        test = pd.read_json(
            snapshot(key.removesuffix("summary.json") + "eval_best.json"), typ="series"
        )
        if test["task"] != "viggo" or test["n"] != 1083 or test["step"] != summary["best_step"]:
            raise ValueError(name)
        rows.append(
            {
                "Setting": "2b g128" if "_w2g128_" in name else "3b g64",
                "Method": "LoRA r1" if "_lora_r1_" in name else "Offset",
                "Seed": int(name.split("_s")[-1]),
                "MB": float(summary["patch_bytes"]) / 1e6,
                "accuracy": 100 * float(test["acc"]),
            }
        )
    frame = pd.DataFrame(rows)
    keys = ["Setting", "Method"]
    if len(frame) != 11 or frame.duplicated([*keys, "Seed"]).any():
        raise ValueError("Unexpected storage sample")
    return (
        frame.groupby(keys, sort=True)
        .agg(
            Seeds=("Seed", "size"),
            MB=("MB", "mean"),
            Mean=("accuracy", "mean"),
            SD=("accuracy", "std"),
        )
        .reset_index()
    )


def e4_full_table() -> str:
    df = load("e4_full")
    agg = (
        df.groupby(["setting", "method"], sort=False)
        .agg(
            n=("acc", "size"),
            seeds=("seed", "nunique"),
            mb=("patch_bytes", lambda s: float(s.mean()) / 1e6),
            mean=("acc", "mean"),
            sd=("acc", "std"),
        )
        .reset_index()
    )
    order = [
        ("Offset", "Group offsets"),
        ("PEQA", "Scale tuning"),
        ("Offset+Scale", "Offsets + scales"),
        ("Offset+Flips 0.1%", r"Offsets + flips (0.1\%)$^*$"),
        ("Offset+Flips 1%", r"Offsets + flips (1\%)$^*$"),
        ("LoRA r1", "LoRA (rank 1)"),
        ("LoRA r4", "LoRA (rank 4)"),
        ("LoRA r16", "LoRA (rank 16)"),
        ("LoRA r64", "LoRA (rank 64)"),
    ]
    setting_labels = {
        "2b g128": r"2-bit, $s_g{=}128$",
        "3b g64": r"3-bit, $s_g{=}64$",
    }
    rows = []
    for setting in ("2b g128", "3b g64"):
        sub = agg[agg["setting"] == setting].set_index("method")
        present = [(k, lbl) for k, lbl in order if k in sub.index]
        best_acc = max(as_float(sub.loc[k, "mean"]) for k, _ in present)
        best_mb = min(as_float(sub.loc[k, "mb"]) for k, _ in present)
        for i, (k, lbl) in enumerate(present):
            rec = sub.loc[k]
            mb_s = f"{as_float(rec['mb']):.1f}"
            acc_s = f"{as_float(rec['mean']):.1f}"
            if abs(as_float(rec["mb"]) - best_mb) < 1e-6:
                mb_s = rf"\textbf{{{mb_s}}}"
            if abs(as_float(rec["mean"]) - best_acc) < 1e-6:
                acc_s = rf"\textbf{{{acc_s}}}"
            if not pd.isna(rec["sd"]):
                acc_s += rf" $\pm$ {as_float(rec['sd']):.1f}"
            n_val = int(as_float(rec["n"]))
            run_s = str(n_val)
            rows.append([setting_labels[setting] if i == 0 else "", lbl, run_s, mb_s, acc_s])
    tex = pd.DataFrame(rows, columns=["Setting", "Method", "Runs", "MB", r"ViGGO (\%)"]).to_latex(
        index=False, escape=False, column_format="@{}llC{22pt}C{22pt}C{46pt}@{}"
    )
    return tex.replace(
        r"3-bit, $s_g{=}64$ & Group offsets",
        r"\midrule" + "\n" + r"3-bit, $s_g{=}64$ & Group offsets",
    )


def adaptation() -> pd.DataFrame:
    df = load("adaptation")
    if not (df["split"].eq("test") & df["bits"].eq(4) & df["group_size"].eq(64)).all():
        raise ValueError("Unexpected adaptation protocol")
    if df.duplicated(["model", "task", "method", "seed"]).any():
        raise ValueError("Duplicate adaptation run")
    correct = (
        df["strict_correct"].astype(float).where(df["task"].eq("viggo"), df["numeric_correct"])
    )
    if correct.isna().any() or not correct.between(0, df["n"]).all():
        raise ValueError("Invalid test counts")
    stats = (
        df.assign(accuracy=100 * correct / df["n"])
        .groupby(["method", "task"], sort=True)["accuracy"]
        .agg(["mean", "std", "size"])
    )
    if not np.array_equal(stats["size"], [1, 1, 3, 3, 3, 3, 3, 3]):
        raise ValueError("Unexpected seed counts")
    uncertainty = stats["std"].map(lambda x: "" if pd.isna(x) else f" ± {x:.1f}")
    values = stats["mean"].map("{:.1f}".format).str.cat(uncertainty)
    methods = {
        "base": "Frozen",
        "direct_mu": "Group offsets",
        "scale_only": "Scale tuning",
        "tuned_lota": "Tuned LoTA-QAF",
    }
    return (
        values.unstack("task")
        .loc[list(methods), ["viggo", "gsm8k"]]
        .rename(index=methods)
        .reset_index()
        .set_axis(["Method", "ViGGO", "GSM8K"], axis=1)
    )


def adaptation_table_tex() -> str:
    df = adaptation()
    means: dict[str, dict[str, float]] = {}
    for _, r in df.iterrows():
        m = str(r["Method"])
        means[m] = {
            "ViGGO": float(str(r["ViGGO"]).split("±")[0]),
            "GSM8K": float(str(r["GSM8K"]).split("±")[0]),
        }
    adapted_methods = [m for m in means if m != "Frozen"]
    best_v = max(means[m]["ViGGO"] for m in adapted_methods)
    best_g = max(means[m]["GSM8K"] for m in adapted_methods)
    rows = []
    for _, r in df.iterrows():
        m = str(r["Method"])
        v_s = str(r["ViGGO"]).replace("±", r"$\pm$")
        g_s = str(r["GSM8K"]).replace("±", r"$\pm$")
        if m != "Frozen" and abs(means[m]["ViGGO"] - best_v) < 1e-9:
            parts = v_s.split(r" $\pm$ ")
            v_s = rf"\textbf{{{parts[0]}}}" + (rf" $\pm$ {parts[1]}" if len(parts) > 1 else "")
        if m != "Frozen" and abs(means[m]["GSM8K"] - best_g) < 1e-9:
            parts = g_s.split(r" $\pm$ ")
            g_s = rf"\textbf{{{parts[0]}}}" + (rf" $\pm$ {parts[1]}" if len(parts) > 1 else "")
        rows.append([m, v_s, g_s])
    tex = pd.DataFrame(rows, columns=["Method", r"ViGGO (\%)", r"GSM8K (\%)"]).to_latex(
        index=False, escape=False, column_format="@{}lC{54pt}C{54pt}@{}"
    )
    return tex.replace("Group offsets &", r"\midrule" + "\n" + "Group offsets &")


def allocation() -> pd.DataFrame:
    df = load("allocation")
    if not (
        df["split"].eq("validation")
        & df["n"].eq(128)
        & df["seed"].eq(42)
        & df["bits"].eq(2)
        & df["group_size"].eq(64)
    ).all():
        raise ValueError("Unexpected allocation protocol")
    methods = {"baseline": "Offset", "damage": "Damage", "marginal": "Marginal"}
    rows = df.set_index("method", verify_integrity=True).loc[list(methods)]
    table_df = rows.assign(accuracy=100 * rows["strict_correct"] / rows["n"])
    return (
        table_df[["strict_correct", "accuracy", "code_patch_bytes"]]
        .rename(index=methods)
        .reset_index()
        .set_axis(["Method", "Correct", "Acc. (%)", "Bytes"], axis=1)
    )


def deployment() -> pd.DataFrame:
    df = load("deployment")
    if not (df["split"].eq("validation") & df["n"].eq(128) & df["seed"].eq(42)).all():
        raise ValueError("Unexpected deployment protocol")
    piv = df.pivot(index="checkpoint", columns="runtime", values="strict_correct")
    return (
        piv.loc[
            ["mu", "damage", "marginal"], ["grouped_mu", "native_projection", "packed_fractional"]
        ]
        .astype("Int64")
        .reset_index()
        .set_axis(["Patch", "Original", "Integer", "FP16"], axis=1)
    )


def deployment_table_tex() -> str:
    df = (
        deployment()
        .set_index("Patch")
        .rename(
            index={"mu": "Group offsets", "damage": "Damage flips", "marginal": "Marginal flips"}
        )
    )
    values = df.astype("string").fillna("Untested").reset_index()
    values.columns = ["Checkpoint", "Reference", "Integer $z'$", "16-bit float $z'$"]
    return values.to_latex(index=False, escape=False, column_format="@{}lC{42pt}C{46pt}C{48pt}@{}")


def projection_controls() -> pd.DataFrame:
    windows = load("projection_windows")
    scores = windows.pivot(index=["bits", "task", "seed"], columns="method", values="held_pct")
    if scores.isna().any().any() or len(scores) != 12:
        raise ValueError("Incomplete two-task projection comparison")
    means = scores.groupby(level=["bits", "task"]).mean()
    return means[["original", "shuffled", "anneal", "kmeans"]].rename(
        columns={
            "original": "Original",
            "shuffled": "Shuffled",
            "anneal": "Anneal",
            "kmeans": r"$k$-means",
        }
    )


def initial_step_table() -> str:
    methods = {**LABELS, "random": "Random"}
    pilot = load("initial_step").set_index("method", verify_integrity=True)
    stats = pilot.loc[list(methods), ["weight_l2", "local_output_l2", "output_ratio"]]
    stats = stats.rename(index=methods).reset_index()
    stats.columns = ["Grouping", "Weight", "Output", "Ratio"]
    return stats.to_latex(
        index=False, escape=False, float_format="%.2f", column_format="@{}lC{40pt}C{40pt}C{40pt}@{}"
    )


def energy_summary() -> pd.DataFrame:
    data = load("matrix_energy")
    own = data[data["source"] == data["target"]]
    baseline = own[own.method == "original"]
    groups = own[own.method == "kmeans"]
    keys = ["target", "split"]

    def pooled(frame: pd.DataFrame) -> pd.Series:
        sums = frame.groupby(keys)[["energy", "full"]].sum()
        return (100 * sums.energy / sums.full).groupby(level="target").mean()

    total = baseline.groupby("target").full.sum()
    early = baseline[baseline.block == 2].groupby("target").full.sum()
    equal = (100 * groups.energy / groups.full).groupby(groups.target).mean()
    return pd.DataFrame(
        {
            "Block 2": 100 * early / total,
            "Pooled": pooled(groups),
            "Equal": equal,
            "Omit 2": pooled(groups[groups.block != 2]),
        }
    ).loc[list(TASKS)]


def diagnostic_table(frame: pd.DataFrame, width: int) -> str:
    data = frame.reset_index().rename(columns={"bits": "Bits", "task": "Task", "target": "Task"})
    data["Task"] = data.Task.map(TASKS)
    return data.to_latex(
        index=False,
        escape=False,
        float_format="%.1f",
        column_format="@{}" + ("cl" if "Bits" in data else "l") + f"C{{{width}pt}}" * 4 + "@{}",
    )


def grouping() -> pd.DataFrame:
    scores = load("grouping_matches")
    config = load("grouping_runs")
    if scores.duplicated(["task", "row_id"]).any() or len(config) != 19:
        raise ValueError("Unexpected grouping runs")
    result = []
    for task in TASKS:
        d = scores.loc[scores.task == task, list(LABELS)]
        if len(d) != 128 or not d.isin([0, 1]).all().all():
            raise ValueError(task)
        for method in LABELS:
            values = d[method]
            run = config[(config.task == task) & (config.method == method)]
            if len(run) != 1 or int(run.correct.iloc[0]) != int(values.sum()):
                raise ValueError(f"Run disagrees with flags: {task}, {method}")
            won = (values > d.original).tolist().count(True)
            lost = (values < d.original).tolist().count(True)
            n = won + lost
            tail = sum(math.comb(n, k) for k in range(min(won, lost) + 1))
            result.append(
                dict(
                    task=task,
                    method=method,
                    correct=int(values.sum()),
                    gain=won,
                    loss=lost,
                    gap=100 * (won - lost) / len(d),
                    p=min(1.0, 2 * tail / 2**n),
                )
            )
    return pd.DataFrame(result)


def headroom_tex() -> str:
    df = load("grouping_headroom")
    piv = df.pivot(index="grouping", columns="bits", values=["rtn_vs_g64", "gptq_h_vs_g64h"])
    order = [
        ("g64", r"Uniform ($s_g{=}64$)"),
        ("g32", r"Uniform ($s_g{=}32$, $2\times$)"),
        ("g128", r"Uniform ($s_g{=}128$, $0.5\times$)"),
        ("actorder", "Activation-ordered"),
        ("magsort", "Magnitude-sorted"),
        ("anneal", r"Annealed ($1\times$)"),
    ]
    lines = [
        r"\begin{tabular}{@{}lC{28pt}C{30pt}C{28pt}C{30pt}@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{2-bit} & \multicolumn{2}{c}{3-bit} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Base grouping & RTN & GPTQ & RTN & GPTQ \\",
        r"\midrule",
    ]
    for key, label in order:
        vals = [
            f"{as_float(piv.loc[key, ('rtn_vs_g64', 2)]):.2f}",
            f"{as_float(piv.loc[key, ('gptq_h_vs_g64h', 2)]):.2f}",
            f"{as_float(piv.loc[key, ('rtn_vs_g64', 3)]):.2f}",
            f"{as_float(piv.loc[key, ('gptq_h_vs_g64h', 3)]):.2f}",
        ]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def e3_table_tex() -> str:
    df = load("e3_flips")
    rows = []
    for task, tlabel in [("viggo", "ViGGO"), ("gsm8k", "GSM8K")]:
        sub = df[(df["task"] == task) & (df["suite"] == "E3")]
        for frac, blabel in [(0.0001, r"0.01\%"), (0.001, r"0.1\%"), (0.01, r"1\%")]:
            s = sub[np.isclose(sub["budget_frac"], frac)].set_index("arm")
            vals = []
            for arm in ("uniform", "random", "grad", "probe_meta", "probe_err"):
                vals.append(f"{as_float(s.loc[arm, 'acc']):.1f}" if arm in s.index else "--")
            rows.append([tlabel if frac == 0.0001 else "", blabel, *vals])
        sub_b = df[
            (df["task"] == task) & (df["suite"] == "E3b") & (~df["run_id"].str.contains("codeonly"))
        ].set_index("arm")
        vals_b = [
            f"{as_float(sub_b.loc[arm, 'acc']):.1f}" if arm in sub_b.index else "--"
            for arm in ("uniform", "random", "grad", "probe_meta", "probe_err")
        ]
        rows.append(["", r"1\% (60 rounds)", *vals_b])
    tex = pd.DataFrame(
        rows,
        columns=[
            "Task",
            "Requested budget",
            "Uniform",
            "Random",
            "Gradient",
            "Offset damage",
            "Total damage",
        ],
    ).to_latex(
        index=False, escape=False, column_format="@{}llC{44pt}C{44pt}C{44pt}C{58pt}C{54pt}@{}"
    )
    return tex.replace("GSM8K &", r"\midrule" + "\n" + "GSM8K &")


def e3m_table_tex() -> str:
    df = load("e3m_mixed")
    sub = df[(df["method"] == "mu") & np.isclose(df["lr"], 0.1)]
    lines = [
        r"\begin{tabular}{@{}lC{34pt}C{28pt}C{40pt}C{28pt}C{40pt}@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{ViGGO (\%)} & \multicolumn{2}{c}{GSM8K (\%)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Budget & MB & Probe & Random & Probe & Random \\",
        r"\midrule",
    ]
    for frac in sorted(sub["mix_frac"].unique()):
        fsub = sub[np.isclose(sub["mix_frac"], frac)]
        lo = round(float(fsub["patch_bytes"].min()) / 1e6)
        hi = round(float(fsub["patch_bytes"].max()) / 1e6)
        mb = f"{lo}--{hi}"
        row = [rf"{round(frac * 100)}\%", mb]
        for task in ("viggo", "gsm8k"):
            for arm in ("probe_err", "random"):
                vals = fsub[(fsub["task"] == task) & (fsub["arm"] == arm)]["acc"].to_list()
                row.append("/".join(f"{v:.1f}" for v in vals))
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def table(
    df: pd.DataFrame, width: int, first: str, precision: int = 1, exclude: tuple[str, ...] = ()
) -> str:
    cols = {first: df.index.to_list()}
    for name in df.columns:
        values = df[name]
        best = values.max()
        cells = []
        for v in values:
            if pd.isna(v):
                cells.append(r"--")
                continue
            cell = f"{v:.{precision}f}"
            if name not in exclude and v == best:
                cell = rf"\textbf{{{cell}}}"
            cells.append(cell)
        cols[name] = cells
    return pd.DataFrame(cols).to_latex(
        index=False,
        escape=False,
        column_format="@{}l" + f"C{{{width}pt}}" * len(df.columns) + "@{}",
    )


def storage() -> str:
    data = e4()
    rows = []
    for name in ["2b g128", "3b g64"]:
        block = data.loc[data.Setting == name].set_index("Method")
        for method in ("Offset", "LoRA r1"):
            rec = block.loc[method]
            mean = f"{rec.Mean:.1f}"
            size = f"{rec.MB:.1f}"
            if rec.Mean == block.Mean.max():
                mean = rf"\textbf{{{mean}}}"
            if block.MB.min() == rec.MB:
                size = rf"\textbf{{{size}}}"
            rows.append(
                [name if method == "Offset" else "", method, size, mean + rf" $\pm$ {rec.SD:.1f}"]
            )
    return pd.DataFrame(rows, columns=["Setting", "Method", "MB", r"Accuracy (\%)"]).to_latex(
        index=False, escape=False, column_format="@{}llC{60pt}C{60pt}@{}"
    )


def overview_grid() -> pd.DataFrame:
    cells = load("e2_cells")
    axes = pd.MultiIndex.from_product(
        [
            sorted(cells.gs.unique()),
            ["viggo", "gsm8k"],
            ["q25-1.5b", "q3-1.7b", "q25-3b", "q3-4b"],
        ],
        names=["gs", "task", "model"],
    )
    grid = cells.pivot(index="bits", columns=["gs", "task", "model"], values="gap")
    grid = grid.reindex(columns=axes).sort_index()
    if grid.count().sum() != len(cells):
        raise ValueError("Unrecognized or missing setting in the overview")
    return grid


def overview_counts() -> str:
    matched = overview_grid().loc[[2, 3, 4]].dropna(axis=1)
    if matched.shape != (3, 12):
        raise ValueError("Recheck the common grid before updating the teaser")
    lines = []
    for i, (bits, row) in enumerate(matched.ge(PASS_MARGIN).iterrows()):
        y = 76 - 22 * i
        lines.append(rf"\node[anchor=west] at (0,{y}) {{{bits}-bit}};")
        lines.append(rf"\node[anchor=east] at (143,{y}) {{{row.sum()}/{row.size}}};")
        for j, within in enumerate(row):
            shape = "hit" if within else "miss"
            lines.append(rf"\{shape}{{{26 + 7.45 * j:.2f}}}{{{y}}}")
    return "\n".join(lines)


def heatmap() -> str:
    frame = load("e2_cells")
    grid = frame.pivot(index=["task", "model"], columns=["bits", "gs"], values="gap").sort_index(
        axis=1
    )
    models = {
        "q25-1.5b": "Qwen2.5-1.5B",
        "q25-3b": "Qwen2.5-3B",
        "q3-1.7b": "Qwen3-1.7B",
        "q3-4b": "Qwen3-4B",
    }
    lines = []
    xs = [(j * 38 + sum(j >= v for v in [4, 7, 9]) * 7) for j in range(10)]
    for start, end, bits in [(0, 3, 2), (4, 6, 3), (7, 8, 4), (9, 9, 8)]:
        lines.append(rf"\node at ({(xs[start] + xs[end]) / 2},32) {{{bits}-bit}};")
    lines.append(r"\node[anchor=east] at (-22,16) {Group size};")
    for j, (_, gs) in enumerate(grid.columns):
        lines.append(rf"\node at ({xs[j]},16) {{{gs}}};")
    for sep_idx in (4, 7, 9):
        sx = (xs[sep_idx - 1] + xs[sep_idx]) / 2
        lines.append(rf"\draw[black!22,thin] ({sx},24) -- ({sx},-119);")
    lines.append(rf"\draw[black!25,thin] (-112,-56.5) -- ({xs[-1] + 19},-56.5);")
    for ti, task in enumerate(["viggo", "gsm8k"]):
        y0 = -ti * 66
        lines.append(rf"\node[rotate=90] at (-104,{y0 - 22.5}) {{{TASKS[task]}}};")
        for ri, (model, label) in enumerate(models.items()):
            y = y0 - 15.5 * ri
            lines.append(rf"\node[anchor=east] at (-22,{y}) {{{label}}};")
            for x, value in zip(
                xs, grid.loc[[(task, model)]].to_numpy(dtype=float)[0], strict=True
            ):
                if np.isnan(value):
                    fill, text_color, text = "black!4", "black!68", "n/a"
                else:
                    if value >= PASS_MARGIN:
                        fill, text_color = "bluecell", "black"
                    else:
                        intensity = min(92, int(20 + abs(value) * 2.4))
                        fill = f"orange!{intensity}"
                        text_color = "black"
                    precision = 2 if abs(value - PASS_MARGIN) < 0.05 else 1
                    text = (
                        f"{value:.{precision}f}".replace("-0.0", "0.0")
                        if precision == 1
                        else f"{value:.2f}"
                    )
                    text = text.replace("-", r"\textminus{}")
                border = "draw=black!85,line width=.55pt," if value < PASS_MARGIN else ""
                lines.append(
                    rf"\node[fill={fill},{border}text={text_color},minimum width=37pt,"
                    rf"minimum height=14.5pt] at ({x},{y}) {{{text}}};"
                )
    return "\n".join(lines)


def failure_tex() -> str:
    failures = load("failure").set_index("arm")
    if failures.row_id.nunique() != 1 or failures.gold.nunique() != 1:
        raise ValueError("Mismatched example")
    rows = []
    for arm, label in LABELS.items():
        pred = str(failures.loc[arm, "prediction"])
        escaped = pred.replace("_", r"\_")
        rows.append([label, rf"\texttt{{{escaped}}}"])
    return pd.DataFrame(rows, columns=["Method", "Prediction"]).to_latex(
        index=False,
        escape=False,
        column_format=r"@{}l>{\raggedright\arraybackslash}p{.69\linewidth}@{}",
    )


def main() -> None:
    verify()
    OUT.mkdir(exist_ok=True)
    g = grouping()
    g.to_csv(OUT / "paired.csv", index=False)
    acc = g.pivot(index="method", columns="task", values="correct").loc[list(LABELS), list(TASKS)]
    acc = acc.rename(index=LABELS, columns=TASKS)
    r = load("rank_projection")
    rank = (
        r.pivot(index="method", columns="task", values="held")
        .loc[["fixed", "variable", "early", "late"], list(TASKS)]
        .rename(columns=TASKS)
    )
    rank.index = ["Fixed", "Searched", "Early", "Late"]

    outputs = {
        "projection_controls": diagnostic_table(projection_controls(), 36),
        "energy_summary": diagnostic_table(energy_summary(), 40),
        "initial_step": initial_step_table(),
        "overview_counts": overview_counts(),
        "boundary_cells": heatmap(),
        "probes": probes_table(),
        "r0": r0_table(),
        "storage": storage(),
        "e4_full": e4_full_table(),
        "grouping": table(acc, 46, "Groups", 0),
        "deployment": deployment_table_tex(),
        "ranks": table(rank, 46, "Group count", 2),
        "failure": failure_tex(),
        "e3_flips": e3_table_tex(),
        "e3m_mixed": e3m_table_tex(),
        "headroom": headroom_tex(),
        "adaptation": adaptation_table_tex(),
    }
    for k, v in outputs.items():
        (OUT / f"{k}.tex").write_text(v + "\n")


if __name__ == "__main__":
    main()
