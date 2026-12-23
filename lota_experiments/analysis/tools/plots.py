import activation
import evidence
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

matplotlib.use("Agg")

OUT = evidence.OUT

BLUE = "#1B76D2"
CORAL = "#DF805C"
NAVY = "#164D87"
TEAL = "#37A58B"
GRAY = "#566575"
DARK = "#000000"


def write_palette() -> None:
    colors = {"bluebar": BLUE, "coral": CORAL}
    definitions = [rf"\definecolor{{{name}}}{{HTML}}{{{rgb[1:]}}}" for name, rgb in colors.items()]
    definitions.extend([r"\colorlet{bluecell}{bluebar!16}", r"\colorlet{orange}{coral}"])
    (OUT / "palette.tex").write_text("\n".join(definitions) + "\n")


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "font.size": 10.0,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "legend.fontsize": 9.3,
            "axes.edgecolor": DARK,
            "axes.linewidth": 0.8,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "text.color": DARK,
            "hatch.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def clean_axes(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.65, color="#cccccc", alpha=0.8)
    ax.set_axisbelow(True)


def plot_probes() -> None:
    cells = evidence.load("e2_cells")
    dev = cells[cells["model"].isin(evidence.DEV_MODELS)]
    ho = cells[~cells["model"].isin(evidence.DEV_MODELS)]

    fig, ax = plt.subplots(figsize=(3.95, 2.46))

    for task, color, label in [("viggo", BLUE, "ViGGO"), ("gsm8k", CORAL, "GSM8K")]:
        d_t = dev[dev["task"] == task]
        h_t = ho[ho["task"] == task]
        ax.scatter(
            d_t["ce_q"],
            d_t["gap"],
            facecolors=color if task == "viggo" else "white",
            marker="o",
            s=30,
            alpha=0.88,
            edgecolors=NAVY if task == "viggo" else "#AE461E",
            linewidths=0.4,
        )
        ax.scatter(
            h_t["ce_q"],
            h_t["gap"],
            facecolors=color if task == "viggo" else "white",
            marker="^",
            s=46,
            alpha=0.95,
            edgecolors=NAVY if task == "viggo" else "#AE461E",
            linewidths=0.6,
        )
        ax_log = np.log(np.maximum(d_t["ce_q"].to_numpy(dtype=float), 1e-12))
        slope, intercept = np.polyfit(ax_log, d_t["gap"].to_numpy(dtype=float), 1)
        x_lo = float(d_t["ce_q"].min())
        x_hi = float(d_t["ce_q"].max())
        xs = np.linspace(x_lo, x_hi, 120)
        ax.plot(
            xs,
            intercept + slope * np.log(xs),
            color=color,
            lw=1.5,
            ls="-" if task == "viggo" else "--",
            marker="o",
            markerfacecolor=color if task == "viggo" else "white",
            markevery=[],
            label=label,
        )

    ax.axhline(evidence.PASS_MARGIN, color=DARK, lw=1.0, ls=":", alpha=0.85)
    ax.text(
        0.55,
        evidence.PASS_MARGIN - 2.4,
        "\u22122 points",
        ha="left",
        va="top",
        fontsize=9.2,
        color=DARK,
    )
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.set_ylim(-32, 5)
    ax.set_yticks([-30, -20, -10, 0])
    ax.set_xlabel("Validation loss before fine-tuning (log scale)")
    ax.set_ylabel("Offsets minus LoRA (points)")
    task_lines, _ = ax.get_legend_handles_labels()
    markers = [
        Line2D([], [], marker=marker, color=GRAY, linestyle="none", markersize=5, label=label)
        for marker, label in [("o", "Development models"), ("^", "Unseen models")]
    ]
    ax.legend(
        handles=[*task_lines, *markers],
        frameon=False,
        loc="lower left",
        fontsize=8.9,
        ncol=2,
        columnspacing=0.8,
        handlelength=1.7,
        handletextpad=0.25,
    )
    clean_axes(ax)

    fig.tight_layout()
    fig.savefig(OUT / "probes.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_grouping_transfer() -> None:
    mat = evidence.coverage_comparison()
    tasks = list(mat.index)
    tlabels = [evidence.TASKS[t] for t in tasks]
    raw = evidence.load("grouping_runs")
    n_prompts = int(raw.loc[raw.task.isin(tasks), "n"].unique().item())
    counts = evidence.grouping().pivot(index="task", columns="method", values="correct").loc[tasks]
    km = (counts.kmeans - counts.original).to_numpy(dtype=int)
    an = (counts.anneal - counts.original).to_numpy(dtype=int)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.75, 2.35), gridspec_kw={"width_ratios": [1.12, 1]}
    )

    arr = mat.to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("coverage", ["#F1F6FC", "#B1D4F6", "#00234B"])
    image = ax1.pcolormesh(
        np.arange(mat.shape[1] + 1) - 0.5,
        np.arange(mat.shape[0] + 1) - 0.5,
        arr,
        cmap=cmap,
        vmin=0,
        vmax=65,
    )
    ax1.invert_yaxis()
    scale = fig.colorbar(image, ax=ax1, fraction=0.045, pad=0.04, ticks=[0, 20, 40, 60])
    if scale.solids is not None:
        scale.solids.set_rasterized(False)
        scale.solids.set_edgecolor("face")
    scale.ax.tick_params(labelsize=8.5, length=2)
    scale.outline.set_linewidth(0.5)
    for r in range(len(tasks)):
        for c in range(mat.shape[1]):
            val = arr[r, c]
            tcol = "white" if val >= 48.0 else DARK
            ax1.text(c, r, f"{val:.1f}%", ha="center", va="center", fontsize=10.0, color=tcol)
    ax1.set_xticks(range(mat.shape[1]))
    ax1.set_xticklabels(["Original", *tlabels])
    ax1.set_yticks(range(len(tasks)))
    ax1.set_yticklabels(tlabels)
    ax1.set_xlabel("Source of offset groups")
    ax1.set_ylabel("Task evaluated", labelpad=7)
    ax1.set_title(
        "(a) Coverage of the initial update",
        loc="left",
        pad=7,
    )
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_xticks(np.arange(mat.shape[1] - 1) + 0.5, minor=True)
    ax1.set_yticks(np.arange(len(tasks) - 1) + 0.5, minor=True)
    ax1.grid(which="minor", color="white", lw=2)
    ax1.tick_params(which="both", length=0)
    ax1.axvline(0.5, lw=0.85, color=GRAY)

    y = np.arange(len(tasks))
    h = 0.34
    ax2.barh(
        y - h / 2, km, height=h, color=BLUE, edgecolor=DARK, linewidth=0.55, label=r"$k$-means"
    )
    ax2.barh(
        y + h / 2,
        an,
        height=h,
        color=CORAL,
        edgecolor=DARK,
        linewidth=0.55,
        hatch="////",
        label="Annealing",
    )
    ax2.axvline(0, color=DARK, lw=0.9)
    ax2.set_ylim(len(tasks) - 0.5, -0.5)

    for yi, v in zip(y - h / 2, km, strict=True):
        offset = 0.45 if v >= 0 else -0.45
        ha = "left" if v >= 0 else "right"
        lbl = f"+{v}" if v > 0 else f"\u2212{abs(v)}"
        ax2.text(v + offset, yi, lbl, va="center", ha=ha, fontsize=9.8, color=DARK)
    for yi, v in zip(y + h / 2, an, strict=True):
        offset = 0.45 if v >= 0 else -0.45
        ha = "left" if v >= 0 else "right"
        lbl = f"+{v}" if v > 0 else f"\u2212{abs(v)}"
        ax2.text(v + offset, yi, lbl, va="center", ha=ha, fontsize=9.8, color=DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(tlabels)
    ax2.set_xlim(-14, 12)
    ax2.set_xticks([-10, -5, 0, 5, 10])
    ax2.set_xlabel(f"Change in correct answers (out of {n_prompts})")
    ax2.set_title("(b) Change after 32 training updates", loc="left", pad=7)
    ax2.legend(frameon=False, loc="lower right", ncol=1)
    clean_axes(ax2)
    ax2.grid(True, axis="x", linestyle="--", linewidth=0.65, color="#cccccc", alpha=0.8)
    ax2.grid(False, axis="y")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "grouping_transfer.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_activation() -> None:
    fig = plt.figure(figsize=(7.8, 2.67))
    similar = fig.add_axes((0.062, 0.591, 0.37, 0.215))
    size = fig.add_axes((0.062, 0.143, 0.37, 0.215))
    right = fig.add_axes((0.560, 0.156, 0.425, 0.719))
    paths = activation.paths()
    order = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    blocks = sorted(paths.block.unique())
    for i, block in enumerate(blocks):
        similar.text(i * 8 + 3.4, -0.75, f"Block {block}", ha="center", va="center", fontsize=9)
    for index, bits in enumerate((2, 3)):
        sample = paths.loc[bits]
        closer = (
            sample.pivot(index="block", columns="projection", values="enrich.dh.improving")
            .loc[blocks, order]
            .lt(0)
        )
        for i, row in enumerate(closer.to_numpy()):
            similar.barh(
                index,
                0.83,
                left=8 * i + np.arange(len(row)),
                height=0.57,
                edgecolor=NAVY,
                color=[BLUE if passed else "white" for passed in row],
                lw=0.53,
            )
        similar.text(
            23.4, index, f"{int(closer.sum().sum())}/{closer.size}", ha="left", va="center"
        )
        corr = sample["end.corr_size_logh"]
        median = float(corr.median())
        size.hlines(index, corr.min(), corr.max(), color=GRAY, lw=1)
        size.scatter(corr, [index] * len(corr), s=23, marker="|", color=GRAY, lw=0.85)
        size.scatter(
            [median], [index], marker="D", color=CORAL, edgecolor=DARK, s=36, lw=0.7, zorder=3
        )
        size.text(
            median + 0.078,
            index - 0.13,
            f"Median {median:.3f}".replace("-", "\u2212"),
            ha="left",
            va="bottom",
            fontsize=9,
        )
    similar.set(xlim=(-0.1, 27), xticks=[], ylim=(1.45, -1.05))
    size.set(xlim=(-1.02, 0.02), xticks=[-1, -0.75, -0.5, -0.25, 0], ylim=(1.50, -0.94))
    size.grid(axis="x", ls="--", lw=0.55, color="#c9c9c9")
    size.set_axisbelow(True)
    size.set_xlabel("Correlation of size with log mean activity", labelpad=3)
    for ax in (similar, size):
        ax.set_yticks([0, 1], ["2-bit", "3-bit"])
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    similar.set_title("(a) Grouping inputs of similar activity", loc="left", pad=14)
    size.set_title("(b) More active groups are smaller", loc="left", pad=5)
    r = activation.ratios()
    held = activation.matrices("hmass_w2_heldout")
    gain = (r.actorder - r["hmass0.25"]) / r.actorder * 100
    labels = ["Query", "Key", "Value", "Output", "Gate", "Up", "Down"]
    for block, marker, col, dy in [
        (6, "o", BLUE, -0.265),
        (19, "s", CORAL, 0),
        (27, "^", NAVY, 0.265),
    ]:
        sample = held.assign(gain=gain).query("block == @block").set_index("projection")
        right.scatter(
            sample.loc[order, "gain"],
            np.arange(7) + dy,
            marker=marker,
            facecolors=col if block != 19 else "white",
            edgecolors=DARK if block != 19 else "#AF481D",
            s=20,
            lw=0.85,
            label=f"Block {block}",
        )
    right.axvline(0, lw=0.9, color=GRAY, ls="--")
    right.set(
        xlim=(-2.5, 19.5),
        ylim=(6.56, -0.56),
        xticks=[0, 5, 10, 15],
        yticks=np.arange(7),
        yticklabels=labels,
        xlabel="Reduction in squared output error (%)",
    )
    right.legend(loc="upper right", frameon=False, fontsize=8.8, handlelength=1.1, labelspacing=0.3)
    right.set_title("(c) Ours vs. Sorted at two bits", loc="left", pad=7)
    clean_axes(right)
    right.grid(axis="x", visible=False)
    fig.savefig(OUT / "activation.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_paired() -> None:
    _, counts = activation.trained()
    fig, axes = plt.subplots(1, 3, figsize=(7.7, 2.1), sharey=True)
    for i, (case, ax) in enumerate(zip(activation.CASES, axes, strict=True)):
        part = counts.loc[case].reindex(activation.CONTROLS)
        y = np.arange(len(part))
        ax.barh(y, -part.loss, color=CORAL, hatch="////", height=0.53, edgecolor=DARK, lw=0.55)
        ax.barh(y, part.win, color=BLUE, height=0.53, edgecolor=DARK, lw=0.55)
        ax.axvline(0, lw=0.8, color="black")
        for j, (wins, losses) in enumerate(zip(part.win, part.loss, strict=True)):
            ax.text(-losses - 6, j, str(losses), ha="right", va="center", fontsize=9.1)
            ax.text(wins + 6, j, str(wins), ha="left", va="center", fontsize=9.1)
        ax.set_title(f"({chr(97 + i)}) {case}", pad=7)
        ax.set(
            xlim=(-230, 240),
            ylim=(2.5, -0.5),
            xticks=[-150, 0, 150],
            xticklabels=["150", "0", "150"],
        )
        ax.set_yticks(y, activation.CONTROLS)
        ax.set_xlabel("New errors        Corrections", fontsize=9.2)
        clean_axes(ax)
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(OUT / "paired_changes.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_remedies() -> None:
    e4 = evidence.load("e4_full")
    e3m = evidence.load("e3m_mixed")
    cells = evidence.load("e2_cells")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.85, 2.97))

    sub = e4[e4["setting"] == "2b g128"]
    agg = (
        sub.groupby("method")
        .agg(
            mb=("patch_bytes", lambda s: float(s.mean()) / 1e6),
            mean=("acc", "mean"),
            sd=("acc", "std"),
            seeds=("seed", "nunique"),
        )
        .reset_index()
    )

    lora_order = ["LoRA r1", "LoRA r4", "LoRA r16", "LoRA r64"]
    lora_df = agg.set_index("method").loc[lora_order].reset_index()
    ax1.errorbar(
        lora_df["mb"],
        lora_df["mean"],
        yerr=lora_df["sd"].fillna(0),
        color=CORAL,
        marker="o",
        ms=5.8,
        linestyle="none",
        elinewidth=1.2,
        capsize=2.5,
        markeredgecolor=DARK,
        markeredgewidth=0.5,
        label="LoRA",
    )
    for _, r in lora_df.iterrows():
        rank_num = str(r["method"]).split("r")[-1]
        if r["method"] == "LoRA r16":
            dy = 2.65
        elif r["method"] == "LoRA r64":
            dy = 2.15
        elif r["method"] == "LoRA r4":
            dy = -1.95
        else:
            dy = 2.0
        dx = 1.0 if r["method"] != "LoRA r64" else 0.81
        ax1.text(
            evidence.as_float(r["mb"]) * dx,
            evidence.as_float(r["mean"]) + dy,
            f"Rank {rank_num}",
            ha="center",
            va="center",
            fontsize=9.2,
            color=DARK,
        )

    meta_specs = [
        ("Offset", BLUE, "s", "Group offsets"),
        ("PEQA", NAVY, "^", "Scale tuning"),
        ("Offset+Scale", GRAY, "P", "Offsets + scales"),
    ]
    aidx = agg.set_index("method")
    for m, col, mk, lbl in meta_specs:
        r = aidx.loc[m]
        ax1.errorbar(
            evidence.as_float(r["mb"]),
            evidence.as_float(r["mean"]),
            yerr=evidence.as_float(r["sd"]),
            color=col,
            marker=mk,
            ms=5.0 if m == "Offset" else 6.0,
            lw=0,
            elinewidth=1.2,
            capsize=2.5,
            markeredgecolor=DARK,
            markeredgewidth=0.55,
            label=lbl,
        )

    flip_methods = ["Offset+Flips 0.1%", "Offset+Flips 1%"]
    f_df = aidx.loc[flip_methods].reset_index()
    eb = ax1.errorbar(
        f_df["mb"],
        f_df["mean"],
        yerr=f_df["sd"].fillna(0),
        color=GRAY,
        marker="D",
        mfc="white",
        mec=DARK,
        mew=0.8,
        ms=4.0,
        lw=0,
        elinewidth=1.0,
        capsize=2.2,
        label="Offsets + flips",
    )
    for bar in eb[2]:
        bar.set_linestyle("--")

    for row, shift in zip(f_df.itertuples(), [(29, 11), (23, -12)], strict=True):
        ax1.annotate(
            str(row.method).split()[-1],
            (row.mb, row.mean),
            xytext=shift,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8.7,
            arrowprops={"arrowstyle": "-", "color": DARK, "lw": 0.6, "shrinkB": 3},
        )
    ax1.set_xscale("log")
    ax1.minorticks_off()
    ax1.set_xlim(1.3, 220)
    ax1.set_xticks([2, 5, 10, 25, 50, 100])
    ax1.set_xticklabels(["2", "5", "10", "25", "50", "100"])
    ax1.set_ylim(64, 90)
    ax1.set_yticks([65, 70, 75, 80, 85, 90])
    ax1.set_xlabel("Task patch size (MB, log scale)")
    ax1.set_ylabel("ViGGO test accuracy (%)")
    ax1.set_title("(a) Storage per task", loc="left", pad=6)
    ax1.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
        loc="lower left",
        fontsize=9,
        handletextpad=0.3,
        labelspacing=0.32,
    )
    clean_axes(ax1)

    sub_m = e3m[(e3m["task"] == "viggo") & (e3m["method"] == "mu") & np.isclose(e3m["lr"], 0.1)]
    fracs = [0.0, 2.0, 5.0, 10.0, 25.0]
    base_mu = evidence.as_float(aidx.loc["Offset", "mean"])
    unif_g64 = evidence.as_float(
        cells[
            (cells["model"] == "q3-1.7b")
            & (cells["task"] == "viggo")
            & (cells["bits"] == 2)
            & (cells["gs"] == 64)
        ]["mu"].iloc[0]
    )
    lora_r64 = evidence.as_float(aidx.loc["LoRA r64", "mean"])

    probe_y = [base_mu]
    rand_y = [base_mu]
    for f in (0.02, 0.05, 0.10, 0.25):
        probe_y.append(
            float(
                sub_m[(sub_m["arm"] == "probe_err") & np.isclose(sub_m["mix_frac"], f)][
                    "acc"
                ].mean()
            )
        )
        rand_y.append(
            float(
                sub_m[(sub_m["arm"] == "random") & np.isclose(sub_m["mix_frac"], f)]["acc"].mean()
            )
        )

    ax2.plot(
        fracs,
        probe_y,
        color=CORAL,
        marker="s",
        ms=5.8,
        lw=1.7,
        markeredgecolor=DARK,
        markeredgewidth=0.5,
        ls="--",
        label="High-error layers",
    )
    ax2.plot(
        fracs,
        rand_y,
        color=BLUE,
        marker="o",
        ms=5.8,
        lw=1.7,
        markeredgecolor=DARK,
        markeredgewidth=0.5,
        label="Random layers",
    )
    for f in (0.05, 0.10):
        vals = sub_m[(sub_m["arm"] == "random") & np.isclose(sub_m["mix_frac"], f)]["acc"].to_list()
        ax2.plot([f * 100, f * 100], [min(vals), max(vals)], color=BLUE, lw=1.1, alpha=0.6)

    ax2.axhline(
        unif_g64,
        color=NAVY,
        lw=1.3,
        ls="-.",
        label="Offsets, group size 64",
    )
    ax2.axhline(
        lora_r64,
        color=CORAL,
        lw=1.2,
        ls=":",
        label="LoRA (rank 64), group size 128",
    )

    ax2.set_xlim(-1, 27)
    ax2.set_xticks([0, 5, 10, 15, 20, 25])
    ax2.set_ylim(64, 90)
    ax2.set_yticks([65, 70, 75, 80, 85, 90])
    ax2.set_xlabel("Weights upgraded to 3-bit, group size 64 (%)")
    ax2.set_ylabel("ViGGO test accuracy (%)")
    ax2.set_title("(b) Choosing weights for higher precision", loc="left", pad=6)
    ax2.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
        loc="lower right",
        fontsize=9.0,
        labelspacing=0.28,
    )
    clean_axes(ax2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "remedies.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    evidence.verify()
    OUT.mkdir(exist_ok=True)
    style()
    write_palette()
    plot_probes()
    plot_grouping_transfer()
    plot_activation()
    plot_paired()
    plot_remedies()


if __name__ == "__main__":
    main()
