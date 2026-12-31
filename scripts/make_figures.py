"""Render the report figures from the committed experiment summaries."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, GRAY = "#1e293b", "#68758a"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titleweight": "bold",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.facecolor": "white", "figure.facecolor": "white",
}
NAMES = {
    "E01": "Logistic Regression (local)", "E02": "Logistic Regression (all)",
    "E03": "Random Forest (local)", "E04": "Random Forest (all)",
    "E05": "XGBoost (local), được chọn", "E06": "XGBoost (all)",
    "E07": "MLP (local)", "E08": "MLP (all)",
    "E09": "GCN (local)", "E12": "GCN (all)",
    "E10": "GraphSAGE (local)", "E13": "GraphSAGE (all)",
    "E11": "GAT (local)", "E14": "GAT (all)",
    "E15/in_sample": "RF + GCN (local), học chung nhãn", "E15/holdout": "RF + GCN (local), tách bước",
    "E16/in_sample": "RF + GraphSAGE (local), học chung nhãn",
    "E16/holdout": "RF + GraphSAGE (local), tách bước",
    "E17/in_sample": "RF + GCN (all), học chung nhãn", "E17/holdout": "RF + GCN (all), tách bước",
}
IBM_NAMES = {
    "I01": "XGBoost, chỉ giao dịch",
    "I02": "XGBoost + đặc trưng đồ thị, được chọn",
    "I03": "MLP",
    "I04": "GINE, theo dòng tiền",
    "I05": "GINE hai chiều",
    "I01N": "XGBoost, chỉ giao dịch, bỏ hình thức",
    "I02N": "XGBoost + đặc trưng đồ thị, bỏ hình thức",
    "I05N": "GINE hai chiều, bỏ hình thức",
}
SOURCES = (
    "baseline_val_summary",
    "neural_val_summary",
    "hybrid_val_summary",
    "ablation_val_summary",
    "final_test_summary",
    "final_test_by_step",
    "final_comparisons",
    "ibm_val_summary",
    "ibm_test_summary",
    "ibm_test_patterns",
    "rolling_by_step",
)


def style_axis(ax, grid_axis):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#e5ebf2")


def save(fig, output, filename):
    fig.text(0.02, 0.014, f"Nguồn: reports/{filename}", color=GRAY, fontsize=10)
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def plot_ap_dumbbell(points, names, title, source_filename, output, xlim=(0, 1.02)):
    points = points.sort_values("average_precision_mean_test", ascending=False)
    ranks = range(len(points))
    val_ap = points["average_precision_mean_val"]
    test_ap = points["average_precision_mean_test"]

    fig, ax = plt.subplots(figsize=(9, 2 + 0.28 * len(points)), layout="constrained")
    style_axis(ax, "x")
    ax.hlines(ranks, test_ap, val_ap, color="#b4bfcc", linewidth=1.4)
    ax.scatter(val_ap, ranks, color=BLUE, marker="o", label="Validation", zorder=3)
    ax.scatter(test_ap, ranks, color=ORANGE, marker="D", label="Test", zorder=3)
    ax.set(yticks=ranks, yticklabels=points["run"].map(names), xlabel="Average Precision (AP)", xlim=xlim)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", pad=38)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False)
    save(fig, output, source_filename)


def plot_test_ap(validation, test, output):
    main_runs = validation.loc[~validation["experiment"].str.endswith(("T", "H"))].copy()
    hybrid = main_runs["mode"].notna()
    main_runs["run"] = main_runs["experiment"]
    main_runs.loc[hybrid, "run"] += "/" + main_runs.loc[hybrid, "mode"]
    points = main_runs.merge(test, on="run", suffixes=("_val", "_test"), validate="one_to_one")
    plot_ap_dumbbell(
        points,
        NAMES,
        "AP trên validation và test",
        "{baseline,neural,hybrid}_val_summary.csv · final_test_summary.csv",
        output,
    )


def plot_ibm_ap(validation, test, output):
    points = validation.merge(test, on="run", suffixes=("_val", "_test"), validate="one_to_one")
    max_ap = max(points["average_precision_mean_val"].max(), points["average_precision_mean_test"].max())
    # Pad slightly below zero so runs near 0.01 (I01N) are not clipped against the left edge.
    xlim = (-0.015, min(1.02, max(0.62, max_ap + 0.05)))
    plot_ap_dumbbell(
        points,
        IBM_NAMES,
        "Đồ thị tăng mạnh AP; XGBoost + đồ thị cao nhất",
        "ibm_val_summary.csv · ibm_test_summary.csv",
        output,
        xlim=xlim,
    )


def plot_ibm_patterns(patterns, output):
    models = (
        ("I02", BLUE, "o", 4),
        ("I05", ORANGE, "s", 3),
        ("I01", GREEN, "^", 3),
    )
    subset = patterns.loc[patterns["run"].isin([run for run, *_ in models])]
    recalls = subset.pivot(index="pattern", columns="run", values="recall")
    counts = subset.groupby("pattern")["n"].first()
    structured = recalls.drop(index="NONE", errors="ignore").sort_values("I02", ascending=False).index.tolist()
    order = structured + (["NONE"] if "NONE" in recalls.index else [])
    recalls = recalls.loc[order]
    counts = counts.loc[order]
    ranks = range(len(order))

    labels = [
        f"{'Không thuộc kiểu nào' if pat == 'NONE' else pat.capitalize()} (n = {int(counts[pat])})"
        for pat in order
    ]
    fig, ax = plt.subplots(figsize=(9, 2.2 + 0.34 * len(order)), layout="constrained")
    style_axis(ax, "x")
    ax.hlines(ranks, recalls.min(axis=1), recalls.max(axis=1), color="#b4bfcc", linewidth=1.4, zorder=2)
    for run, color, marker, zorder in models:
        ax.scatter(
            recalls[run], ranks, color=color, marker=marker, s=48, label=IBM_NAMES[run], zorder=zorder
        )
    if structured and "NONE" in recalls.index:
        ax.axhline(len(structured) - 0.5, color="#cbd5e1", linestyle="--", linewidth=1.1, zorder=0)
    ax.set(
        yticks=ranks,
        yticklabels=labels,
        xlabel="Tỷ lệ giao dịch rửa tiền được phát hiện trên test (recall)",
        xlim=(-0.02, 1.02),
    )
    ax.invert_yaxis()
    ax.set_title("Cả ba mô hình gần như bỏ sót nhóm không thuộc kiểu nào", loc="left", pad=52)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=9.5, columnspacing=1.2
    )
    save(fig, output, "ibm_test_patterns.csv")


def plot_drift(by_step, output):
    runs = ["E05", "E07", "E10", "E17/holdout"]
    steps = range(35, 50)
    rows = by_step.loc[by_step["time_step"].isin(steps) & by_step["run"].isin(runs)]
    ap = rows.groupby(["time_step", "run"])["average_precision"].mean().unstack().reindex(steps)
    illicit = rows.groupby("time_step")["illicit"].first().reindex(steps)

    fig, (ax, counts) = plt.subplots(
        2, 1, sharex=True, height_ratios=(3, 1), figsize=(9, 5.5), layout="constrained"
    )
    for run, color, marker, line in zip(
        runs, [BLUE, GREEN, ORANGE, INK], ["o", "^", "s", "D"], ["-", "--", "-.", ":"]
    ):
        ax.plot(steps, ap[run], color=color, marker=marker, linestyle=line, label=NAMES[run], markersize=4)
    counts.bar(steps, illicit, color=BLUE, width=0.67, alpha=0.72)
    for panel in (ax, counts):
        style_axis(panel, "y")
        panel.axvline(43, color=GRAY, linestyle="--", linewidth=1.2, zorder=0)
    ax.set(ylabel="AP trung bình theo seed", ylim=(0, 1.05), xlim=(34.5, 49.5))
    ax.set_title("AP giảm mạnh từ bước 43", loc="left", pad=38)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=4, frameon=False, fontsize=9)
    counts.set(xlabel="Bước thời gian", ylabel="Số giao dịch\nbất hợp pháp", xticks=steps)
    counts.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    for label in counts.get_xticklabels():
        if label.get_text() == "43":
            label.set_fontweight("bold")
    save(fig, output, "final_test_by_step.csv")


def plot_hybrid_leakage(comparisons, output):
    ap = comparisons.loc[
        comparisons["metric"].eq("average_precision") & comparisons["period"].eq("all")
    ].set_index(["a", "b"])
    runs = ["E15", "E16", "E17"]
    ranks = pd.Series(range(len(runs)))
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    style_axis(ax, "x")
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1.2, zorder=0)
    for mode, label, controls, offset, color, marker in (
        ("in_sample", "GNN và rừng học chung nhãn", ["E03", "E03", "E04"], -0.15, ORANGE, "s"),
        ("holdout", "Tách bước thời gian", ["E03H/holdout", "E03H/holdout", "E04H/holdout"], 0.15, GREEN, "o"),
    ):
        points = ap.loc[list(zip([f"{run}/{mode}" for run in runs], controls))]
        positions = ranks + offset
        ax.hlines(positions, points["low"], points["high"], color=color, linewidth=2)
        ax.scatter(points["difference"], positions, color=color, marker=marker, label=label, zorder=3)
    ax.set(
        yticks=ranks,
        yticklabels=["RF + GCN (local)", "RF + GraphSAGE (local)", "RF + GCN (all)"],
        xlabel="AP mô hình kết hợp − AP đối chứng (khoảng tin cậy 95%)",
        ylim=(len(runs) - 0.5, -0.5),
    )
    ax.set_title("Thêm embedding làm giảm AP trên test", loc="left", pad=38)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False)
    save(fig, output, "final_comparisons.csv")


def plot_edge_ablation(ablation, output):
    variants = ["base", "no_edges", "random_edges", "degree_preserving"]
    points = ablation.set_index("variant").loc[variants]
    ap = points["average_precision_mean"]
    ranks = range(len(variants))
    fig, ax = plt.subplots(figsize=(8, 3.25), layout="constrained")
    style_axis(ax, "x")
    ax.scatter(ap, ranks, color=[BLUE, GRAY, ORANGE, GREEN], s=47, zorder=3)
    for rank, value in zip(ranks, ap):
        ax.annotate(
            f"{value:.3f}".replace(".", ","), (value, rank), xytext=(8, 0),
            textcoords="offset points", va="center",
        )
    ax.set(
        yticks=ranks,
        yticklabels=["Cạnh thật", "Không cạnh", "Cạnh ngẫu nhiên", "Cạnh giữ bậc"],
        xlabel="AP validation (trung bình theo seed)",
        ylim=(len(variants) - 0.5, -0.5),
        xlim=(ap.min() - 0.015, ap.max() + 0.025),
    )
    ax.set_title("GraphSAGE đạt AP cao nhất với cạnh thật", loc="left", pad=14)
    save(fig, output, "ablation_val_summary.csv")


def plot_rolling(by_step, output):
    steps = list(range(43, 50))
    rows = by_step.loc[by_step["time_step"].isin(steps)].copy()
    rows["detected"] = rows["recall"] * rows["illicit"]
    detected = rows.groupby(["time_step", "run"])["detected"].mean().unstack().reindex(steps)
    illicit = rows.groupby("time_step")["illicit"].first().reindex(steps)

    positions = pd.Series(range(len(steps)), dtype=float)
    width = 0.25
    series = (
        (-width, illicit, GRAY, 0.45, "Tổng số"),
        (0.0, detected["E05"], BLUE, 1.0, "Giữ nguyên mô hình"),
        (width, detected["E05/refit"], ORANGE, 1.0, "Huấn luyện lại sau mỗi bước"),
    )

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    style_axis(ax, "y")
    max_value = max(illicit.max(), detected[["E05", "E05/refit"]].max().max())
    for offset, values, color, alpha, label in series:
        bars = ax.bar(
            positions + offset, values, width=width, color=color, alpha=alpha, label=label, zorder=3
        )
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.0f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color=INK,
            )
    ax.set(
        xticks=positions,
        xticklabels=[str(step) for step in steps],
        xlabel="Bước thời gian",
        ylabel="Số giao dịch bất hợp pháp",
        ylim=(0, max_value * 1.16),
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_title("Huấn luyện lại sau mỗi bước chỉ hồi phục rõ từ bước 48", loc="left", pad=38)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, frameon=False, fontsize=10)
    save(fig, output, "rolling_by_step.csv")


def main(root: Path = ROOT) -> None:
    reports = root / "reports"
    for source in SOURCES:
        path = reports / f"{source}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing report CSV: {path}")
    data = {source: pd.read_csv(reports / f"{source}.csv") for source in SOURCES}
    validation = pd.concat(
        [data[f"{suite}_val_summary"] for suite in ("baseline", "neural", "hybrid")], ignore_index=True
    )
    output = root / "docs" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        plot_test_ap(validation, data["final_test_summary"], output / "test_ap.png")
        plot_drift(data["final_test_by_step"], output / "drift.png")
        plot_hybrid_leakage(data["final_comparisons"], output / "hybrid_leakage.png")
        plot_edge_ablation(data["ablation_val_summary"], output / "edge_ablation.png")
        plot_ibm_ap(data["ibm_val_summary"], data["ibm_test_summary"], output / "ibm_ap.png")
        plot_ibm_patterns(data["ibm_test_patterns"], output / "ibm_patterns.png")
        plot_rolling(data["rolling_by_step"], output / "rolling.png")


if __name__ == "__main__":
    main()
