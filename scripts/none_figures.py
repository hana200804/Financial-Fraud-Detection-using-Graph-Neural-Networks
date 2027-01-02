"""Render the NONE-investigation figures from reports/none_*.csv summaries."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binom

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

if __package__:
    from .make_figures import BLUE, GRAY, GREEN, INK, ORANGE, STYLE, save, style_axis
else:
    from make_figures import BLUE, GRAY, GREEN, INK, ORANGE, STYLE, save, style_axis

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("kinds", "twins", "big_payers", "runs", "ceiling")
KINDS = ("big_payer", "one_off", "other")
CEILINGS = (("none", "Trần (72 giờ)", GRAY), ("none_both", "Trần (cả hai)", ORANGE))
MIN_PAYER_ROWS = 1000
LABELS = {
    "none": "Lịch sử 72 giờ", "none_life": "Thêm trí nhớ dài", "none_owner": "Thêm chủ tài khoản",
    "none_both": "Thêm cả hai", "big_payer": "Tài khoản chi trả lớn", "one_off": "Khoản ACH một lần", "other": "Còn lại",
}
RUN_STYLES = {
    "none": (GRAY, "o", "-", 1.9), "none_life": (BLUE, "s", "-.", 2.0),
    "none_owner": (GREEN, "^", ":", 2.1), "none_both": (ORANGE, "D", "-", 2.2),
}
RUNS = tuple(RUN_STYLES)
GNN_LABELS = {
    "none": "XGBoost, 72 giờ",
    "none_gnn": "GNN, 72 giờ mỗi bước",
    "none_both": "XGBoost, thêm thông tin",
    "none_gnn_both": "GNN, thêm thông tin",
    "none_blend": "Ghép hai mô hình",
}
GNN_STYLES = {
    "none": (BLUE, "o", "--", 1.9, False),
    "none_gnn": (ORANGE, "D", "--", 1.9, False),
    "none_both": (BLUE, "o", "-", 2.2, True),
    "none_gnn_both": (ORANGE, "D", "-", 2.2, True),
    "none_blend": (GREEN, "^", "-.", 2.1, True),
}
GNN_RUNS = tuple(GNN_STYLES)


def load_datasets(reports: Path) -> list[tuple[str, dict[str, pd.DataFrame]]]:
    """Load HI-Small CSVs (required) and HI-Medium CSVs (optional, all-or-none)."""
    def read_group(prefix: str) -> dict[str, pd.DataFrame]:
        paths = {name: reports / f"{prefix}{name}.csv" for name in TABLES}
        missing = [p for p in paths.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing report CSV: {missing[0]}")
        return {name: pd.read_csv(path) for name, path in paths.items()}

    datasets = [("HI-Small", read_group("none_"))]
    if not any((reports / f"none_final_{name}.csv").is_file() for name in TABLES):
        print("No HI-Medium tables (reports/none_final_*.csv) yet, drawing HI-Small only")
        return datasets
    return [*datasets, ("HI-Medium", read_group("none_final_"))]


def lottery_band(rows, pooled_rate: float, confidence: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Exact binomial confidence interval for the NONE rate at each transaction count."""
    n = np.asarray(rows, dtype=int)
    low, high = binom.interval(confidence, n, pooled_rate)
    return np.asarray(low, dtype=float) / n, np.asarray(high, dtype=float) / n


def found_rates(runs: pd.DataFrame, ceiling: pd.DataFrame) -> tuple[list[int], pd.DataFrame, pd.DataFrame]:
    """Mean NONE discovery rate (none / none_total) over seeds for runs and ceiling models."""
    sub = runs.loc[runs["period"].eq("all") & runs["run"].isin(RUNS)].copy()
    ks = sorted(int(k) for k in sub["k"].unique())
    sub["rate"] = sub["none"].astype(float) / sub["none_total"].astype(float)
    run_means = sub.groupby(["run", "k"])["rate"].mean().unstack().reindex(index=RUNS, columns=ks)
    ceil_names = [name for name, *_ in CEILINGS]
    csub = ceiling.loc[ceiling["model"].eq("ceiling") & ceiling["run"].isin(ceil_names)].copy()
    for k in ks:
        csub[k] = csub[f"none_at_{k}"].astype(float) / csub["none_total"].astype(float)
    return ks, run_means, csub.groupby("run")[ks].mean().reindex(index=ceil_names, columns=ks)


def gnn_found_rates(runs: pd.DataFrame) -> tuple[list[int], pd.DataFrame]:
    """Mean NONE discovery rate (none / none_total) over seeds for the N7 GNN runs."""
    sub = runs.loc[runs["period"].eq("all") & runs["run"].isin(GNN_RUNS)].copy()
    ks = sorted(int(k) for k in sub["k"].unique())
    sub["rate"] = sub["none"].astype(float) / sub["none_total"].astype(float)
    return ks, sub.groupby(["run", "k"])["rate"].mean().unstack().reindex(index=GNN_RUNS, columns=ks)


def _spread_positions(values: np.ndarray, min_gap: float, lower: float, upper: float) -> np.ndarray:
    pos = np.asarray(values, dtype=float).copy()
    order = np.argsort(pos, kind="mergesort")
    placed = np.clip(pos[order], lower, upper)
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    if len(placed) and placed[-1] > upper:
        placed[-1] = upper
        for i in range(len(placed) - 2, -1, -1):
            placed[i] = min(placed[i], placed[i + 1] - min_gap)
    pos[order] = np.clip(placed, lower, upper)
    return pos


def _log_ticks(lo: float, hi: float) -> list[int]:
    decades = range(int(np.floor(np.log10(max(lo, 1)))), int(np.ceil(np.log10(max(hi, 1)))) + 1)
    ticks = [m * 10 ** d for d in decades for m in (1, 2, 5) if lo <= m * 10 ** d <= hi]
    if len(ticks) > 5:
        ticks = [m * 10 ** d for d in decades for m in (1, 3) if lo <= m * 10 ** d <= hi]
    return ticks or [int(round(lo)), int(round(hi))]


def _panels(n: int, size_one: tuple[float, float], size_two: tuple[float, float], sharey: bool = False):
    fig, axes = plt.subplots(1, n, sharey=sharey, figsize=size_one if n == 1 else size_two, layout="constrained")
    return fig, ([axes] if n == 1 else list(axes))


def plot_kinds(datasets: list[tuple[str, dict[str, pd.DataFrame]]], output: Path) -> None:
    n, y = len(datasets), np.arange(len(KINDS))
    fig, axes = _panels(n, (7.8, 4.1), (11.0, 4.1), sharey=True)
    for (name, tables), ax in zip(datasets, axes):
        style_axis(ax, "x")
        kinds = tables["kinds"].loc[lambda d: d["group"].eq("NONE")].set_index("kind").reindex(KINDS)
        twins = tables["twins"].loc[lambda d: d["group"].eq("NONE")].set_index("kind").reindex(KINDS)
        total, rows = kinds["share"].fillna(0.0).to_numpy(float), kinds["rows"].fillna(0).to_numpy(int)
        twin_part = total * twins["share"].fillna(0.0).to_numpy(float)
        ax.barh(y, twin_part, height=0.55, color=ORANGE, edgecolor="white", linewidth=0.9, hatch="///", label="Có bản sao hợp pháp y hệt", zorder=3)
        ax.barh(y, np.maximum(total - twin_part, 0.0), left=twin_part, height=0.55, color=BLUE, edgecolor="white", linewidth=0.9, label="Không có bản sao hợp pháp", zorder=3)
        for yi, s, r in zip(y, total, rows):
            ax.annotate(f"{r:,} ({s * 100:.1f}%)", (s, yi), xytext=(6, 0), textcoords="offset points", va="center", ha="left", fontsize=9.5, color=INK)
        ax.set(yticks=y, yticklabels=[LABELS[k] for k in KINDS], xlim=(0, max(float(total.max()) * 1.42, 0.25)), xlabel="Tỷ trọng trong nhóm NONE")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "" if v > 1.001 else f"{v * 100:.0f}%"))
        ax.set_title(name, loc="left", fontsize=11, pad=6)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.13), ncols=2, frameon=False, fontsize=10)
    fig.suptitle("Phân bố nhóm NONE theo loại giao dịch và bản sao hợp pháp", x=0.02, ha="left", fontweight="bold", fontsize=12.5)
    save(fig, output, "none_kinds.csv · none_twins.csv" if n == 1 else "none_{kinds,twins}.csv · none_final_{kinds,twins}.csv")


def plot_lottery(datasets: list[tuple[str, dict[str, pd.DataFrame]]], output: Path) -> None:
    n = len(datasets)
    fig, axes = _panels(n, (7.8, 4.7), (11.0, 4.7))
    for (name, tables), ax in zip(datasets, axes):
        style_axis(ax, "y")
        el = tables["big_payers"].loc[lambda d: d["rows"] >= MIN_PAYER_ROWS]
        if el.empty:
            ax.text(0.5, 0.5, "Không có tài khoản đạt ngưỡng 1.000 giao dịch", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(name, loc="left", fontsize=11, pad=6)
            continue
        pooled = float(el["none"].sum()) / float(el["rows"].sum())
        r_min, r_max = int(el["rows"].min()), int(el["rows"].max())
        grid = np.unique(np.round(np.geomspace(max(1, int(r_min * 0.85)), max(r_min + 2, int(r_max * 1.18)), 220)).astype(int))
        lo_g, hi_g = lottery_band(grid, pooled)
        ax.fill_between(grid, lo_g * 100, hi_g * 100, color=BLUE, alpha=0.14, zorder=1)
        ax.plot(grid, lo_g * 100, grid, hi_g * 100, color=BLUE, linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)
        ax.axhline(pooled * 100, color=INK, linestyle="--", linewidth=1.3, zorder=2)
        lo_p, hi_p = lottery_band(el["rows"], pooled)
        rates = el["rate"].to_numpy(float)
        inside = (rates >= lo_p - 1e-12) & (rates <= hi_p + 1e-12)
        ax.scatter(el["rows"][inside], rates[inside] * 100, color=BLUE, marker="o", s=48, edgecolor="white", linewidth=0.6, zorder=4)
        ax.scatter(el["rows"][~inside], rates[~inside] * 100, facecolor="white", edgecolor=ORANGE, marker="D", s=52, linewidth=1.6, zorder=5)
        ticks = _log_ticks(float(grid[0]), float(grid[-1]))
        ax.set(xscale="log", xticks=ticks, xticklabels=[f"{t:,}" for t in ticks], xlim=(grid[0], grid[-1]),
               ylim=(0, max(float(rates.max()), float(hi_g.max()), pooled) * 100 * 1.18 + 0.02), xlabel="Số giao dịch trong kỳ chấm (thang log)")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(f"{name} (n = {len(el)}, tỷ lệ chung: {pooled * 100:.2f}%)", loc="left", fontsize=11, pad=6)
    axes[0].set_ylabel("Tỷ lệ giao dịch NONE (%)")
    handles = [
        Line2D([], [], color=BLUE, marker="o", linestyle="None", markersize=6.5, label="Trong khoảng 95%"),
        Line2D([], [], color=ORANGE, marker="D", markerfacecolor="white", markeredgewidth=1.5, linestyle="None", markersize=6.5, label="Ngoài khoảng 95%"),
        Line2D([], [], color=INK, linestyle="--", linewidth=1.3, label="Tỷ lệ chung"),
        Patch(facecolor=BLUE, alpha=0.18, edgecolor=BLUE, linestyle=":", label="Khoảng 95% (nhị thức)"),
    ]
    axes[0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.11), ncols=2, frameon=False, fontsize=9.5, columnspacing=1.2)
    fig.suptitle("Tỷ lệ giao dịch NONE theo quy mô tài khoản chi trả lớn", x=0.02, ha="left", fontweight="bold", fontsize=12.5)
    save(fig, output, "none_big_payers.csv" if n == 1 else "none_big_payers.csv · none_final_big_payers.csv")


def plot_found(datasets: list[tuple[str, dict[str, pd.DataFrame]]], output: Path) -> None:
    n = len(datasets)
    parsed = [(name, found_rates(tables["runs"], tables["ceiling"])) for name, tables in datasets]
    ymax = max(min(1.05, max(max(float(rm.max().max()), float(cm.max().max())) for _, (_, rm, cm) in parsed) * 1.16), 0.12)
    fig, axes = _panels(n, (8.6, 4.7), (11.4, 4.7), sharey=True)
    for (name, (ks, run_means, ceil_means)), ax in zip(parsed, axes):
        style_axis(ax, "y")
        tags = []
        for run, label, color in CEILINGS:
            ax.plot(ks, ceil_means.loc[run], color=color, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)
            tags.append((float(ceil_means.loc[run].iloc[-1]), label, color, "normal"))
        for run, (color, marker, line, lw) in RUN_STYLES.items():
            if run_means.loc[run].isna().all():  # HI-Medium has no none_owner run
                continue
            ax.plot(ks, run_means.loc[run], color=color, marker=marker, linestyle=line, linewidth=lw, markersize=5.5, zorder=3)
            tags.append((float(run_means.loc[run].iloc[-1]), LABELS[run], color, "bold"))
        ys = _spread_positions(np.array([t[0] for t in tags]), min_gap=ymax * 0.075, lower=ymax * 0.025, upper=ymax * 0.96)
        x_end, x_txt = ks[-1], ks[-1] * 1.18
        for (actual_y, label, color, weight), ly in zip(tags, ys):
            if abs(ly - actual_y) > ymax * 0.01:
                ax.plot([x_end * 1.03, x_txt * 0.97], [actual_y, ly], color=color, linewidth=0.7, alpha=0.55, zorder=2)
            ax.text(x_txt, ly, label, color=color, fontweight=weight, fontsize=9.3, va="center", ha="left")
        ax.set(xscale="log", xticks=ks, xticklabels=[str(k) for k in ks], xlim=(ks[0] * 0.82, ks[-1] * (5.6 if n == 2 else 3.8)), ylim=(0, ymax), xlabel="Ngân sách điều tra mỗi ngày (k, thang log)")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
        ax.set_title(name, loc="left", fontsize=11, pad=6)
    axes[0].set_ylabel("Phần giao dịch NONE tìm được")
    fig.suptitle("Tỷ lệ giao dịch NONE tìm được theo ngân sách và khối đặc trưng", x=0.02, ha="left", fontweight="bold", fontsize=12.5)
    save(fig, output, "none_runs.csv · none_ceiling.csv" if n == 1 else "none_{runs,ceiling}.csv · none_final_{runs,ceiling}.csv")


def plot_gnn(runs: pd.DataFrame, output: Path) -> None:
    ks, run_means = gnn_found_rates(runs)
    max_rate = float(np.nanmax(run_means.to_numpy(dtype=float))) if run_means.notna().any().any() else 0.0
    ymax = max(min(1.05, max_rate * 1.18), 0.12)
    fig, ax = plt.subplots(figsize=(8.6, 4.7), layout="constrained")
    style_axis(ax, "y")
    tags = []
    for run, (color, marker, line, lw, filled) in GNN_STYLES.items():
        if run_means.loc[run].isna().all():
            continue
        ax.plot(
            ks, run_means.loc[run], color=color, marker=marker, linestyle=line, linewidth=lw,
            markersize=5.8, markerfacecolor=color if filled else "white", markeredgewidth=1.4,
            zorder=4 if filled else 3,
        )
        tags.append((float(run_means.loc[run].iloc[-1]), GNN_LABELS[run], color, "bold" if filled else "normal"))
    ys = _spread_positions(np.array([t[0] for t in tags]), min_gap=ymax * 0.08, lower=ymax * 0.03, upper=ymax * 0.96)
    x_end, x_txt = ks[-1], ks[-1] * 1.18
    for (actual_y, label, color, weight), ly in zip(tags, ys):
        if abs(ly - actual_y) > ymax * 0.01:
            ax.plot([x_end * 1.03, x_txt * 0.97], [actual_y, ly], color=color, linewidth=0.7, alpha=0.55, zorder=2)
        ax.text(x_txt, ly, label, color=color, fontweight=weight, fontsize=9.3, va="center", ha="left")
    ax.set(
        xscale="log", xticks=ks, xticklabels=[str(k) for k in ks],
        xlim=(ks[0] * 0.82, ks[-1] * 3.8), ylim=(0, ymax),
        xlabel="Ngân sách điều tra mỗi ngày (k, thang log)", ylabel="Phần giao dịch NONE tìm được",
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_title("HI-Small", loc="left", fontsize=11, pad=6)
    fig.suptitle("Tỷ lệ giao dịch NONE tìm được: XGBoost và GNN theo ngân sách", x=0.02, ha="left", fontweight="bold", fontsize=12.5)
    save(fig, output, "none_gnn_runs.csv")


def main(root: Path = ROOT) -> None:
    reports = Path(root) / "reports"
    datasets = load_datasets(reports)
    output = Path(root) / "docs" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    gnn_path = reports / "none_gnn_runs.csv"
    with plt.rc_context(STYLE):
        for fn, name in ((plot_kinds, "none_kinds.png"), (plot_lottery, "none_lottery.png"), (plot_found, "none_found.png")):
            fn(datasets, output / name)
        if gnn_path.is_file():
            plot_gnn(pd.read_csv(gnn_path), output / "none_gnn.png")
        else:
            print("No GNN NONE table (reports/none_gnn_runs.csv) yet, skipping none_gnn.png")


if __name__ == "__main__":
    main()
