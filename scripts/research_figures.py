"""Render the five research-phase figures from reports/research_*.csv summaries."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

if __package__:
    from .make_figures import BLUE, GRAY, GREEN, INK, ORANGE, STYLE, save, style_axis
else:
    from make_figures import BLUE, GRAY, GREEN, INK, ORANGE, STYLE, save, style_axis

ROOT = Path(__file__).resolve().parents[1]
GROUPS = (("r1", "R1: Thời điểm chấm"), ("r2", "R2: Cách chọn hàng đợi"), ("r4", "R4: GNN theo thời gian"),
          ("r5", "R5: Nhãn trễ và cập nhật"), ("format", "Phép thử hình thức"))
POLICY_ORDER = ("cap", "cap_memory", "account_max", "account_top3", "component")
REQUIRED = ("research_r1_runs.csv", "research_r2_policies.csv", "research_r3_shares.csv", *(f"research_{g}_comparisons.csv" for g, _ in GROUPS))
COMP_COLS = ["group", "group_label", "a", "b", "label", "attempts_a", "attempts_b", "pct", "low_pct", "high_pct", "better"]
WHITE_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.2}
LABELS = {
    "tx": "Chỉ giao dịch", "minute": "Chấm từng phút", "day_end": "Chấm cuối ngày", "gnn": "GNN chỉ nhìn quá khứ",
    "blend": "GNN + XGBoost", "delay_1": "Nhãn trễ 1 ngày", "delay_3": "Nhãn trễ 3 ngày", "frozen": "Không cập nhật",
    "full": "Cập nhật, đủ nhãn", "reviewed": "Cập nhật, chỉ nhãn đã mở", "reviewed_random": "Cập nhật, 5 lượt ngẫu nhiên",
    "minute_noformat": "Bỏ hình thức thanh toán", "transaction": "Theo điểm", "cap": "Trần mỗi tài khoản",
    "cap_memory": "Trần nhớ 3 ngày", "account_max": "Theo tài khoản (điểm cao nhất)",
    "account_top3": "Theo tài khoản (ba điểm cao nhất)", "component": "Theo cụm",
}


def display_name(raw: str) -> str:
    policy, sep, m = raw.partition(":m=")
    return f"{LABELS.get(policy, policy)} (m={m})" if sep else LABELS.get(raw, raw)


def load_comparisons(reports: Path, k: int, prefix: str = "research_",
                     r2_period: str = "confirm", allow_missing: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Read comparison CSVs at budget k, returning relative % rows and skipped zero-baseline pairs."""
    frames, skipped = [], []
    for group, group_label in GROUPS:
        path = reports / f"{prefix}{group}_comparisons.csv"
        if not path.is_file():
            if not allow_missing:
                raise FileNotFoundError(f"Missing report CSV: {path}")
            continue
        df = pd.read_csv(path)
        df = df.loc[df["k"].eq(k) & (df["period"].eq(r2_period) if group == "r2" and "period" in df else True)]
        df = df.assign(label=[f"{display_name(a)} − {display_name(b)}" for a, b in zip(df["a"], df["b"])])
        skipped.extend(df.loc[df["attempts_b"].eq(0), "label"].tolist())
        df = df.loc[~df["attempts_b"].eq(0)]
        if df.empty:
            continue
        base = df["attempts_b"].astype(float)
        better = df["better"].map(lambda v: v if isinstance(v, bool) else str(v).strip().lower() == "true")
        frames.append(df.assign(
            pct=100.0 * df["difference"].astype(float) / base, low_pct=100.0 * df["low"].astype(float) / base,
            high_pct=100.0 * df["high"].astype(float) / base, better=better, group=group, group_label=group_label,
        )[COMP_COLS])
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COMP_COLS)), skipped


def plot_budget(runs: pd.DataFrame, ks: list[int], output: Path) -> None:
    means = runs.groupby(["run", "k"])["attempts"].mean().unstack().reindex(columns=ks)
    total = float(runs["attempts_total"].mean())
    series = [s for s in (("day_end", ORANGE, "s", "--"), ("minute", BLUE, "o", "-"), ("tx", GREEN, "^", "-.")) if s[0] in means.index]
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    style_axis(ax, "y")
    ax.axhline(total, color=GRAY, linestyle=":", linewidth=1.3, alpha=0.8, zorder=1)
    ax.text(ks[0], total * 1.015, f"Tổng số vụ: {total:.0f}", color=GRAY, fontsize=9.5, va="bottom")
    ymax = max(total, float(means.max().max())) * 1.12
    end_ys = np.array([float(means.loc[run, ks[-1]]) for run, *_ in series])
    order = np.argsort(-end_ys)
    for upper, lower in zip(order, order[1:]):  # Push down, because the line of the total is above
        end_ys[lower] = min(end_ys[lower], end_ys[upper] - ymax * 0.065)
    for (run, color, marker, line), ly in zip(series, end_ys):
        ax.plot(ks, means.loc[run], color=color, marker=marker, linestyle=line, linewidth=2, markersize=6, zorder=3)
        ax.annotate(LABELS[run], (ks[-1], ly), xytext=(8, 0), textcoords="offset points", color=color, fontweight="bold", va="center")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xticks=ks, xticklabels=[str(k) for k in ks], xlim=(ks[0] * 0.85, ks[-1] * 2.45), ylim=(0, ymax), xlabel="Ngân sách điều tra mỗi ngày (K, thang log)", ylabel="Số vụ tìm được (trung bình theo seed)")
    ax.set_title("Số vụ rửa tiền tìm được theo ngân sách điều tra", loc="left", pad=14)
    save(fig, output, "research_r1_runs.csv")


def plot_comparisons(primary: pd.DataFrame, output: Path, title: str, source_filename: str,
                     secondary: pd.DataFrame | None = None, skipped: list[str] = ()) -> None:
    keys = ["group", "group_label", "a", "b", "label"]
    data = primary
    if secondary is not None:  # A pair measured on one dataset only still gets its own bar
        data = pd.concat([primary, secondary])[keys].drop_duplicates().merge(primary, on=keys, how="left")
        data = data.merge(secondary, on=keys, how="left", suffixes=("_hi", "_li"))
    if data.empty:
        return
    two, step = secondary is not None, 1.25 if secondary is not None else 1.0
    rows, headers, y = [], [], 0.0
    for group, group_label in GROUPS:
        part = data.loc[data["group"].eq(group)]
        if part.empty:
            continue
        y += 0.35 if headers else 0.0
        headers.append((y, group_label))
        y += 0.72
        for _, row in part.iterrows():
            rows.append((y, row))
            y += step
    fig, (ax, ax_r) = plt.subplots(1, 2, sharey=True, width_ratios=(3.9, 0.9), figsize=(10.6, max(3.8, 2.0 + 0.38 * y)), layout="constrained")
    style_axis(ax, "x")
    ax_r.axis("off")
    ax.axvline(0, color=INK, linewidth=1.1, zorder=1)
    ax.axvline(5, color=GRAY, linestyle="--", linewidth=1.1, zorder=1)
    for idx, (hy, gl) in enumerate(headers):
        if idx:
            ax.axhline(hy - 0.5, color="#e2e8f0", linewidth=0.9, zorder=0)
        ax.text(0.0, hy, gl, transform=ax.get_yaxis_transform(), ha="left", va="center", fontweight="bold", fontsize=9.5, color=GRAY, bbox=WHITE_BOX, zorder=4)
    specs = (("_hi", -0.22, BLUE, "o"), ("_li", 0.22, ORANGE, "D")) if two else (("", 0.0, BLUE, "o"),)
    xs = [0.0, 5.0]
    for pos, row in rows:
        for suf, dy, color, marker in specs:
            if pd.isna(row[f"pct{suf}"]):
                continue
            lo, hi, val, ok = float(row[f"low_pct{suf}"]), float(row[f"high_pct{suf}"]), float(row[f"pct{suf}"]), bool(row[f"better{suf}"])
            xs.extend((lo, hi, val))
            ax.hlines(pos + dy, lo, hi, color=color, linewidth=2, zorder=2)
            ax.scatter(val, pos + dy, facecolor=color if ok else "white", edgecolor=color, marker=marker, s=50, linewidth=1.6, zorder=3)
            ax_r.text(0.0, pos + dy, f"{row[f'attempts_a{suf}']:.0f} so với {row[f'attempts_b{suf}']:.0f}", color=color if two else INK, fontsize=9, va="center")
    span = max(max(xs) - min(xs), 10.0)
    ax.set(yticks=[p for p, _ in rows], yticklabels=[r["label"] for _, r in rows], xlim=(min(xs) - 0.08 * span, max(xs) + 0.08 * span), ylim=(y - 0.35, -0.65))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0%" if abs(v) < 1e-9 else f"{v:+.0f}%"))
    note = f"\nGhi chú: bỏ cặp có đối chứng bằng 0 ({'; '.join(dict.fromkeys(skipped))})." if skipped else ""
    ax.set_xlabel(f"Chênh lệch tương đối số vụ so với đối chứng (%, KTC 95%){note}")

    def dot(color, marker, label, hollow=False):
        return Line2D([], [], color=color, marker=marker, linestyle="None",
                      markerfacecolor="white" if hollow else color, markeredgewidth=1.5, label=label)

    handles = ([dot(BLUE, "o", "HI-Small"), dot(ORANGE, "D", "LI-Small"), dot(INK, "o", "Chấm đặc: tốt hơn"),
                dot(INK, "o", "Chấm rỗng: chưa đạt điều kiện tốt hơn", True)] if two else
               [dot(BLUE, "o", "Đạt điều kiện tốt hơn"), dot(BLUE, "o", "Chưa đạt điều kiện tốt hơn", True)]) + [Line2D([], [], color=GRAY, linestyle="--", linewidth=1.1, label="Ngưỡng +5%")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncols=3, frameon=False, fontsize=9.2, columnspacing=1.1)
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold", fontsize=12.5)
    save(fig, output, source_filename)


def plot_policies(policies: pd.DataFrame, k: int, output: Path) -> None:
    sub = policies.loc[policies["k"].eq(k) & policies["period"].eq("confirm")]
    baseline = float(sub.loc[sub["policy"].eq("transaction"), "attempts"].mean())
    means = sub.loc[~sub["policy"].eq("transaction")].dropna(subset=["m"]).assign(m=lambda d: d["m"].astype(int)).groupby(["policy", "m"])["attempts"].mean().unstack()
    order = [p for p in POLICY_ORDER if p in means.index] + [p for p in means.index if p not in POLICY_ORDER]
    means, ranks, styles = means.reindex(order), range(len(order)), ((BLUE, "o"), (ORANGE, "s"), (GREEN, "^"), (INK, "D"))
    fig, ax = plt.subplots(figsize=(9.2, 2.5 + 0.48 * len(order)), layout="constrained")
    style_axis(ax, "x")
    ax.axvline(baseline, color=GRAY, linestyle="--", linewidth=1.4, label=f"Theo điểm ({round(baseline, 1):g})", zorder=1)
    ax.hlines(ranks, means.min(axis=1), means.max(axis=1), color="#b4bfcc", linewidth=1.5, zorder=2)
    for idx, m in enumerate(sorted(means.columns)):
        ax.scatter(means[m], ranks, color=styles[idx % 4][0], marker=styles[idx % 4][1], s=56, edgecolor="white", linewidth=0.6, label=f"m = {m}", zorder=3 + idx * 0.1)
    ax.set(yticks=list(ranks), yticklabels=[LABELS.get(p, p) for p in order], xlabel="Số vụ tìm được (trung bình theo seed, ngày xác nhận)", ylim=(len(order) - 0.5, -0.5))
    ax.set_title("Số vụ tìm được theo cách chọn hàng đợi và mức trần m (R2)", loc="left", pad=36)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncols=5, frameon=False, fontsize=9.5, columnspacing=1.1)
    save(fig, output, "research_r2_policies.csv")


def plot_blindspot(shares: pd.DataFrame, k: int, output: Path) -> None:
    means = shares.loc[shares["k"].eq(k) & shares["period"].eq("confirm")].groupby("share")[["attempts", "attempts_total", "none", "none_total"]].mean().sort_index()
    xs, xlabels = list(range(len(means))), [f"{s * 100:.0f}%" for s in means.index]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.4, 4.4), layout="constrained")
    for ax, col, color, marker, heading, ylabel in ((ax_l, "attempts", BLUE, "o", "Số vụ rửa tiền tìm được", "Số vụ trung bình"),
                                                    (ax_r, "none", ORANGE, "s", "Số giao dịch NONE tìm được", "Số giao dịch trung bình")):
        style_axis(ax, "y")
        vals = means[col].to_numpy(dtype=float)
        ax.plot(xs, vals, color=color, marker=marker, linewidth=2, markersize=6.5, zorder=3)
        for x, v in zip(xs, vals):
            ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=INK, bbox={**WHITE_BOX, "alpha": 0.85}, zorder=4)
        ax.set(xticks=xs, xticklabels=xlabels, xlabel="Tỷ lệ lượt mở dành cho mô hình phụ", ylabel=ylabel, ylim=(0, max(float(vals.max()), 1.0) * 1.18))
        ax.set_title(f"{heading} (trong {means[f'{col}_total'].iloc[0]:.0f})", loc="left", pad=10, fontsize=11)
    fig.suptitle("Số vụ và số giao dịch NONE theo tỷ lệ ngân sách mô hình phụ (R3)", x=0.02, ha="left", fontweight="bold")
    save(fig, output, "research_r3_shares.csv")


def main(root: Path = ROOT) -> None:
    queue = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))["queue"]
    ks, primary_k, reports = queue["k"], queue["primary_k"], root / "reports"
    missing = [reports / f for f in REQUIRED if not (reports / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing report CSV: {missing[0]}")
    hi_comp, hi_skip = load_comparisons(reports, primary_k)
    output = root / "docs" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        plot_budget(pd.read_csv(reports / "research_r1_runs.csv"), ks, output / "research_budget.png")
        plot_comparisons(hi_comp, output / "research_comparisons.png", "Chênh lệch tương đối số vụ tìm được giữa các cặp thí nghiệm", "research_{r1,r2,r4,r5,format}_comparisons.csv", skipped=hi_skip)
        plot_policies(pd.read_csv(reports / "research_r2_policies.csv"), primary_k, output / "research_policies.png")
        plot_blindspot(pd.read_csv(reports / "research_r3_shares.csv"), primary_k, output / "research_blindspot.png")
        if any((reports / f"research_final_{g}_comparisons.csv").is_file() for g, _ in GROUPS):
            li_comp, li_skip = load_comparisons(reports, primary_k, prefix="research_final_", r2_period="all", allow_missing=True)
            plot_comparisons(hi_comp, output / "research_final.png", "Đối chiếu chênh lệch số vụ giữa HI-Small và LI-Small", "research_*_comparisons.csv · research_final_*_comparisons.csv", secondary=li_comp, skipped=[*hi_skip, *li_skip])
        else:
            print("Bỏ qua research_final.png: chưa có tệp research_final_*_comparisons.csv trong reports/.")


if __name__ == "__main__":
    main()
