import numpy as np
import pandas as pd
import pytest

from scripts.none_figures import GNN_LABELS, GNN_STYLES, TABLES, found_rates, gnn_found_rates, lottery_band, main, plot_gnn


def _populate_dataset(reports, prefix: str, scale: float = 1.0) -> None:
    none_total = int(960 * scale)
    bp_n, oo_n = int(304 * scale), int(528 * scale)
    other_n = none_total - bp_n - oo_n

    pd.DataFrame([
        {"kind": "big_payer", "group": "NONE", "rows": bp_n, "payers": 15, "share": bp_n / none_total, "rate": 0.0014},
        {"kind": "one_off", "group": "NONE", "rows": oo_n, "payers": 410, "share": oo_n / none_total, "rate": 0.0021},
        {"kind": "other", "group": "NONE", "rows": other_n, "payers": 98, "share": other_n / none_total, "rate": 0.0005},
        {"kind": "big_payer", "group": "attempt", "rows": 20, "payers": 4, "share": 0.02, "rate": 0.0001},
        {"kind": "one_off", "group": "licit", "rows": 250000, "payers": 50000, "share": 0.30, "rate": 0.9979},
    ]).to_csv(reports / f"{prefix}kinds.csv", index=False)

    pd.DataFrame([
        {"kind": "big_payer", "group": "NONE", "rows": bp_n, "with_twin": int(bp_n * 0.92), "share": 0.92, "median_twins": 8.0, "with_earlier_twin": int(bp_n * 0.85)},
        {"kind": "one_off", "group": "NONE", "rows": oo_n, "with_twin": int(oo_n * 0.04), "share": 0.04, "median_twins": 1.0, "with_earlier_twin": 0},
        {"kind": "other", "group": "NONE", "rows": other_n, "with_twin": int(other_n * 0.45), "share": 0.45, "median_twins": 3.0, "with_earlier_twin": int(other_n * 0.35)},
        {"kind": "big_payer", "group": "attempt", "rows": 20, "with_twin": 2, "share": 0.10, "median_twins": 1.0, "with_earlier_twin": 1},
    ]).to_csv(reports / f"{prefix}twins.csv", index=False)

    payers = [
        (1, 1400, 2), (2, 1850, 3), (3, 2400, 4), (4, 3200, 4), (5, 4500, 7),
        (6, 6100, 8), (7, 8900, 13), (8, 12500, 17), (9, 18000, 26), (10, 25000, 35),
        (11, 3500, 12), (12, 650, 1),  # payer 11 is an outlier, payer 12 is below 1,000 rows
    ]
    pd.DataFrame([
        {"payer": p, "owner_kind": "Corporation", "rows": int(r * scale), "none": int(n * scale), "rate": (n * scale) / (r * scale)}
        for p, r, n in payers
    ]).to_csv(reports / f"{prefix}big_payers.csv", index=False)

    ks = [20, 50, 100, 200, 500]
    curves = {
        "none": [0.008, 0.015, 0.022, 0.038, 0.075],
        "none_life": [0.018, 0.036, 0.060, 0.105, 0.195],
        "none_owner": [0.012, 0.024, 0.042, 0.072, 0.135],
        "none_both": [0.024, 0.048, 0.082, 0.145, 0.255],
        "minute": [0.005, 0.010, 0.016, 0.028, 0.055],
    }
    run_rows = []
    for run, shares in curves.items():
        for k, sh in zip(ks, shares):
            for seed in (42, 123):
                bump = 2 if seed == 123 else 0
                found = int(round(sh * none_total)) + bump
                run_rows.append({
                    "run": run, "k": k, "seed": seed, "period": "all",
                    "attempts": 50, "illicit": found + 50, "none": found, "none_total": none_total,
                    "none_one_off": found, "none_big_payer": 0, "none_other": 0, "none_ap": 0.12,
                })
                run_rows.append({
                    "run": run, "k": k, "seed": seed, "period": "day_6",
                    "attempts": 10, "illicit": 10, "none": 1, "none_total": none_total // 5,
                    "none_one_off": 1, "none_big_payer": 0, "none_other": 0, "none_ap": float("nan"),
                })
    pd.DataFrame(run_rows).to_csv(reports / f"{prefix}runs.csv", index=False)

    ceil_rows = []
    for run, mult in (("none", 1.35), ("none_life", 1.30), ("none_owner", 1.30), ("none_both", 1.32)):
        for model, factor in (("ceiling", mult), ("past_only", 1.0)):
            row = {"run": run, "model": model, "none_total": none_total, "none_ap": 0.20}
            for k, sh in zip(ks, curves[run]):
                row[f"none_at_{k}"] = int(round(min(0.95, sh * factor) * none_total))
            ceil_rows.append(row)
    pd.DataFrame(ceil_rows).to_csv(reports / f"{prefix}ceiling.csv", index=False)


def _populate_gnn_runs(reports, none_total: int = 960) -> None:
    ks = [20, 50, 100, 200, 500]
    curves = {
        "none": [0.008, 0.015, 0.022, 0.038, 0.075],
        "none_gnn": [0.014, 0.028, 0.045, 0.080, 0.145],
        "none_both": [0.024, 0.048, 0.082, 0.145, 0.255],
        "none_gnn_both": [0.026, 0.052, 0.088, 0.155, 0.268],
        "none_blend": [0.028, 0.055, 0.094, 0.165, 0.280],
    }
    rows = []
    for run, shares in curves.items():
        for k, sh in zip(ks, shares):
            for seed in (42, 123):
                bump = 2 if seed == 123 else 0
                found = int(round(sh * none_total)) + bump
                rows.append({
                    "run": run, "k": k, "seed": seed, "period": "all",
                    "attempts": 40, "illicit": found + 40, "none": found, "none_total": none_total,
                    "none_one_off": found, "none_big_payer": 0, "none_other": 0, "none_ap": 0.12,
                    "auc_one_off": 0.85, "auc_big_payer": 0.50, "auc_other": 0.72,
                })
                rows.append({
                    "run": run, "k": k, "seed": seed, "period": "day_6",
                    "attempts": 8, "illicit": 8, "none": 1, "none_total": none_total // 5,
                    "none_one_off": 1, "none_big_payer": 0, "none_other": 0, "none_ap": float("nan"),
                    "auc_one_off": float("nan"), "auc_big_payer": float("nan"), "auc_other": float("nan"),
                })
    pd.DataFrame(rows).to_csv(reports / "none_gnn_runs.csv", index=False)


@pytest.fixture
def none_root(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    _populate_dataset(reports, "none_", scale=1.0)
    _populate_dataset(reports, "none_final_", scale=2.2)
    return tmp_path


def test_main_writes_three_pngs_with_both_datasets(none_root):
    main(root=none_root)

    pngs = {path.name: path for path in (none_root / "docs/figures").glob("*.png")}
    assert pngs.keys() == {"none_kinds.png", "none_lottery.png", "none_found.png"}
    for path in pngs.values():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_main_writes_three_pngs_with_hi_small_only(none_root, capsys):
    for path in (none_root / "reports").glob("none_final_*.csv"):
        path.unlink()

    main(root=none_root)

    pngs = {path.name: path for path in (none_root / "docs/figures").glob("*.png")}
    assert pngs.keys() == {"none_kinds.png", "none_lottery.png", "none_found.png"}
    for path in pngs.values():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "HI-Medium" in capsys.readouterr().out


@pytest.mark.parametrize("name", TABLES)
def test_main_names_missing_hi_small_csv(none_root, name):
    filename = f"none_{name}.csv"
    (none_root / "reports" / filename).unlink()

    with pytest.raises(FileNotFoundError, match=filename.replace(".", r"\.")):
        main(root=none_root)
    assert not (none_root / "docs/figures").exists()


@pytest.mark.parametrize("name", TABLES)
def test_main_names_missing_hi_medium_csv(none_root, name):
    filename = f"none_final_{name}.csv"
    (none_root / "reports" / filename).unlink()

    with pytest.raises(FileNotFoundError, match=filename.replace(".", r"\.")):
        main(root=none_root)
    assert not (none_root / "docs/figures").exists()


def test_lottery_band_and_found_rates_hand_checked():
    # Exact Binomial(n=10, p=0.5): P(X<=1)=11/1024=0.0107 < 0.025, P(X<=2)=56/1024=0.0547 > 0.025
    # Symmetric around 5, so 95% interval in counts is [2, 8], rates [0.2, 0.8].
    low, high = lottery_band([10, 1000], pooled_rate=0.5)
    assert low[0] == pytest.approx(0.2)
    assert high[0] == pytest.approx(0.8)
    # Binomial(n=1000, p=0.001): P(X=0)=0.3677 > 0.025 -> low=0; P(X<=3)=0.9810 > 0.975, P(X<=2)=0.9197 -> high=3
    low_rare, high_rare = lottery_band([1000], pooled_rate=0.001)
    assert low_rare[0] == pytest.approx(0.0)
    assert high_rare[0] == pytest.approx(0.003)

    runs = pd.DataFrame([
        {"run": "none", "k": 100, "seed": 1, "period": "all", "none": 10, "none_total": 200},
        {"run": "none", "k": 100, "seed": 2, "period": "all", "none": 30, "none_total": 200},
        {"run": "none", "k": 100, "seed": 1, "period": "day_6", "none": 99, "none_total": 100},
        {"run": "none_life", "k": 100, "seed": 1, "period": "all", "none": 50, "none_total": 200},
        {"run": "none_owner", "k": 100, "seed": 1, "period": "all", "none": 40, "none_total": 200},
        {"run": "none_both", "k": 100, "seed": 1, "period": "all", "none": 70, "none_total": 200},
        {"run": "none_both", "k": 100, "seed": 2, "period": "all", "none": 90, "none_total": 200},
        {"run": "none", "k": 20, "seed": 1, "period": "all", "none": 4, "none_total": 200},
        {"run": "none_life", "k": 20, "seed": 1, "period": "all", "none": 10, "none_total": 200},
        {"run": "none_owner", "k": 20, "seed": 1, "period": "all", "none": 8, "none_total": 200},
        {"run": "none_both", "k": 20, "seed": 1, "period": "all", "none": 20, "none_total": 200},
        {"run": "minute", "k": 100, "seed": 1, "period": "all", "none": 2, "none_total": 200},
    ])
    ceiling = pd.DataFrame([
        {"run": "none", "model": "ceiling", "none_total": 200, "none_at_20": 10, "none_at_100": 50},
        {"run": "none", "model": "past_only", "none_total": 200, "none_at_20": 4, "none_at_100": 20},
        {"run": "none_both", "model": "ceiling", "none_total": 200, "none_at_20": 40, "none_at_100": 120},
    ])

    ks, run_means, ceil_means = found_rates(runs, ceiling)

    assert ks == [20, 100]
    # none at k=100: mean(10/200, 30/200) = 0.10 (day_6 row ignored)
    assert run_means.loc["none", 100] == pytest.approx(0.10)
    # none_both at k=100: mean(70/200, 90/200) = 0.40
    assert run_means.loc["none_both", 100] == pytest.approx(0.40)
    assert run_means.loc["none_life", 20] == pytest.approx(0.05)
    assert run_means.loc["none_owner", 100] == pytest.approx(0.20)
    # ceiling ignores past_only: none at 100 = 50/200 = 0.25, none_both at 100 = 120/200 = 0.60
    assert ceil_means.loc["none", 100] == pytest.approx(0.25)
    assert ceil_means.loc["none_both", 100] == pytest.approx(0.60)
    assert ceil_means.loc["none_both", 20] == pytest.approx(0.20)


def test_main_skips_gnn_figure_with_message_when_csv_missing(none_root, capsys):
    main(root=none_root)

    pngs = {path.name for path in (none_root / "docs/figures").glob("*.png")}
    assert pngs == {"none_kinds.png", "none_lottery.png", "none_found.png"}
    assert "none_gnn_runs.csv" in capsys.readouterr().out


def test_main_writes_four_pngs_when_gnn_csv_present(none_root):
    _populate_gnn_runs(none_root / "reports")
    main(root=none_root)

    pngs = {path.name: path for path in (none_root / "docs/figures").glob("*.png")}
    assert pngs.keys() == {"none_kinds.png", "none_lottery.png", "none_found.png", "none_gnn.png"}
    for path in pngs.values():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_gnn_found_rates_and_styles():
    runs = pd.DataFrame([
        {"run": "none", "k": 100, "seed": 1, "period": "all", "none": 10, "none_total": 200},
        {"run": "none", "k": 100, "seed": 2, "period": "all", "none": 30, "none_total": 200},
        {"run": "none", "k": 100, "seed": 1, "period": "day_6", "none": 99, "none_total": 100},
        {"run": "none_gnn", "k": 100, "seed": 1, "period": "all", "none": 40, "none_total": 200},
        {"run": "none_both", "k": 100, "seed": 1, "period": "all", "none": 60, "none_total": 200},
        {"run": "none_gnn_both", "k": 100, "seed": 1, "period": "all", "none": 64, "none_total": 200},
        {"run": "none_blend", "k": 100, "seed": 1, "period": "all", "none": 70, "none_total": 200},
        {"run": "none", "k": 20, "seed": 1, "period": "all", "none": 4, "none_total": 200},
        {"run": "none_gnn", "k": 20, "seed": 1, "period": "all", "none": 8, "none_total": 200},
        {"run": "none_both", "k": 20, "seed": 1, "period": "all", "none": 16, "none_total": 200},
        {"run": "none_gnn_both", "k": 20, "seed": 1, "period": "all", "none": 18, "none_total": 200},
        {"run": "none_blend", "k": 20, "seed": 1, "period": "all", "none": 20, "none_total": 200},
        {"run": "ignored_run", "k": 100, "seed": 1, "period": "all", "none": 190, "none_total": 200},
    ])

    ks, means = gnn_found_rates(runs)

    assert ks == [20, 100]
    assert list(means.index) == ["none", "none_gnn", "none_both", "none_gnn_both", "none_blend"]
    assert means.loc["none", 100] == pytest.approx(0.10)
    assert means.loc["none_gnn", 100] == pytest.approx(0.20)
    assert means.loc["none_both", 100] == pytest.approx(0.30)
    assert means.loc["none_gnn_both", 100] == pytest.approx(0.32)
    assert means.loc["none_blend", 100] == pytest.approx(0.35)

    # Same model family shares color; full info is solid, 72h is dashed; distinct markers across families.
    assert GNN_STYLES["none"][0] == GNN_STYLES["none_both"][0]
    assert GNN_STYLES["none_gnn"][0] == GNN_STYLES["none_gnn_both"][0]
    assert GNN_STYLES["none"][2] == "--" and GNN_STYLES["none_gnn"][2] == "--"
    assert GNN_STYLES["none_both"][2] == "-" and GNN_STYLES["none_gnn_both"][2] == "-"
    assert len({GNN_STYLES["none_both"][1], GNN_STYLES["none_gnn_both"][1], GNN_STYLES["none_blend"][1]}) == 3
    assert GNN_LABELS == {
        "none": "XGBoost, 72 giờ",
        "none_gnn": "GNN, 72 giờ mỗi bước",
        "none_both": "XGBoost, thêm thông tin",
        "none_gnn_both": "GNN, thêm thông tin",
        "none_blend": "Ghép hai mô hình",
    }


def test_plot_gnn_spreads_identical_endpoints_without_overlap(monkeypatch):
    # Force all five curves to end at the exact same rate to check label separation.
    figures = []
    monkeypatch.setattr("scripts.none_figures.save", lambda fig, *_: figures.append(fig))
    rows = [
        {"run": run, "k": k, "seed": 42, "period": "all", "none": 50 if k == 500 else 10, "none_total": 200}
        for run in GNN_STYLES
        for k in (20, 100, 500)
    ]
    plot_gnn(pd.DataFrame(rows), None)

    ax = figures[0].axes[0]
    curves = [line for line in ax.lines if len(line.get_xdata()) == 3]
    assert [line.get_color() for line in curves] == [style[0] for style in GNN_STYLES.values()]
    for line in curves:
        assert line.get_ydata() == pytest.approx([0.05, 0.05, 0.25])
    assert [text.get_text() for text in ax.texts] == [GNN_LABELS[run] for run in GNN_STYLES]
    heights = sorted(text.get_position()[1] for text in ax.texts)
    assert min(np.diff(heights)) >= 0.07 * ax.get_ylim()[1]
