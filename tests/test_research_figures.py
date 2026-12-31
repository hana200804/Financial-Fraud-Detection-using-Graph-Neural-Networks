import pandas as pd
import pytest

from scripts.research_figures import REQUIRED, load_comparisons, main


def _comp_row(a, b, k, attempts_a, attempts_b, low, high, better, **extra):
    diff = attempts_a - attempts_b
    rel = diff / attempts_b if attempts_b else 0.0
    return {
        "a": a, "b": b, "k": k,
        "attempts_a": attempts_a, "attempts_b": attempts_b,
        "difference": diff, "low": low, "high": high, "relative": rel,
        "none_a": 12.0, "none_b": 12.0, "better": better, **extra,
    }


def _populate_hi(reports):
    pd.DataFrame([
        {
            "run": run, "seed": seed, "k": k,
            "attempts": base + delta + (seed % 3), "attempts_total": 320,
            "reviewed": 5 * k, "illicit": int((base + delta) * 1.4),
            "none": 8, "illicit_total": 900, "none_total": 350,
        }
        for run, delta in (("tx", 0), ("minute", 42), ("day_end", 56))
        for k, base in ((20, 48), (50, 95), (100, 145), (200, 198), (500, 245))
        for seed in (42, 123)
    ]).to_csv(reports / "research_r1_runs.csv", index=False)

    pd.DataFrame([
        _comp_row("minute", "day_end", 100, 180, 200, -30, -10, False),
        _comp_row("minute", "tx", 100, 210, 200, 4, 16, True),
        _comp_row("minute", "tx", 50, 120, 100, 10, 30, True),
    ]).to_csv(reports / "research_r1_comparisons.csv", index=False)

    pd.DataFrame([
        _comp_row("cap:m=2", "transaction", 100, 105, 100, 1, 9, True, period="confirm"),
        _comp_row("cap:m=2", "transaction", 100, 220, 200, 5, 35, True, period="all"),
    ]).to_csv(reports / "research_r2_comparisons.csv", index=False)

    pd.DataFrame([
        _comp_row("gnn", "minute", 100, 194, 200, -16, 4, False),
        _comp_row("blend", "minute", 100, 214, 200, 3, 25, True),
    ]).to_csv(reports / "research_r4_comparisons.csv", index=False)

    pd.DataFrame([
        _comp_row("delay_1", "minute", 100, 195, 200, -12, 2, False),
        _comp_row("delay_3", "minute", 100, 182, 200, -28, -8, False),
        _comp_row("full", "frozen", 100, 208, 180, 14, 42, True),
        _comp_row("reviewed", "frozen", 100, 189, 180, -2, 20, False),
        _comp_row("reviewed_random", "reviewed", 100, 193, 189, -6, 14, False),
    ]).to_csv(reports / "research_r5_comparisons.csv", index=False)

    pd.DataFrame([
        _comp_row("minute_noformat", "minute", 100, 176, 200, -34, -14, False),
    ]).to_csv(reports / "research_format_comparisons.csv", index=False)

    policy_rows = [
        {"policy": "transaction", "m": pd.NA, "k": 100, "seed": seed, "period": "confirm",
         "attempts": 92 + seed % 2, "attempts_total": 140, "illicit": 130, "none": 6, "none_total": 150}
        for seed in (42, 123)
    ]
    for policy, base in (
        ("cap", 99), ("cap_memory", 101), ("account_max", 88), ("account_top3", 91), ("component", 96),
    ):
        for m, bump in ((1, -2), (2, 4), (3, 2), (5, -1)):
            for seed in (42, 123):
                policy_rows.append({
                    "policy": policy, "m": m, "k": 100, "seed": seed, "period": "confirm",
                    "attempts": base + bump + seed % 2, "attempts_total": 140,
                    "illicit": 135, "none": 6, "none_total": 150,
                })
    pd.DataFrame(policy_rows).astype({"m": "Int64"}).to_csv(
        reports / "research_r2_policies.csv", index=False
    )

    pd.DataFrame([
        {
            "share": share, "k": 100, "seed": seed, "period": "confirm",
            "attempts": att + seed % 2, "attempts_total": 140,
            "illicit": 130, "none": none_cnt + seed % 2, "none_total": 150,
        }
        for share, att, none_cnt in (
            (0.0, 96, 8), (0.05, 95, 13), (0.1, 92, 18), (0.2, 85, 25), (1.0, 32, 44),
        )
        for seed in (42, 123)
    ]).to_csv(reports / "research_r3_shares.csv", index=False)


def _populate_li(reports):
    pd.DataFrame([
        _comp_row("minute", "day_end", 100, 140, 155, -24, -6, False),
        _comp_row("minute", "tx", 100, 155, 140, 5, 25, True),
    ]).to_csv(reports / "research_final_r1_comparisons.csv", index=False)

    pd.DataFrame([
        _comp_row("cap:m=2", "transaction", 100, 168, 155, 4, 22, True, period="all"),
        _comp_row("cap:m=1", "transaction", 100, 170, 155, 5, 25, True, period="all"),  # Not in HI-Small
        _comp_row("cap:m=2", "transaction", 100, 50, 100, -60, -40, False, period="confirm"),
    ]).to_csv(reports / "research_final_r2_comparisons.csv", index=False)

    pd.DataFrame([
        _comp_row("gnn", "minute", 100, 151, 155, -14, 6, False),
        _comp_row("blend", "minute", 100, 165, 155, 2, 18, True),
    ]).to_csv(reports / "research_final_r4_comparisons.csv", index=False)

    pd.DataFrame([
        _comp_row("delay_1", "minute", 100, 152, 155, -11, 5, False),
        _comp_row("delay_3", "minute", 100, 142, 155, -23, -3, False),
        _comp_row("full", "frozen", 100, 158, 138, 9, 31, True),
        _comp_row("reviewed", "frozen", 100, 145, 138, -3, 17, False),
        _comp_row("reviewed_random", "reviewed", 100, 147, 145, -7, 11, False),
    ]).to_csv(reports / "research_final_r5_comparisons.csv", index=False)

    pd.DataFrame([
        _comp_row("minute_noformat", "minute", 100, 136, 155, -30, -8, False),
    ]).to_csv(reports / "research_final_format_comparisons.csv", index=False)


@pytest.fixture
def research_root(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/research.yaml").write_text(
        "queue: {k: [20, 50, 100, 200, 500], primary_k: 100}", encoding="utf-8"
    )
    reports = tmp_path / "reports"
    reports.mkdir()
    _populate_hi(reports)
    _populate_li(reports)
    return tmp_path


def test_main_writes_all_five_pngs(research_root):
    main(root=research_root)

    pngs = {path.name: path for path in (research_root / "docs/figures").glob("*.png")}
    assert pngs.keys() == {
        "research_budget.png",
        "research_comparisons.png",
        "research_policies.png",
        "research_blindspot.png",
        "research_final.png",
    }
    for path in pngs.values():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_main_skips_final_when_no_final_csvs(research_root, capsys):
    for path in (research_root / "reports").glob("research_final_*.csv"):
        path.unlink()

    main(root=research_root)

    pngs = {path.name for path in (research_root / "docs/figures").glob("*.png")}
    assert pngs == {
        "research_budget.png",
        "research_comparisons.png",
        "research_policies.png",
        "research_blindspot.png",
    }
    assert "research_final" in capsys.readouterr().out


@pytest.mark.parametrize("filename", REQUIRED)
def test_main_names_missing_required_csv(research_root, filename):
    (research_root / "reports" / filename).unlink()

    with pytest.raises(FileNotFoundError, match=filename.replace(".", r"\.")):
        main(root=research_root)
    assert not (research_root / "docs/figures").exists()


def test_load_comparisons_hand_checked_percentages_and_zero_baseline(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    pd.DataFrame([
        _comp_row("minute", "day_end", 100, 180, 200, -30, -10, False),
        _comp_row("minute", "tx", 100, 210, 200, 4, 16, True),
        _comp_row("minute", "tx", 50, 99, 100, -5, 3, False),
    ]).to_csv(reports / "research_r1_comparisons.csv", index=False)
    pd.DataFrame([
        _comp_row("cap:m=2", "transaction", 100, 110, 100, 2, 18, True, period="confirm"),
        _comp_row("cap:m=2", "transaction", 100, 250, 200, 20, 80, True, period="all"),
    ]).to_csv(reports / "research_r2_comparisons.csv", index=False)
    pd.DataFrame([
        _comp_row("gnn", "minute", 100, 15, 0, 0, 15, False),
        _comp_row("blend", "minute", 100, 75, 80, -12, 2, False),
    ]).to_csv(reports / "research_r4_comparisons.csv", index=False)
    pd.DataFrame([
        _comp_row("full", "frozen", 100, 230, 200, 10, 50, True),
    ]).to_csv(reports / "research_r5_comparisons.csv", index=False)
    pd.DataFrame([
        _comp_row("minute_noformat", "minute", 100, 190, 200, -20, 0, False),
    ]).to_csv(reports / "research_format_comparisons.csv", index=False)

    table, skipped = load_comparisons(reports, k=100)

    assert skipped == ["GNN chỉ nhìn quá khứ − Chấm từng phút"]
    assert list(table["group"]) == ["r1", "r1", "r2", "r4", "r5", "format"]
    rows = table.set_index(["a", "b"])

    # Negative row: (180 - 200) / 200 = -10%, CI [-15%, -5%]
    neg = rows.loc[("minute", "day_end")]
    assert neg["pct"] == pytest.approx(-10.0)
    assert neg["low_pct"] == pytest.approx(-15.0)
    assert neg["high_pct"] == pytest.approx(-5.0)
    assert bool(neg["better"]) is False

    # Positive row: (210 - 200) / 200 = +5%, CI [+2%, +8%]
    pos = rows.loc[("minute", "tx")]
    assert pos["pct"] == pytest.approx(5.0)
    assert pos["low_pct"] == pytest.approx(2.0)
    assert pos["high_pct"] == pytest.approx(8.0)
    assert bool(pos["better"]) is True

    # R2 uses period == "confirm" by default and formats cap:m=2
    r2 = rows.loc[("cap:m=2", "transaction")]
    assert r2["label"] == "Trần mỗi tài khoản (m=2) − Theo điểm"
    assert r2["pct"] == pytest.approx(10.0)
    assert r2["low_pct"] == pytest.approx(2.0)
    assert r2["high_pct"] == pytest.approx(18.0)

    # R2 with r2_period="all" (used for LI-Small)
    table_all, _ = load_comparisons(reports, k=100, r2_period="all")
    r2_all = table_all.loc[table_all["group"].eq("r2")].iloc[0]
    assert r2_all["pct"] == pytest.approx(25.0)
    assert r2_all["low_pct"] == pytest.approx(10.0)
    assert r2_all["high_pct"] == pytest.approx(40.0)
