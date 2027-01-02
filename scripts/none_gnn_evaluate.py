"""Evaluate the N7 GNN runs on NONE laundering, compare against XGBoost, and check G1-G4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from finguard.evaluation.queue import review_rank

if __package__:
    from .none_evaluate import KEYS, _load_scores, compare_none_queues, count_runs, load_scored_days
else:
    from none_evaluate import KEYS, _load_scores, compare_none_queues, count_runs, load_scored_days

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("one_off", "big_payer", "other")
G4_RANGE = (0.45, 0.55)


def _seed_columns(frame: pd.DataFrame, filename: str) -> list[str]:
    cols = list(frame.columns.drop(KEYS))
    if not cols:
        raise ValueError(f"{filename} has no seed columns")
    parsed = []
    for col in cols:
        if not isinstance(col, str) or not col.startswith("seed_"):
            raise ValueError(f"{filename} has invalid seed column {col!r}")
        suffix = col.removeprefix("seed_")
        try:
            seed = int(suffix)
        except ValueError as exc:
            raise ValueError(f"{filename} has invalid seed column {col!r}") from exc
        parsed.append((seed, col))
    return [col for _, col in sorted(parsed)]


def load_gnn_scores(pred_dir: Path, run_names: list[str], keys: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Load base score files, checking row order and matching seed columns."""
    scores: dict[str, pd.DataFrame] = {}
    expected_cols: list[str] | None = None
    first_file: str | None = None
    for run in run_names:
        path = pred_dir / f"{run}.parquet"
        frame = _load_scores(path, path.name, keys)
        cols = _seed_columns(frame, path.name)
        if expected_cols is None:
            expected_cols, first_file = cols, path.name
        elif set(cols) != set(expected_cols):
            raise ValueError(
                f"{path.name} has different seed columns from {first_file}: {cols} vs {expected_cols}"
            )
        scores[run] = frame[[*KEYS, *expected_cols]].copy()
    return scores, expected_cols or []


def compute_blend(
    tx: pd.DataFrame, scores: dict[str, pd.DataFrame], parts: list[str], seed_cols: list[str]
) -> pd.DataFrame:
    """Negative mean of daily review_rank across the component runs, over all transactions of each day."""
    if len(parts) < 2:
        raise ValueError(f"A blend requires at least two runs, got {parts!r}")
    blend = tx[KEYS].copy()
    period, tx_id = tx["time_step"], tx["tx_id"]
    for col in seed_cols:
        ranks = [review_rank(period, tx_id, scores[part][col].astype("float64")) for part in parts]
        blend[col] = -np.mean(ranks, axis=0)
    return blend


def kind_aucs(tx: pd.DataFrame, score: pd.Series) -> dict[str, float]:
    """Daily mean ROC-AUC of NONE against licit within each kind, leaving attempts out."""
    outside = tx["attempt"].isin(["", "NONE"]).to_numpy()
    frame = pd.DataFrame({
        "kind": tx["kind"].to_numpy()[outside],
        "day": tx["time_step"].to_numpy()[outside],
        "none": tx["attempt"].eq("NONE").to_numpy(dtype=int)[outside],
        "score": np.asarray(score, dtype=np.float64)[outside],
    })
    out: dict[str, float] = {}
    for kind in KINDS:
        sub = frame.loc[frame["kind"].eq(kind)]
        daily = []
        for _, day in sub.groupby("day", sort=True):
            y = day["none"].to_numpy()
            positives = int(y.sum())
            if 0 < positives < len(y):
                daily.append(float(roc_auc_score(y, day["score"].to_numpy())))
        out[kind] = float(np.mean(daily)) if daily else np.nan
    return out


def _base_run_order(gnn_config: dict) -> list[str]:
    blends = gnn_config.get("blends") or {}
    gnn_runs = list(gnn_config["runs"])
    referenced = (
        [run for pair in gnn_config["comparisons"] for run in (pair["b"], pair["a"])]
        + [run for parts in blends.values() for run in parts]
        + gnn_runs
    )
    baselines = [run for run in referenced if run not in blends and run not in gnn_runs]
    return list(dict.fromkeys([*baselines, *gnn_runs]))


def format_verdicts(runs: pd.DataFrame, comparisons: pd.DataFrame, primary_k: int) -> list[str]:
    """Build one summary line for each of G1-G4 using the locked protocol rules."""
    primary = comparisons.loc[comparisons["k"].eq(primary_k) & comparisons["kind"].eq("all")].set_index(["a", "b"])
    lines: list[str] = []
    for code, a, b in (
        ("G1", "none_gnn", "none"),
        ("G2", "none_gnn_both", "none_both"),
        ("G3", "none_blend", "none_both"),
    ):
        row = primary.loc[(a, b)]
        status = "đạt" if bool(row["better"]) else "không đạt"
        rel = float(row["relative"])
        rel_text = "+inf" if np.isinf(rel) else f"{rel * 100:+.1f}%"
        lines.append(
            f"{code} ({a} - {b}, K={primary_k}): {status} | "
            f"{row['none_a']:.1f} vs {row['none_b']:.1f}, "
            f"hiệu {row['difference']:+.1f} [{row['low']:+.1f}, {row['high']:+.1f}], {rel_text}"
        )

    g4_rows = runs.loc[
        runs["run"].eq("none_gnn_both") & runs["period"].eq("all") & runs["k"].eq(primary_k),
        "auc_big_payer",
    ]
    g4_auc = float(g4_rows.mean()) if not g4_rows.empty else np.nan
    g4_ok = bool(np.isfinite(g4_auc) and G4_RANGE[0] <= g4_auc <= G4_RANGE[1])
    g4_status = "đạt" if g4_ok else "không đạt"
    auc_text = f"{g4_auc:.3f}" if np.isfinite(g4_auc) else "NaN"
    lines.append(f"G4 (auc_big_payer của none_gnn_both): {g4_status} | AUC = {auc_text} (mục tiêu 0.45-0.55)")
    return lines


def main(root: Path = ROOT) -> None:
    root = Path(root)
    config, none_config, gnn_config = (
        yaml.safe_load((root / f"configs/{name}.yaml").read_text(encoding="utf-8"))
        for name in ("research", "none", "none_gnn")
    )
    tx = load_scored_days(root, config, none_config["big_payer"])
    base_runs = _base_run_order(gnn_config)
    scores, seed_cols = load_gnn_scores(root / "data/predictions/research", base_runs, tx[KEYS])
    for blend_name, parts in (gnn_config.get("blends") or {}).items():
        scores[blend_name] = compute_blend(tx, scores, list(parts), seed_cols)

    ks = [int(k) for k in config["queue"]["k"]]
    primary_k = int(config["queue"]["primary_k"])
    runs, hits = count_runs(tx, scores, ks)

    aucs = {
        (run, int(col.removeprefix("seed_"))): kind_aucs(tx, frame[col].astype("float64"))
        for run, frame in scores.items()
        for col in seed_cols
    }
    is_all = runs["period"].eq("all")
    for kind in KINDS:
        runs[f"auc_{kind}"] = [
            aucs[run, seed][kind] if flag else np.nan
            for run, seed, flag in zip(runs["run"], runs["seed"], is_all)
        ]

    none_kinds = tx.loc[tx["attempt"].eq("NONE"), "kind"]
    comparisons = pd.DataFrame([
        {**pair, "kind": kind, "k": k, **compare_none_queues(
            hits[pair["a"], k][rows], hits[pair["b"], k][rows], 0, 0, **config["bootstrap"]
        )}
        for pair in gnn_config["comparisons"]
        for kind in ("all", *KINDS)
        for k in ks
        for rows in [none_kinds.eq(kind) if kind != "all" else none_kinds.notna()]
    ]).drop(columns=["attempts_a", "attempts_b"])

    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    runs.to_csv(reports / "none_gnn_runs.csv", index=False)
    comparisons.to_csv(reports / "none_gnn_comparisons.csv", index=False)

    table = (
        runs.loc[runs["period"].eq("all")]
        .groupby(["run", "k"], sort=False)
        .mean(numeric_only=True)
        .drop(columns="seed")
    )
    print(table.round(4).to_string())
    primary = comparisons.loc[comparisons["k"].eq(primary_k) & comparisons["kind"].eq("all")]
    print()
    print(primary.round(3).to_string(index=False))
    print()
    for line in format_verdicts(runs, comparisons, primary_k):
        print(line)


if __name__ == "__main__":
    main()
