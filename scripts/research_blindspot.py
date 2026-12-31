"""Evaluate splitting daily review budget with a secondary model trained on NONE laundering (R3)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from finguard.evaluation.attempts import attempt_hits
from finguard.evaluation.queue import review_rank

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]
SHARES_COLUMNS = [
    "share", "k", "seed", "period", "attempts", "attempts_total", "illicit", "none", "none_total",
]
COMPARISON_COLUMNS = [
    "period", "share", "k", "none_a", "none_b", "difference", "low", "high", "relative",
    "attempts_a", "attempts_b", "better",
]


def secondary_budget(k: int, share: float) -> int:
    """Number of daily reviews reserved for the secondary model."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if isinstance(share, bool) or not np.isfinite(share) or not 0.0 <= float(share) <= 1.0:
        raise ValueError(f"share must be finite and within [0, 1], got {share!r}")
    k_int, share_f = int(k), float(share)
    if share_f == 0.0:
        return 0
    if share_f == 1.0:
        return k_int
    return min(k_int, max(1, int(round(share_f * k_int))))


def _top_indices_by_day(
    period: np.ndarray, rank: np.ndarray, days: list[int], max_k: int
) -> dict[int, np.ndarray]:
    """Row positions of the top min(max_k, N_day) ranked transactions for each day."""
    cand = np.flatnonzero(rank <= max_k)
    order = np.lexsort((rank[cand], period[cand]))
    ordered = cand[order]
    ordered_days = period[ordered]
    starts = np.flatnonzero(np.r_[True, ordered_days[1:] != ordered_days[:-1]]) if ordered.size else np.empty(0, int)
    ends = np.append(starts[1:], ordered.size)[: starts.size]
    by_day = {int(ordered_days[s]): ordered[s:e] for s, e in zip(starts, ends)}
    return {int(day): by_day.get(int(day), np.empty(0, dtype=np.intp)) for day in days}


def _split_day(top_primary: np.ndarray, top_secondary: np.ndarray, k: int, share: float) -> np.ndarray:
    """Row indices opened on one day: K - n from primary, then n unopened from secondary."""
    n_secondary = secondary_budget(k, share)
    n_primary = int(k) - n_secondary
    opened_primary = top_primary[:n_primary]
    if n_secondary == 0:
        return opened_primary
    if n_primary == 0:
        return top_secondary[:k]
    candidates = top_secondary[:k]
    unopened = candidates[~np.isin(candidates, opened_primary)]
    return np.concatenate((opened_primary, unopened[:n_secondary]))


def allocate_reviews(period, tx_id, primary_score, secondary_score, k: int, share: float) -> np.ndarray:
    """Boolean mask of transactions opened per period under the two-model budget split."""
    periods = np.asarray(period)
    rank_primary = review_rank(periods, tx_id, primary_score)
    rank_secondary = review_rank(periods, tx_id, secondary_score)
    days = [int(d) for d in np.unique(periods)]
    top_primary = _top_indices_by_day(periods, rank_primary, days, int(k))
    top_secondary = _top_indices_by_day(periods, rank_secondary, days, int(k))
    reviewed = np.zeros(periods.shape[0], dtype=bool)
    for day in days:
        reviewed[_split_day(top_primary[day], top_secondary[day], int(k), float(share))] = True
    return reviewed


def select_share(shares_df: pd.DataFrame, candidate_shares: list[float], primary_k: int) -> float:
    """Pick the share on select_days at primary_k keeping >=95% of baseline attempts with max NONE."""
    candidates = sorted(float(s) for s in candidate_shares)
    if not candidates:
        raise ValueError("candidate_shares must not be empty")
    sub = shares_df.loc[shares_df["period"].eq("select") & shares_df["k"].eq(primary_k)]
    means = sub.groupby("share")[["attempts", "none"]].mean()
    base_attempts = float(means.loc[0.0, "attempts"])
    eligible = [s for s in candidates if float(means.loc[s, "attempts"]) >= 0.95 * base_attempts]
    if not eligible:
        return candidates[0]
    return min(eligible, key=lambda s: (-float(means.loc[s, "none"]), s))


def compare_none_queues(
    hits_a: pd.DataFrame,
    hits_b: pd.DataFrame,
    attempts_a: float,
    attempts_b: float,
    samples: int,
    seed: int,
) -> dict:
    """Difference in NONE transactions reached (a - b), its 95% CI, and the R3 protocol verdict.

    hits_* hold one row per NONE transaction and one column per seed. attempts_* are mean counts
    over seeds of distinct laundering attempts reached.
    """
    if not hits_a.index.equals(hits_b.index) or not hits_a.columns.equals(hits_b.columns):
        raise ValueError("Both queues need the same NONE transactions and the same seeds")
    rate_a = hits_a.mean(axis=1)
    rate_b = hits_b.mean(axis=1)
    none_a, none_b = float(rate_a.sum()), float(rate_b.sum())
    gap = (rate_a - rate_b).to_numpy(dtype=np.float64)
    if gap.size == 0:
        low, high = 0.0, 0.0
    else:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, gap.size, size=(samples, gap.size))
        low, high = (float(x) for x in np.quantile(gap[draws].sum(axis=1), [0.025, 0.975]))
    relative = (none_a - none_b) / none_b if none_b else (np.inf if none_a else 0.0)
    return {
        "none_a": none_a,
        "none_b": none_b,
        "difference": none_a - none_b,
        "low": low,
        "high": high,
        "relative": float(relative),
        "attempts_a": float(attempts_a),
        "attempts_b": float(attempts_b),
        "better": bool(relative >= 0.05 and low > 0 and attempts_a >= 0.95 * attempts_b),
    }


def _load_scores(path: Path, name: str, keys: pd.DataFrame) -> pd.DataFrame:
    scores = pd.read_parquet(path)
    if list(scores.columns[: len(KEYS)]) != KEYS and not set(KEYS).issubset(scores.columns):
        raise ValueError(f"Scores of {name} are missing required key columns {KEYS}")
    if not scores[KEYS].equals(keys):
        raise ValueError(f"Scores of {name} do not cover the scored days in order")
    return scores


def main(argv=None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the R3 blind-spot budget split.")
    parser.parse_args(argv)

    config = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
    blindspot = config["blindspot"]
    ks = [int(k) for k in config["queue"]["k"]]
    primary_k = int(config["queue"]["primary_k"])
    score_days = [int(d) for d in config["folds"]["score_days"]]
    select_days = [int(d) for d in blindspot["select_days"]]
    confirm_days = [int(d) for d in blindspot["confirm_days"]]
    candidate_shares = [float(s) for s in blindspot["shares"]]
    all_shares = sorted({0.0, *candidate_shares, 1.0})

    tx = pd.read_parquet(
        root / config["replay"]["processed_dir"] / "transactions.parquet",
        columns=[*KEYS, "label", "attempt"],
    )
    tx = tx.loc[tx["time_step"].isin(score_days)].reset_index(drop=True)

    primary_name, secondary_name = blindspot["primary"], blindspot["secondary"]
    pred_dir = root / "data/predictions/research"
    primary_scores = _load_scores(pred_dir / f"{primary_name}.parquet", primary_name, tx[KEYS])
    secondary_scores = _load_scores(pred_dir / f"{secondary_name}.parquet", secondary_name, tx[KEYS])

    primary_cols = list(primary_scores.columns.drop(KEYS))
    secondary_cols = list(secondary_scores.columns.drop(KEYS))
    if not primary_cols or set(primary_cols) != set(secondary_cols):
        raise ValueError(
            f"Scores of {primary_name} and {secondary_name} must contain the same seed columns"
        )
    seed_cols = sorted(primary_cols, key=lambda c: int(c.removeprefix("seed_")))

    time_step = tx["time_step"].to_numpy()
    tx_id = tx["tx_id"].to_numpy()
    label = tx["label"].to_numpy()
    attempt = tx["attempt"]
    is_none = attempt.eq("NONE").to_numpy()
    named_mask = ~attempt.isin(["", "NONE"]).to_numpy()

    period_days = {
        "select": select_days,
        "confirm": confirm_days,
        "all": score_days,
        **{f"day_{day}": [day] for day in score_days},
    }
    period_named_rows = {}
    period_named_attempts = {}
    period_none_total = {}
    for pname, days in period_days.items():
        pmask = np.isin(time_step, days)
        nrows = np.flatnonzero(pmask & named_mask)
        period_named_rows[pname] = nrows
        period_named_attempts[pname] = attempt.iloc[nrows]
        period_none_total[pname] = int(np.count_nonzero(is_none[pmask]))

    none_rows = {
        pname: np.flatnonzero(is_none & np.isin(time_step, period_days[pname]))
        for pname in ("confirm", "all")
    }

    max_k = max(ks)
    rows = []
    none_hits: dict[tuple[str, float, int], dict[int, np.ndarray]] = {}

    for col in seed_cols:
        seed = int(col.removeprefix("seed_"))
        rank_primary = review_rank(time_step, tx_id, primary_scores[col].astype("float64"))
        rank_secondary = review_rank(time_step, tx_id, secondary_scores[col].astype("float64"))
        top_primary = _top_indices_by_day(time_step, rank_primary, score_days, max_k)
        top_secondary = _top_indices_by_day(time_step, rank_secondary, score_days, max_k)

        for share in all_shares:
            for k in ks:
                opened_by_day = {
                    day: _split_day(top_primary[day], top_secondary[day], k, share)
                    for day in score_days
                }
                for pname, days in period_days.items():
                    opened = (
                        opened_by_day[days[0]]
                        if len(days) == 1
                        else np.concatenate([opened_by_day[day] for day in days])
                    )
                    nrows = period_named_rows[pname]
                    hits = attempt_hits(period_named_attempts[pname], np.isin(nrows, opened))
                    rows.append({
                        "share": share,
                        "k": k,
                        "seed": seed,
                        "period": pname,
                        "attempts": int(hits.sum()),
                        "attempts_total": int(hits.size),
                        "illicit": int(np.count_nonzero(label[opened] == 1)),
                        "none": int(np.count_nonzero(is_none[opened])),
                        "none_total": period_none_total[pname],
                    })
                    if pname in none_rows:
                        none_hits.setdefault((pname, share, k), {})[seed] = np.isin(
                            none_rows[pname], opened
                        )

    shares_df = pd.DataFrame(rows, columns=SHARES_COLUMNS)
    period_order = {name: i for i, name in enumerate(period_days)}
    shares_df = (
        shares_df.assign(_p=shares_df["period"].map(period_order))
        .sort_values(["share", "k", "seed", "_p"], kind="mergesort")
        .drop(columns="_p")
        .reset_index(drop=True)
    )
    chosen = select_share(shares_df, candidate_shares, primary_k)

    mean_attempts = shares_df.groupby(["period", "share", "k"])["attempts"].mean()
    comparisons = pd.DataFrame(
        [
            {
                "period": pname,
                "share": chosen,
                "k": k,
                **compare_none_queues(
                    pd.DataFrame(none_hits[pname, chosen, k], index=none_rows[pname]),
                    pd.DataFrame(none_hits[pname, 0.0, k], index=none_rows[pname]),
                    float(mean_attempts[pname, chosen, k]),
                    float(mean_attempts[pname, 0.0, k]),
                    **config["bootstrap"],
                ),
            }
            for pname in ("confirm", "all")
            for k in ks
        ],
        columns=COMPARISON_COLUMNS,
    )

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    shares_df.to_csv(reports_dir / "research_r3_shares.csv", index=False)
    comparisons.to_csv(reports_dir / "research_r3_comparisons.csv", index=False)

    print(f"Selected share on select_days {select_days} (K={primary_k}): {chosen}\n")
    primary_df = shares_df.loc[shares_df["k"].eq(primary_k)]
    metric_cols = ["attempts", "attempts_total", "illicit", "none", "none_total"]
    summary_periods = ["select", "confirm", "all"]
    summary = (
        primary_df.loc[primary_df["period"].isin(summary_periods)]
        .groupby(["period", "share"])[metric_cols]
        .mean()
        .reindex(pd.MultiIndex.from_product([summary_periods, all_shares], names=["period", "share"]))
    )
    print(f"Mean over seeds at K={primary_k} (select / confirm / all)\n{summary.round(2).to_string()}\n")
    day_names = [f"day_{day}" for day in score_days]
    daily = (
        primary_df.loc[primary_df["period"].isin(day_names)]
        .groupby(["period", "share"])[metric_cols]
        .mean()
        .reindex(pd.MultiIndex.from_product([day_names, all_shares], names=["period", "share"]))
    )
    print(f"Daily mean over seeds at K={primary_k}\n{daily.round(2).to_string()}\n")
    print(f"Comparison (share={chosen} vs 0.0)\n{comparisons.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
