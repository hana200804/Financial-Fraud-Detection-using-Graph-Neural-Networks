"""Anatomy of laundering transactions outside every described attempt (NONE): N1 and N3."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]
KINDS = ("big_payer", "one_off", "other")
GROUPS = ("licit", "attempt", "NONE")
ILLICIT_GROUPS = ("attempt", "NONE")
TRAILS = ("src_in", "src_out", "owner_in", "owner_out", "dst_in", "dst_out")
LOTTERY_MIN_ROWS = 1000

_TX_COLUMNS = ["tx_id", "minute", "time_step", "src", "dst", "label", "attempt"]
_EXTRA_COLUMNS = [
    "tx_id", "time_step", "amount_paid", "payment_format", "from_kind", "from_owner", "to_owner",
]
_LIFETIME_COLUMNS = ["tx_id", "time_step", "src_out_n", "pair_n", "src_same_n"]


def transaction_kinds(lifetime: pd.DataFrame, payment_format, big_payer: int | float) -> pd.Series:
    """Classify each transaction into big_payer, one_off, or other in protocol order."""
    missing = [c for c in ("src_out_n", "pair_n", "src_same_n") if c not in lifetime.columns]
    if missing:
        raise ValueError(f"lifetime is missing required columns {missing}")
    fmt = np.asarray(payment_format)
    if fmt.ndim != 1 or len(fmt) != len(lifetime):
        raise ValueError("payment_format must be 1D with the same length as lifetime")

    big = lifetime["src_out_n"].to_numpy() > big_payer
    one_off = (~big) & (fmt == "ACH") & (lifetime["pair_n"].to_numpy() == 0) & (
        lifetime["src_same_n"].to_numpy() == 0
    )
    return pd.Series(
        np.where(big, "big_payer", np.where(one_off, "one_off", "other")),
        index=lifetime.index,
        name="kind",
    )


def _validate_alignment(tx: pd.DataFrame, other: pd.DataFrame, name: str) -> None:
    missing = [col for col in KEYS if col not in other.columns]
    if missing:
        raise ValueError(f"{name} is missing key columns {missing}")
    if len(tx) != len(other) or any(
        not np.array_equal(tx[col].to_numpy(), other[col].to_numpy()) for col in KEYS
    ):
        raise ValueError(f"{name} rows do not match transactions.parquet on {KEYS}")


def transaction_groups(label, attempt) -> pd.Series:
    """Map (label, attempt) to licit, attempt, or NONE."""
    lbl, att = np.asarray(label), np.asarray(attempt, dtype=object)
    if lbl.ndim != 1 or lbl.shape != att.shape:
        raise ValueError("label and attempt must be 1D with the same length")
    if lbl.size and not np.isin(lbl, (0, 1)).all():
        raise ValueError("label must contain only 0 or 1")
    if pd.isna(att).any():
        raise ValueError("attempt must not contain missing values")
    is_licit = lbl == 0
    if (is_licit & (att != "")).any():
        raise ValueError("Licit rows must have an empty attempt value")
    if ((lbl == 1) & (att == "")).any():
        raise ValueError("Illicit rows must belong to an attempt or NONE")
    index = label.index if isinstance(label, pd.Series) else None
    is_none = (lbl == 1) & (att == "NONE")
    return pd.Series(
        np.where(is_licit, "licit", np.where(is_none, "NONE", "attempt")),
        index=index,
        name="group",
    )


def kind_table(kind: pd.Series, group: pd.Series, src) -> pd.DataFrame:
    """Rows, distinct payers, share of group, and rate within kind for kind x group."""
    kind_arr, group_arr = kind.to_numpy(), group.to_numpy()
    src_arr = np.asarray(src, dtype=np.int64)
    kind_masks = {k: kind_arr == k for k in KINDS}
    group_masks = {g: group_arr == g for g in GROUPS}
    kind_totals = {k: int(np.count_nonzero(m)) for k, m in kind_masks.items()}
    group_totals = {g: int(np.count_nonzero(m)) for g, m in group_masks.items()}

    records = []
    for k in KINDS:
        for g in GROUPS:
            mask = kind_masks[k] & group_masks[g]
            rows = int(np.count_nonzero(mask))
            records.append({
                "kind": k, "group": g, "rows": rows,
                "payers": int(pd.unique(src_arr[mask]).size) if rows else 0,
                "share": rows / group_totals[g] if group_totals[g] else 0.0,
                "rate": rows / kind_totals[k] if kind_totals[k] else 0.0,
            })
    return pd.DataFrame(records, columns=["kind", "group", "rows", "payers", "share", "rate"])


def format_table(payment_format, group: pd.Series) -> pd.DataFrame:
    """Rows and share of group for each payment_format x group."""
    fmt_arr, group_arr = np.asarray(payment_format), group.to_numpy()
    if fmt_arr.size == 0:
        return pd.DataFrame(columns=["payment_format", "group", "rows", "share"])

    fmt_codes, fmt_names = pd.factorize(fmt_arr, sort=True)
    group_codes = np.where(group_arr == "licit", 0, np.where(group_arr == "attempt", 1, 2))
    counts = np.bincount(
        fmt_codes * len(GROUPS) + group_codes, minlength=len(fmt_names) * len(GROUPS)
    ).reshape(len(fmt_names), len(GROUPS))
    group_totals = counts.sum(axis=0)
    records = [
        {
            "payment_format": fmt, "group": g, "rows": int(counts[i, j]),
            "share": int(counts[i, j]) / int(group_totals[j]) if group_totals[j] else 0.0,
        }
        for i, fmt in enumerate(fmt_names) for j, g in enumerate(GROUPS)
    ]
    return pd.DataFrame(records, columns=["payment_format", "group", "rows", "share"])


def twin_table(
    tx: pd.DataFrame, extra: pd.DataFrame, scored: np.ndarray, kind: pd.Series, group: pd.Series
) -> pd.DataFrame:
    """Licit twins (any day and strictly earlier) for scored attempt and NONE transactions."""
    scored_mask = np.asarray(scored, dtype=bool)
    kind_arr, group_arr = kind.to_numpy(), group.to_numpy()
    scored_illicit = np.isin(group_arr, ILLICIT_GROUPS)
    ill_idx = np.flatnonzero(scored_mask)[scored_illicit]

    twin_counts = np.zeros(len(ill_idx), dtype=np.int64)
    has_earlier = np.zeros(len(ill_idx), dtype=bool)
    if len(ill_idx):
        src_all = tx["src"].to_numpy(dtype=np.int64)
        dst_all = tx["dst"].to_numpy(dtype=np.int64)
        min_all = tx["minute"].to_numpy(dtype=np.int64)
        lbl_all = tx["label"].to_numpy()
        amt_all = extra["amount_paid"].to_numpy(dtype=np.float64)
        fmt_all = extra["payment_format"].to_numpy(dtype=object)

        ill_src, ill_dst, ill_min = src_all[ill_idx], dst_all[ill_idx], min_all[ill_idx]
        ill_amt = np.where(amt_all[ill_idx] == 0.0, 0.0, amt_all[ill_idx])
        ill_fmt = fmt_all[ill_idx]

        # Narrow licit rows progressively so grouping touches only potential twin candidates.
        cand = np.flatnonzero((lbl_all == 0) & np.isin(src_all, np.unique(ill_src)))
        if cand.size:
            cand = cand[np.isin(dst_all[cand], np.unique(ill_dst))]
        if cand.size:
            cand = cand[np.isin(amt_all[cand], np.unique(ill_amt))]
        if cand.size:
            cand_amt = amt_all[cand]
            cand_df = pd.DataFrame({
                "src": src_all[cand], "dst": dst_all[cand],
                "amount_paid": np.where(cand_amt == 0.0, 0.0, cand_amt),
                "payment_format": fmt_all[cand], "minute": min_all[cand],
            })
            stats = cand_df.groupby(
                ["src", "dst", "amount_paid", "payment_format"], sort=False
            )["minute"].agg(twin_count="size", first_minute="min")
            matched = stats.reindex(pd.MultiIndex.from_arrays([ill_src, ill_dst, ill_amt, ill_fmt]))
            found = matched["twin_count"].notna().to_numpy()
            if found.any():
                twin_counts[found] = matched["twin_count"].to_numpy()[found].astype(np.int64)
                first_min = matched["first_minute"].to_numpy()[found].astype(np.int64)
                has_earlier[found] = first_min < ill_min[found]

    ill_kind, ill_group = kind_arr[scored_illicit], group_arr[scored_illicit]
    records = []
    for k in KINDS:
        for g in ILLICIT_GROUPS:
            mask = (ill_kind == k) & (ill_group == g)
            rows = int(np.count_nonzero(mask))
            counts = twin_counts[mask]
            has_twin = counts > 0
            with_twin = int(np.count_nonzero(has_twin))
            records.append({
                "kind": k, "group": g, "rows": rows, "with_twin": with_twin,
                "share": with_twin / rows if rows else 0.0,
                "median_twins": float(np.median(counts[has_twin])) if with_twin else float("nan"),
                "with_earlier_twin": int(np.count_nonzero(has_earlier[mask])),
            })
    return pd.DataFrame(
        records,
        columns=["kind", "group", "rows", "with_twin", "share", "median_twins", "with_earlier_twin"],
    )


def big_payer_table(kind: pd.Series, group: pd.Series, src, from_kind) -> pd.DataFrame:
    """One row per big_payer sender in the scored days."""
    columns = ["payer", "owner_kind", "rows", "none", "rate"]
    bp_mask = kind.to_numpy() == "big_payer"
    if not bp_mask.any():
        return pd.DataFrame(columns=columns)

    bp_src = np.asarray(src, dtype=np.int64)[bp_mask]
    bp_none = group.to_numpy()[bp_mask] == "NONE"
    bp_owner_kind = np.asarray(from_kind)[bp_mask]
    codes, payers = pd.factorize(bp_src, sort=False)
    rows = np.bincount(codes, minlength=len(payers))
    none = np.bincount(codes[bp_none], minlength=len(payers))
    first_idx = np.empty(len(payers), dtype=np.intp)
    first_idx[codes[::-1]] = np.arange(len(codes) - 1, -1, -1)

    table = pd.DataFrame({
        "payer": payers.astype(np.int64, copy=False), "owner_kind": bp_owner_kind[first_idx],
        "rows": rows.astype(np.int64, copy=False), "none": none.astype(np.int64, copy=False),
        "rate": none / rows,
    }, columns=columns)
    return table.sort_values(["rows", "payer"], ascending=[False, True], kind="mergesort").reset_index(drop=True)


def lottery_test(big_payers: pd.DataFrame, min_rows: int = LOTTERY_MIN_ROWS) -> dict | None:
    """Pearson chi-square test of equal NONE rates across big payers with >= min_rows."""
    eligible = big_payers.loc[big_payers["rows"] >= min_rows]
    if len(eligible) < 2:
        return None
    rows = eligible["rows"].to_numpy(dtype=np.int64)
    none = eligible["none"].to_numpy(dtype=np.int64)
    total_rows, total_none = int(rows.sum()), int(none.sum())
    if total_none == 0 or total_none == total_rows:
        return None
    statistic, pvalue, dof, _ = chi2_contingency(np.column_stack((none, rows - none)), correction=False)
    return {
        "accounts": int(len(eligible)), "rows": total_rows, "none": total_none,
        "pooled_rate": total_none / total_rows,
        "statistic": float(statistic), "dof": int(dof), "pvalue": float(pvalue),
    }


def _first_minutes(entity: np.ndarray, minute: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if entity.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    order = np.lexsort((minute, entity))
    sorted_e, sorted_m = entity[order], minute[order]
    keep = np.r_[True, sorted_e[1:] != sorted_e[:-1]]
    return sorted_e[keep], sorted_m[keep]


def _earlier_than_first(
    entity: np.ndarray, minute: np.ndarray, first_ids: np.ndarray, first_min: np.ndarray
) -> np.ndarray:
    if first_ids.size == 0 or entity.size == 0:
        return np.zeros(len(entity), dtype=bool)
    pos = np.searchsorted(first_ids, entity)
    in_bounds = pos < first_ids.size
    safe_pos = np.where(in_bounds, pos, 0)
    return in_bounds & (first_ids[safe_pos] == entity) & (first_min[safe_pos] < minute)


def trail_table(
    tx: pd.DataFrame, extra: pd.DataFrame, scored: np.ndarray, group: pd.Series
) -> pd.DataFrame:
    """Count scored rows with any strictly earlier illicit transaction along six entity trails."""
    scored_mask = np.asarray(scored, dtype=bool)
    ill = tx["label"].to_numpy() == 1
    minute_all = tx["minute"].to_numpy(dtype=np.int64)
    src_all, dst_all = tx["src"].to_numpy(dtype=np.int64), tx["dst"].to_numpy(dtype=np.int64)
    from_owner_all = extra["from_owner"].to_numpy(dtype=np.int64)
    to_owner_all = extra["to_owner"].to_numpy(dtype=np.int64)

    ill_min = minute_all[ill]
    acc_in = _first_minutes(dst_all[ill], ill_min)
    acc_out = _first_minutes(src_all[ill], ill_min)
    own_in = _first_minutes(to_owner_all[ill], ill_min)
    own_out = _first_minutes(from_owner_all[ill], ill_min)

    s_min, s_src, s_dst = minute_all[scored_mask], src_all[scored_mask], dst_all[scored_mask]
    s_owner = from_owner_all[scored_mask]
    flags = {
        "src_in": _earlier_than_first(s_src, s_min, *acc_in),
        "src_out": _earlier_than_first(s_src, s_min, *acc_out),
        "owner_in": _earlier_than_first(s_owner, s_min, *own_in),
        "owner_out": _earlier_than_first(s_owner, s_min, *own_out),
        "dst_in": _earlier_than_first(s_dst, s_min, *acc_in),
        "dst_out": _earlier_than_first(s_dst, s_min, *acc_out),
    }

    group_arr = group.to_numpy()
    group_masks = {g: group_arr == g for g in GROUPS}
    group_totals = {g: int(np.count_nonzero(m)) for g, m in group_masks.items()}
    records = [
        {
            "trail": trail, "group": g, "rows": group_totals[g],
            "with_trail": (hits := int(np.count_nonzero(flags[trail] & group_masks[g]))),
            "share": hits / group_totals[g] if group_totals[g] else 0.0,
        }
        for trail in TRAILS for g in GROUPS
    ]
    return pd.DataFrame(records, columns=["trail", "group", "rows", "with_trail", "share"])


def trail_by_kind(
    tx: pd.DataFrame, extra: pd.DataFrame, scored: np.ndarray, kind: pd.Series, group: pd.Series
) -> pd.DataFrame:
    """trail_table within each kind. A payer that received dirty money once marks all its later rows."""
    parts = []
    for name in KINDS:
        in_kind = kind.to_numpy() == name
        rows = np.zeros(len(tx), dtype=bool)
        rows[np.flatnonzero(scored)[in_kind]] = True
        parts.append(trail_table(tx, extra, rows, group[in_kind]).assign(kind=name))
    table = pd.concat(parts, ignore_index=True)
    return table[["kind", *table.columns.drop("kind")]]


def main(root: Path = ROOT) -> None:
    root = Path(root)
    research = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
    none_cfg = yaml.safe_load((root / "configs/none.yaml").read_text(encoding="utf-8"))
    processed_dir = root / research["replay"]["processed_dir"]
    score_days = [int(day) for day in research["folds"]["score_days"]]

    tx = pd.read_parquet(processed_dir / "transactions.parquet", columns=_TX_COLUMNS)
    extra = pd.read_parquet(processed_dir / "extra.parquet", columns=_EXTRA_COLUMNS)
    _validate_alignment(tx, extra, "extra.parquet")
    lifetime = pd.read_parquet(processed_dir / "lifetime.parquet", columns=_LIFETIME_COLUMNS)
    _validate_alignment(tx, lifetime, "lifetime.parquet")

    scored = tx["time_step"].isin(score_days).to_numpy()
    scored_group = transaction_groups(tx.loc[scored, "label"], tx.loc[scored, "attempt"]).reset_index(drop=True)
    scored_kind = transaction_kinds(
        lifetime.loc[scored, ["src_out_n", "pair_n", "src_same_n"]].reset_index(drop=True),
        extra.loc[scored, "payment_format"].to_numpy(),
        none_cfg["big_payer"],
    )
    del lifetime

    scored_src = tx.loc[scored, "src"].to_numpy()
    tables = {
        "none_kinds": kind_table(scored_kind, scored_group, scored_src),
        "none_formats": format_table(extra.loc[scored, "payment_format"].to_numpy(), scored_group),
        "none_twins": twin_table(tx, extra, scored, scored_kind, scored_group),
        "none_big_payers": big_payer_table(
            scored_kind, scored_group, scored_src, extra.loc[scored, "from_kind"].to_numpy()
        ),
        "none_trail": trail_table(tx, extra, scored, scored_group),
        "none_trail_kinds": trail_by_kind(tx, extra, scored, scored_kind, scored_group),
    }
    lottery = lottery_test(tables["none_big_payers"], min_rows=LOTTERY_MIN_ROWS)

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(reports_dir / f"{name}.csv", index=False)
        print(f"=== {name} ===\n{table.round(4).to_string(index=False)}\n")

    if lottery is None:
        print(f"Lottery chi-square test (rows >= {LOTTERY_MIN_ROWS}): insufficient accounts or zero variance")
    else:
        print(
            f"Lottery chi-square test (accounts={lottery['accounts']}, rows={lottery['rows']:,}, "
            f"none={lottery['none']:,}, pooled_rate={lottery['pooled_rate']:.6f}): "
            f"chi2={lottery['statistic']:.4f}, df={lottery['dof']}, p={lottery['pvalue']:.4g}"
        )


if __name__ == "__main__":
    main()
