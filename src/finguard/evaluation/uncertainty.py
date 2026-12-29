from __future__ import annotations

import numpy as np
import pandas as pd


def _prepare_run_arrays(
    run_df: pd.DataFrame, tx_order: np.ndarray, y_ref: np.ndarray
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
    """Build per-seed sorted AP lookup structures and binary prediction arrays aligned to tx_order."""
    ap_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    preds_list: list[np.ndarray] = []

    for _, seed_df in run_df.groupby("seed", sort=True):
        aligned = seed_df.set_index("tx_id").reindex(tx_order)
        if aligned["score"].isna().any():
            raise ValueError("Missing transaction scores when aligning paired bootstrap runs")
        scores = aligned["score"].to_numpy(dtype=np.float64)
        thresholds = aligned["threshold"].to_numpy(dtype=np.float64)

        order = np.argsort(-scores, kind="mergesort")
        s_sorted = scores[order]
        y_sorted = y_ref[order]
        distinct_idx = np.r_[np.where(np.diff(s_sorted) != 0)[0], s_sorted.size - 1]
        ap_specs.append((order, y_sorted, distinct_idx))
        preds_list.append((scores >= thresholds).astype(np.int64))

    return ap_specs, np.vstack(preds_list)


def _weighted_ap(
    weights: np.ndarray,
    ap_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    total_pos: float,
) -> float:
    aps = []
    for order, y_sorted, distinct_idx in ap_specs:
        w_sorted = weights[order]
        tps = np.cumsum(w_sorted * y_sorted)[distinct_idx]
        tot = np.cumsum(w_sorted)[distinct_idx]
        prec = np.divide(tps, tot, out=np.zeros_like(tps, dtype=np.float64), where=tot > 0)
        delta_tps = np.diff(tps, prepend=0.0)
        aps.append(float(np.sum((delta_tps / total_pos) * prec)))
    return float(np.mean(aps))


def _weighted_f1(weights: np.ndarray, preds: np.ndarray, y_ref: np.ndarray, total_pos: float) -> float:
    tp = (preds * y_ref) @ weights
    pred_pos = preds @ weights
    denom = pred_pos + total_pos
    f1s = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0)
    return float(np.mean(f1s))


def _stratified_weights(
    step_groups: list[np.ndarray], n_total: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw bootstrap transaction frequencies preserving each time step's exact sample count."""
    weights = np.zeros(n_total, dtype=np.float64)
    for idx in step_groups:
        n_step = idx.size
        drawn = rng.integers(0, n_step, size=n_step)
        weights[idx] = np.bincount(drawn, minlength=n_step)
    return weights


def paired_bootstrap(
    frame: pd.DataFrame, a: str, b: str, samples: int, seed: int
) -> pd.DataFrame:
    """Compute paired time-step-stratified bootstrap 95% CIs for (a - b) on AP and F1."""
    if samples < 1:
        raise ValueError("samples must be at least 1")

    df_a = frame.loc[frame["run"].eq(a)]
    df_b = frame.loc[frame["run"].eq(b)]
    if df_a.empty:
        raise ValueError(f"Run '{a}' not found in frame")
    if df_b.empty:
        raise ValueError(f"Run '{b}' not found in frame")

    first_seed_a = df_a.loc[df_a["seed"].eq(df_a["seed"].min())].sort_values("tx_id")
    tx_order = first_seed_a["tx_id"].to_numpy(dtype=np.int64)
    y_ref = first_seed_a["label"].to_numpy(dtype=np.int64)
    steps_ref = first_seed_a["time_step"].to_numpy(dtype=np.int64)

    total_pos_orig = float(y_ref.sum())
    if total_pos_orig <= 0:
        raise ValueError("Input frame contains no illicit transactions")

    ap_specs_a, preds_a = _prepare_run_arrays(df_a, tx_order, y_ref)
    ap_specs_b, preds_b = _prepare_run_arrays(df_b, tx_order, y_ref)

    ones = np.ones(tx_order.size, dtype=np.float64)
    diff_ap_point = _weighted_ap(ones, ap_specs_a, total_pos_orig) - _weighted_ap(
        ones, ap_specs_b, total_pos_orig
    )
    diff_f1_point = _weighted_f1(ones, preds_a, y_ref, total_pos_orig) - _weighted_f1(
        ones, preds_b, y_ref, total_pos_orig
    )

    step_groups = [np.flatnonzero(steps_ref == step) for step in np.unique(steps_ref)]
    rng = np.random.default_rng(seed)

    boot_ap = np.empty(samples, dtype=np.float64)
    boot_f1 = np.empty(samples, dtype=np.float64)
    for sample_idx in range(samples):
        weights = _stratified_weights(step_groups, tx_order.size, rng)
        total_pos = float(np.dot(weights, y_ref))
        if total_pos <= 0:
            raise ValueError(
                f"Bootstrap sample {sample_idx} contains no illicit transactions"
            )
        boot_ap[sample_idx] = _weighted_ap(weights, ap_specs_a, total_pos) - _weighted_ap(
            weights, ap_specs_b, total_pos
        )
        boot_f1[sample_idx] = _weighted_f1(weights, preds_a, y_ref, total_pos) - _weighted_f1(
            weights, preds_b, y_ref, total_pos
        )

    ap_low, ap_high = np.quantile(boot_ap, [0.025, 0.975])
    f1_low, f1_high = np.quantile(boot_f1, [0.025, 0.975])

    return pd.DataFrame(
        [
            {
                "metric": "average_precision",
                "difference": float(diff_ap_point),
                "low": float(ap_low),
                "high": float(ap_high),
            },
            {
                "metric": "f1",
                "difference": float(diff_f1_point),
                "low": float(f1_low),
                "high": float(f1_high),
            },
        ],
        columns=["metric", "difference", "low", "high"],
    )
