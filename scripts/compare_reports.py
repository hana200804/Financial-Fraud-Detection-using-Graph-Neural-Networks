from __future__ import annotations

import argparse
from collections.abc import Sequence
import io
import math
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TREE_TOLERANCE = 1e-4
LINEAR_TOLERANCE = 5e-3

LINEAR_RE = re.compile(r"^E0[12]T?$")
TREE_RE = re.compile(r"^E0[3-6]T?$")
NEURAL_RE = re.compile(r"^E(?:0[7-9]|1[0-4])$")
HYBRID_RE = re.compile(r"^E(?:0[34]H|1[5-7])/(?:holdout|in_sample)$")


def _configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _classify_model(model: str) -> str | None:
    if TREE_RE.match(model):
        return "tree"
    if LINEAR_RE.match(model):
        return "linear"
    if NEURAL_RE.match(model):
        return "neural"
    if HYBRID_RE.match(model):
        return "hybrid"
    return None


def _is_finite_number(value: object) -> bool:
    if pd.isna(value):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _format_seed(value: object) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        return text[:-2]
    return text


def _seed_sort_key(seed: str) -> tuple[int, int | str]:
    try:
        return (0, int(seed))
    except ValueError:
        return (1, seed)


def _format_ap(value: float | None) -> str:
    if value is None or not _is_finite_number(value):
        return "N/A"
    return f"{value:.6f}"


def _format_diff(value: float | None) -> str:
    if value is None or not _is_finite_number(value):
        return "N/A"
    return f"{value:+.6f}"


def _print_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            parts.append(cell.rjust(widths[i]) if i in right_align else cell.ljust(widths[i]))
        return "  ".join(parts)

    print(fmt(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


def _load_csv_pair(
    root: Path,
    ref: str,
    filename: str,
    required_cols: list[str],
    failures: list[str],
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    local_path = root / "reports" / filename
    git_target = f"{ref}:reports/{filename}"

    proc = subprocess.run(
        ["git", "show", git_target],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    ok = True
    old_df: pd.DataFrame | None = None
    new_df: pd.DataFrame | None = None

    if proc.returncode != 0:
        failures.append(f"Missing committed file in git ({git_target}): {filename}")
        ok = False
    else:
        try:
            old_df = pd.read_csv(io.StringIO(proc.stdout))
        except Exception as exc:
            failures.append(f"Failed to parse committed {filename}: {exc}")
            ok = False

    if not local_path.is_file():
        failures.append(f"Missing local file: reports/{filename}")
        ok = False
    else:
        try:
            new_df = pd.read_csv(local_path, encoding="utf-8")
        except Exception as exc:
            failures.append(f"Failed to parse local reports/{filename}: {exc}")
            ok = False

    if not ok or old_df is None or new_df is None:
        return None, None

    missing_old = [col for col in required_cols if col not in old_df.columns]
    missing_new = [col for col in required_cols if col not in new_df.columns]
    if missing_old:
        failures.append(f"Missing columns in committed {filename}: {', '.join(missing_old)}")
        ok = False
    if missing_new:
        failures.append(f"Missing columns in local {filename}: {', '.join(missing_new)}")
        ok = False

    return (old_df, new_df) if ok else (None, None)


def _normalize_runs(
    df: pd.DataFrame,
    model_cols: list[str],
    filename: str,
    side: str,
    failures: list[str],
) -> pd.DataFrame:
    key_cols = [*model_cols, "seed"]
    bad_mask = pd.Series(False, index=df.index)
    for col in key_cols:
        col_na = df[col].isna()
        if col_na.any():
            failures.append(
                f"NaN in key column '{col}' ({int(col_na.sum())} row(s)) in {side} {filename}"
            )
            bad_mask |= col_na

    clean = df.loc[~bad_mask].copy()
    if len(model_cols) == 1:
        clean["model"] = clean[model_cols[0]].astype(str)
    else:
        clean["model"] = clean[model_cols[0]].astype(str) + "/" + clean[model_cols[1]].astype(str)
    clean["seed_key"] = clean["seed"].map(_format_seed)
    clean["ap"] = pd.to_numeric(clean["average_precision"], errors="coerce")

    dup_mask = clean.duplicated(subset=["model", "seed_key"], keep=False)
    if dup_mask.any():
        dup_keys = sorted(
            set(zip(clean.loc[dup_mask, "model"], clean.loc[dup_mask, "seed_key"])),
            key=lambda item: (item[0], _seed_sort_key(item[1])),
        )
        for model, seed in dup_keys:
            failures.append(f"Duplicate (model, seed) in {side} {filename}: {model} seed={seed}")
        clean = clean.drop_duplicates(subset=["model", "seed_key"], keep="first")

    return clean[["model", "seed_key", "ap"]]


def _compare_per_seed_group(
    title: str,
    filename: str,
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    tolerance: float,
    failures: list[str],
) -> int:
    print(f"\n== {title} ({filename}) ==")
    old_models = set(old_df["model"])
    new_models = set(new_df["model"])
    all_models = sorted(old_models | new_models)

    old_map = {(r.model, r.seed_key): r.ap for r in old_df.itertuples(index=False)}
    new_map = {(r.model, r.seed_key): r.ap for r in new_df.itertuples(index=False)}

    group_failures = 0
    rows: list[list[str]] = []
    max_abs_diff = 0.0
    compared_rows = 0

    for model in all_models:
        if model not in new_models:
            failures.append(f"Missing model in {filename}: {model}")
            group_failures += 1
            old_seeds = sorted(
                {s for m, s in old_map if m == model},
                key=_seed_sort_key,
            )
            for seed in old_seeds:
                old_ap = old_map[(model, seed)]
                rows.append([model, seed, _format_ap(old_ap), "MISSING", "N/A", "FAIL (missing model)"])
            continue

        if model not in old_models:
            failures.append(f"Unexpected extra model in {filename}: {model}")
            group_failures += 1
            new_seeds = sorted(
                {s for m, s in new_map if m == model},
                key=_seed_sort_key,
            )
            for seed in new_seeds:
                new_ap = new_map[(model, seed)]
                rows.append([model, seed, "MISSING", _format_ap(new_ap), "N/A", "FAIL (extra model)"])
            continue

        seeds = sorted(
            {s for m, s in old_map if m == model} | {s for m, s in new_map if m == model},
            key=_seed_sort_key,
        )
        for seed in seeds:
            key = (model, seed)
            if key not in new_map:
                failures.append(f"Missing seed in {filename}: {model} seed={seed}")
                group_failures += 1
                rows.append([model, seed, _format_ap(old_map[key]), "MISSING", "N/A", "FAIL (missing seed)"])
                continue
            if key not in old_map:
                failures.append(f"Unexpected extra seed in {filename}: {model} seed={seed}")
                group_failures += 1
                rows.append([model, seed, "MISSING", _format_ap(new_map[key]), "N/A", "FAIL (extra seed)"])
                continue

            old_ap = old_map[key]
            new_ap = new_map[key]
            old_ok = _is_finite_number(old_ap)
            new_ok = _is_finite_number(new_ap)
            if not old_ok or not new_ok:
                sides = []
                if not old_ok:
                    sides.append("committed")
                if not new_ok:
                    sides.append("new")
                failures.append(
                    f"NaN/non-finite AP in {filename} ({'/'.join(sides)}): {model} seed={seed}"
                )
                group_failures += 1
                rows.append([
                    model,
                    seed,
                    _format_ap(old_ap),
                    _format_ap(new_ap),
                    "N/A",
                    f"FAIL (NaN in {'/'.join(sides)})",
                ])
                continue

            old_val = float(old_ap)
            new_val = float(new_ap)
            diff = new_val - old_val
            abs_diff = abs(diff)
            compared_rows += 1
            if abs_diff > max_abs_diff:
                max_abs_diff = abs_diff

            if abs_diff >= tolerance:
                failures.append(
                    f"AP diff exceeds threshold in {filename}: {model} seed={seed} "
                    f"(committed={old_val:.6f}, new={new_val:.6f}, |diff|={abs_diff:.2e} >= {tolerance:.1e})"
                )
                group_failures += 1
                status = f"FAIL (>= {tolerance:.0e})"
            else:
                status = "PASS"

            rows.append([
                model,
                seed,
                _format_ap(old_val),
                _format_ap(new_val),
                _format_diff(diff),
                status,
            ])

    if rows:
        _print_table(
            ["Model", "Seed", "Committed AP", "New AP", "Diff", "Status"],
            rows,
            right_align={1, 2, 3, 4},
        )
    else:
        print("(no rows)")

    print(
        f"Rows compared: {compared_rows} "
        f"(models: {len(all_models)}, max |diff|: {max_abs_diff:.6f}, "
        f"threshold: < {tolerance:.0e}, failures: {group_failures})"
    )
    return len(old_models & new_models)


def _compare_mean_group(
    title: str,
    filename: str,
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    failures: list[str],
) -> int:
    print(f"\n== {title} ({filename}) ==")
    old_models = set(old_df["model"])
    new_models = set(new_df["model"])
    all_models = sorted(old_models | new_models)

    old_map = {(r.model, r.seed_key): r.ap for r in old_df.itertuples(index=False)}
    new_map = {(r.model, r.seed_key): r.ap for r in new_df.itertuples(index=False)}

    group_failures = 0
    rows: list[list[str]] = []
    max_abs_diff = 0.0
    compared_models = 0
    compared_seed_rows = 0

    for model in all_models:
        if model not in new_models:
            failures.append(f"Missing model in {filename}: {model}")
            group_failures += 1
            old_vals = [float(v) for (m, _), v in old_map.items() if m == model and _is_finite_number(v)]
            old_mean = sum(old_vals) / len(old_vals) if old_vals else None
            old_n = sum(1 for m, _ in old_map if m == model)
            rows.append([model, f"0/{old_n}", _format_ap(old_mean), "MISSING", "N/A", "FAIL (missing model)"])
            continue

        if model not in old_models:
            failures.append(f"Unexpected extra model in {filename}: {model}")
            group_failures += 1
            new_vals = [float(v) for (m, _), v in new_map.items() if m == model and _is_finite_number(v)]
            new_mean = sum(new_vals) / len(new_vals) if new_vals else None
            new_n = sum(1 for m, _ in new_map if m == model)
            rows.append([model, f"{new_n}/0", "MISSING", _format_ap(new_mean), "N/A", "FAIL (extra model)"])
            continue

        old_seeds = sorted({s for m, s in old_map if m == model}, key=_seed_sort_key)
        new_seeds = sorted({s for m, s in new_map if m == model}, key=_seed_sort_key)
        missing_seeds = [s for s in old_seeds if s not in new_seeds]
        extra_seeds = [s for s in new_seeds if s not in old_seeds]

        model_issues: list[str] = []
        for seed in missing_seeds:
            failures.append(f"Missing seed in {filename}: {model} seed={seed}")
            group_failures += 1
            model_issues.append(f"missing seed {seed}")
        for seed in extra_seeds:
            failures.append(f"Unexpected extra seed in {filename}: {model} seed={seed}")
            group_failures += 1
            model_issues.append(f"extra seed {seed}")

        common_seeds = [s for s in old_seeds if s in new_seeds]
        old_vals: list[float] = []
        new_vals: list[float] = []
        has_nan = False
        for seed in old_seeds:
            val = old_map[(model, seed)]
            if not _is_finite_number(val):
                failures.append(f"NaN/non-finite AP in {filename} (committed): {model} seed={seed}")
                group_failures += 1
                has_nan = True
                model_issues.append(f"committed NaN seed {seed}")
            else:
                old_vals.append(float(val))
        for seed in new_seeds:
            val = new_map[(model, seed)]
            if not _is_finite_number(val):
                failures.append(f"NaN/non-finite AP in {filename} (new): {model} seed={seed}")
                group_failures += 1
                has_nan = True
                model_issues.append(f"new NaN seed {seed}")
            else:
                new_vals.append(float(val))

        seed_label = f"{len(new_seeds)}/{len(old_seeds)}"
        if model_issues or has_nan or not old_vals or not new_vals:
            old_mean = sum(old_vals) / len(old_vals) if len(old_vals) == len(old_seeds) and old_vals else None
            new_mean = sum(new_vals) / len(new_vals) if len(new_vals) == len(new_seeds) and new_vals else None
            rows.append([
                model,
                seed_label,
                _format_ap(old_mean),
                _format_ap(new_mean),
                "N/A",
                f"FAIL ({'; '.join(model_issues)})",
            ])
            continue

        old_mean = sum(old_vals) / len(old_vals)
        new_mean = sum(new_vals) / len(new_vals)
        diff = new_mean - old_mean
        abs_diff = abs(diff)
        compared_models += 1
        compared_seed_rows += len(common_seeds)
        if abs_diff > max_abs_diff:
            max_abs_diff = abs_diff

        rows.append([
            model,
            seed_label,
            _format_ap(old_mean),
            _format_ap(new_mean),
            _format_diff(diff),
            "INFO",
        ])

    if rows:
        _print_table(
            ["Model", "Seeds", "Committed AP", "New AP", "Diff", "Status"],
            rows,
            right_align={1, 2, 3, 4},
        )
    else:
        print("(no rows)")

    print(
        f"Rows compared: {compared_models} models ({compared_seed_rows} seed rows, "
        f"max |diff|: {max_abs_diff:.6f}, no threshold, failures: {group_failures})"
    )
    return len(old_models & new_models)


def _compare_comparisons(root: Path, ref: str, failures: list[str]) -> tuple[int, int]:
    filename = "final_comparisons.csv"
    print(f"\n== Paired Comparisons — AP sign check ({filename}) ==")
    required = ["name", "a", "b", "period", "metric", "difference", "low", "high"]
    old_df, new_df = _load_csv_pair(root, ref, filename, required, failures)
    if old_df is None or new_df is None:
        print("Rows compared: 0 (file unavailable)")
        return 0, 0

    old_ap = old_df.loc[old_df["metric"].astype(str).eq("average_precision")].copy()
    new_ap = new_df.loc[new_df["metric"].astype(str).eq("average_precision")].copy()

    if old_ap.empty:
        failures.append(f"No average_precision rows found in committed {filename}")
        print("Rows compared: 0")
        return 0, 0

    key_cols = ["name", "a", "b", "period"]
    cleaned: dict[str, pd.DataFrame] = {}
    for side, frame in (("committed", old_ap), ("new", new_ap)):
        bad_mask = pd.Series(False, index=frame.index)
        for col in key_cols:
            col_na = frame[col].isna()
            if col_na.any():
                failures.append(
                    f"NaN in key column '{col}' ({int(col_na.sum())} row(s)) in {side} {filename}"
                )
                bad_mask |= col_na
        sub = frame.loc[~bad_mask].copy()
        for col in key_cols:
            sub[col] = sub[col].astype(str)
        for col in ("difference", "low", "high"):
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
        dup_mask = sub.duplicated(subset=key_cols, keep=False)
        if dup_mask.any():
            for row in sub.loc[dup_mask, key_cols].drop_duplicates().itertuples(index=False):
                failures.append(
                    f"Duplicate comparison row in {side} {filename}: "
                    f"{row.a} vs {row.b} [{row.period}] ({row.name})"
                )
            sub = sub.drop_duplicates(subset=key_cols, keep="first")
        cleaned[side] = sub

    old_map = {
        (r.name, r.a, r.b, r.period): (r.difference, r.low, r.high)
        for r in cleaned["committed"].itertuples(index=False)
    }
    new_map = {
        (r.name, r.a, r.b, r.period): (r.difference, r.low, r.high)
        for r in cleaned["new"].itertuples(index=False)
    }

    # Preserve committed order, then append any unexpected extra keys.
    ordered_keys = list(old_map.keys()) + [k for k in new_map if k not in old_map]

    group_failures = 0
    rows: list[list[str]] = []
    compared_rows = 0
    checked_sign = 0
    ci_includes_zero = 0

    for key in ordered_keys:
        name, a, b, period = key
        pair_label = f"{a} vs {b}"
        if key not in new_map:
            old_diff, old_low, old_high = old_map[key]
            failures.append(
                f"Missing comparison row in {filename}: {pair_label} [{period}] ({name})"
            )
            group_failures += 1
            rows.append([
                pair_label,
                period,
                _format_diff(old_diff),
                f"[{_format_diff(old_low)}, {_format_diff(old_high)}]",
                "MISSING",
                "FAIL (missing row)",
            ])
            continue
        if key not in old_map:
            new_diff, _, _ = new_map[key]
            failures.append(
                f"Unexpected extra comparison row in {filename}: {pair_label} [{period}] ({name})"
            )
            group_failures += 1
            rows.append([
                pair_label,
                period,
                "MISSING",
                "N/A",
                _format_diff(new_diff),
                "FAIL (extra row)",
            ])
            continue

        old_diff, old_low, old_high = old_map[key]
        new_diff, new_low, new_high = new_map[key]
        old_ok = all(_is_finite_number(v) for v in (old_diff, old_low, old_high))
        new_ok = all(_is_finite_number(v) for v in (new_diff, new_low, new_high))
        if not old_ok or not new_ok:
            sides = []
            if not old_ok:
                sides.append("committed")
            if not new_ok:
                sides.append("new")
            failures.append(
                f"NaN/non-finite comparison value in {filename} ({'/'.join(sides)}): "
                f"{pair_label} [{period}] ({name})"
            )
            group_failures += 1
            rows.append([
                pair_label,
                period,
                _format_diff(old_diff),
                f"[{_format_diff(old_low)}, {_format_diff(old_high)}]",
                _format_diff(new_diff),
                f"FAIL (NaN in {'/'.join(sides)})",
            ])
            continue

        old_d, old_l, old_h = float(old_diff), float(old_low), float(old_high)
        new_d = float(new_diff)
        compared_rows += 1
        ci_text = f"[{old_l:+.4f}, {old_h:+.4f}]"

        if old_l > 0 or old_h < 0:
            checked_sign += 1
            flipped = (old_l > 0 and new_d <= 0) or (old_h < 0 and new_d >= 0)
            if flipped:
                failures.append(
                    f"Sign flipped in {filename}: {pair_label} [{period}] ({name}) "
                    f"committed={old_d:+.6f} CI={ci_text}, new={new_d:+.6f}"
                )
                group_failures += 1
                status = "FAIL (sign flipped)"
            else:
                status = "PASS"
        else:
            ci_includes_zero += 1
            status = "SKIP (CI includes 0)"

        rows.append([
            pair_label,
            period,
            _format_diff(old_d),
            ci_text,
            _format_diff(new_d),
            status,
        ])

    _print_table(
        ["Pair", "Period", "Committed Diff", "Committed 95% CI", "New Diff", "Status"],
        rows,
        right_align={2, 3, 4},
    )
    pairs_count = len({(name, a, b) for name, a, b, _ in old_map})
    print(
        f"Rows compared: {compared_rows} AP rows across {pairs_count} pairs "
        f"({checked_sign} CI excludes 0, {ci_includes_zero} CI includes 0, "
        f"failures: {group_failures})"
    )
    return pairs_count, compared_rows


def _filter_by_groups(
    df: pd.DataFrame,
    allowed: set[str],
    filename: str,
    side: str,
    failures: list[str],
) -> dict[str, pd.DataFrame]:
    groups = df["model"].map(_classify_model)
    bad = ~groups.isin(allowed)
    if bad.any():
        unknown_models = sorted(df.loc[bad, "model"].unique())
        failures.append(
            f"Unclassified model(s) in {side} {filename}: {', '.join(unknown_models)}"
        )
    return {group: df.loc[groups.eq(group)].copy() for group in allowed}


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(
        description="Compare reproduced CSV reports in reports/ against committed git versions."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help="Repository root directory (default: repo root).",
    )
    parser.add_argument(
        "--ref",
        default="HEAD",
        help="Git revision to compare against (default: HEAD).",
    )
    args = parser.parse_args(argv)
    repo_root = Path(args.root).resolve()
    ref = str(args.ref)

    failures: list[str] = []

    # 1. Validation baselines (E03-E06 + T: < 1e-4; E01-E02 + T: < 5e-3)
    b_old_raw, b_new_raw = _load_csv_pair(
        repo_root, ref, "baseline_val_runs.csv", ["experiment", "seed", "average_precision"], failures
    )
    if b_old_raw is not None and b_new_raw is not None:
        b_old = _normalize_runs(b_old_raw, ["experiment"], "baseline_val_runs.csv", "committed", failures)
        b_new = _normalize_runs(b_new_raw, ["experiment"], "baseline_val_runs.csv", "new", failures)
        b_old_groups = _filter_by_groups(b_old, {"tree", "linear"}, "baseline_val_runs.csv", "committed", failures)
        b_new_groups = _filter_by_groups(b_new, {"tree", "linear"}, "baseline_val_runs.csv", "new", failures)
        _compare_per_seed_group(
            "Tree Baselines — Validation (E03-E06, T)",
            "baseline_val_runs.csv",
            b_old_groups["tree"],
            b_new_groups["tree"],
            TREE_TOLERANCE,
            failures,
        )
        _compare_per_seed_group(
            "Linear Baselines — Validation (E01-E02, T)",
            "baseline_val_runs.csv",
            b_old_groups["linear"],
            b_new_groups["linear"],
            LINEAR_TOLERANCE,
            failures,
        )
    else:
        print("\n== Baselines — Validation (baseline_val_runs.csv) ==")
        print("Rows compared: 0 (file unavailable)")

    # 2. Validation neural, hybrid, ablation (5-seed mean AP, no threshold)
    val_mean_specs = [
        ("Neural — Validation (5-seed mean)", "neural_val_runs.csv", ["experiment"]),
        ("Hybrid — Validation (5-seed mean, incl. E03H/E04H)", "hybrid_val_runs.csv", ["experiment", "mode"]),
        ("Ablation — Validation (5-seed mean)", "ablation_val_runs.csv", ["variant"]),
    ]
    for title, filename, model_cols in val_mean_specs:
        old_raw, new_raw = _load_csv_pair(
            repo_root, ref, filename, [*model_cols, "seed", "average_precision"], failures
        )
        if old_raw is not None and new_raw is not None:
            old_norm = _normalize_runs(old_raw, model_cols, filename, "committed", failures)
            new_norm = _normalize_runs(new_raw, model_cols, filename, "new", failures)
            _compare_mean_group(title, filename, old_norm, new_norm, failures)
        else:
            print(f"\n== {title} ({filename}) ==")
            print("Rows compared: 0 (file unavailable)")

    # 3. Test runs (all 28 models split into tree, linear, neural, hybrid)
    test_models_covered = 0
    t_old_raw, t_new_raw = _load_csv_pair(
        repo_root, ref, "final_test_runs.csv", ["run", "seed", "average_precision"], failures
    )
    if t_old_raw is not None and t_new_raw is not None:
        t_old = _normalize_runs(t_old_raw, ["run"], "final_test_runs.csv", "committed", failures)
        t_new = _normalize_runs(t_new_raw, ["run"], "final_test_runs.csv", "new", failures)
        allowed_test = {"tree", "linear", "neural", "hybrid"}
        t_old_groups = _filter_by_groups(t_old, allowed_test, "final_test_runs.csv", "committed", failures)
        t_new_groups = _filter_by_groups(t_new, allowed_test, "final_test_runs.csv", "new", failures)
        test_models_covered += _compare_per_seed_group(
            "Tree Baselines — Test (E03-E06, T)",
            "final_test_runs.csv",
            t_old_groups["tree"],
            t_new_groups["tree"],
            TREE_TOLERANCE,
            failures,
        )
        test_models_covered += _compare_per_seed_group(
            "Linear Baselines — Test (E01-E02, T)",
            "final_test_runs.csv",
            t_old_groups["linear"],
            t_new_groups["linear"],
            LINEAR_TOLERANCE,
            failures,
        )
        test_models_covered += _compare_mean_group(
            "Neural — Test (5-seed mean)",
            "final_test_runs.csv",
            t_old_groups["neural"],
            t_new_groups["neural"],
            failures,
        )
        test_models_covered += _compare_mean_group(
            "Hybrid — Test (5-seed mean, incl. E03H/E04H)",
            "final_test_runs.csv",
            t_old_groups["hybrid"],
            t_new_groups["hybrid"],
            failures,
        )
    else:
        print("\n== Final Test Runs (final_test_runs.csv) ==")
        print("Rows compared: 0 (file unavailable)")

    # 4. Paired comparisons (13 pairs, AP rows)
    pairs_covered, _ = _compare_comparisons(repo_root, ref, failures)

    print("\n== Summary ==")
    print(f"Test models matched: {test_models_covered} | Comparison pairs matched: {pairs_covered}")
    if failures:
        print(f"Failures ({len(failures)}):")
        for item in failures:
            print(f"  - {item}")
        print("RESULT: FAIL")
        return 1

    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
