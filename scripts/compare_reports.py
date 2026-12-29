from __future__ import annotations

import io
import math
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TREE_TOL, LINEAR_TOL = 1e-4, 5e-3
MERGE_REASONS = {"left_only": "missing in new", "right_only": "extra in new"}
GROUPS = {
    "tree": re.compile(r"^E0[3-6]T?$"),
    "linear": re.compile(r"^E0[12]T?$"),
    "neural": re.compile(r"^E(?:0[7-9]|1[0-4])$"),
    "hybrid": re.compile(r"^E(?:0[34]H|1[5-7])/(?:holdout|in_sample)$"),
}


def _finite(val: object) -> bool:
    return not pd.isna(val) and math.isfinite(float(val))


def _load_pair(root: Path, filename: str, failures: list[str]) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    local = root / "reports" / filename
    proc = subprocess.run(["git", "show", f"HEAD:reports/{filename}"], cwd=root, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        failures.append(f"Missing in git HEAD: reports/{filename}")
    if not local.is_file():
        failures.append(f"Missing local file: reports/{filename}")
    if proc.returncode != 0 or not local.is_file():
        return None
    return pd.read_csv(io.StringIO(proc.stdout)), pd.read_csv(local, encoding="utf-8")


def _with_model(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    model = df[cols[0]].astype(str) if len(cols) == 1 else df[cols[0]].astype(str) + "/" + df[cols[1]].astype(str)
    return df.assign(model=model)[["model", "seed", "average_precision"]]


def _split_groups(df: pd.DataFrame, names: tuple[str, ...], filename: str, failures: list[str]) -> dict[str, pd.DataFrame]:
    matched = pd.Series(False, index=df.index)
    out = {}
    for name in names:
        mask = df["model"].str.match(GROUPS[name])
        out[name], matched = df.loc[mask], matched | mask
    if not matched.all():
        failures.append(f"Unclassified model(s) in {filename}: {', '.join(sorted(df.loc[~matched, 'model'].unique()))}")
    return out


def _compare_group(
    title: str, filename: str, old: pd.DataFrame, new: pd.DataFrame,
    failures: list[str], tolerance: float | None = None,
) -> int:
    print(f"\n== {title} ({filename}) ==")
    merged = old.merge(new, on=["model", "seed"], how="outer", suffixes=("_old", "_new"), indicator="merge_side")
    merged = merged.sort_values(["model", "seed"]).reset_index(drop=True)
    valid = merged["average_precision_old"].map(_finite) & merged["average_precision_new"].map(_finite)
    for r in merged.loc[~valid].itertuples(index=False):
        failures.append(f"{filename}: {r.model} seed={r.seed} ({MERGE_REASONS.get(r.merge_side, 'NaN/non-finite AP')})")

    fmt = {"committed_ap": "{:.6f}".format, "new_ap": "{:.6f}".format, "diff": "{:+.6f}".format}
    if tolerance is not None:
        table = merged[["model", "seed", "average_precision_old", "average_precision_new"]].set_axis(
            ["model", "seed", "committed_ap", "new_ap"], axis=1
        )
        table["diff"] = table["new_ap"] - table["committed_ap"]
        exceeded = valid & (table["diff"].abs() >= tolerance)
        for r in table.loc[exceeded].itertuples(index=False):
            failures.append(f"{filename}: {r.model} seed={r.seed} |diff|={abs(r.diff):.2e} >= {tolerance:.0e}")
        table["status"] = "PASS"
        table.loc[exceeded, "status"], table.loc[~valid, "status"] = "FAIL", "FAIL (missing/NaN)"
        max_diff = float(table.loc[valid, "diff"].abs().max()) if valid.any() else 0.0
        note = f"{int(valid.sum())} (models: {merged['model'].nunique()}, max |diff|: {max_diff:.6f}, threshold: < {tolerance:.0e})"
    else:
        ok = valid.groupby(merged["model"]).all()
        summary = pd.DataFrame({
            "committed_ap": old.groupby("model")["average_precision"].mean(),
            "new_ap": new.groupby("model")["average_precision"].mean(),
        }).reindex(sorted(ok.index))
        summary["diff"] = (summary["new_ap"] - summary["committed_ap"]).where(ok)
        summary["status"] = ok.map({True: "INFO", False: "FAIL (missing/NaN)"})
        table = summary.reset_index()
        max_diff = float(summary.loc[ok, "diff"].abs().max()) if ok.any() else 0.0
        note = f"{int(ok.sum())} models ({int(valid.sum())} seed rows, max |diff|: {max_diff:.6f}, no threshold)"
    print(table.to_string(index=False, formatters=fmt))
    print(f"Rows compared: {note}")
    return len(set(old["model"]) & set(new["model"]))


def _compare_comparisons(root: Path, failures: list[str]) -> int:
    filename = "final_comparisons.csv"
    print(f"\n== Paired Comparisons — AP sign check ({filename}) ==")
    pair = _load_pair(root, filename, failures)
    if pair is None:
        print("Rows compared: 0 (file unavailable)")
        return 0
    old_ap = pair[0].loc[pair[0]["metric"].eq("average_precision")]
    new_ap = pair[1].loc[pair[1]["metric"].eq("average_precision")]
    m = old_ap.merge(new_ap, on=["name", "a", "b", "period"], how="outer", suffixes=("_old", "_new"), indicator="merge_side", sort=False)
    num_cols = ("difference_old", "low_old", "high_old", "difference_new", "low_new", "high_new")
    valid = pd.concat([m[c].map(_finite) for c in num_cols], axis=1).all(axis=1)
    for r in m.loc[~valid].itertuples(index=False):
        failures.append(f"{filename}: {r.a} vs {r.b} [{r.period}] ({MERGE_REASONS.get(r.merge_side, 'NaN/non-finite')})")

    excl = valid & ((m["low_old"] > 0) | (m["high_old"] < 0))
    flipped = excl & (((m["low_old"] > 0) & (m["difference_new"] <= 0)) | ((m["high_old"] < 0) & (m["difference_new"] >= 0)))
    for r in m.loc[flipped].itertuples(index=False):
        failures.append(f"{filename}: sign flipped for {r.a} vs {r.b} [{r.period}] (committed={r.difference_old:+.6f}, new={r.difference_new:+.6f})")

    table = pd.DataFrame({
        "pair": m["a"].astype(str) + " vs " + m["b"].astype(str), "period": m["period"],
        "committed_diff": m["difference_old"], "committed_low": m["low_old"],
        "committed_high": m["high_old"], "new_diff": m["difference_new"], "status": "SKIP (CI includes 0)",
    })
    table.loc[excl, "status"], table.loc[flipped, "status"], table.loc[~valid, "status"] = "PASS", "FAIL (sign flipped)", "FAIL (missing/NaN)"
    fmt = {c: "{:+.6f}".format for c in ("committed_diff", "committed_low", "committed_high", "new_diff")}
    n_pairs = len(old_ap[["name", "a", "b"]].drop_duplicates())
    print(table.to_string(index=False, formatters=fmt))
    print(f"Rows compared: {int(valid.sum())} AP rows across {n_pairs} pairs ({int(excl.sum())} CI excludes 0, {int((valid & ~excl).sum())} CI includes 0)")
    return n_pairs


def main(root: Path = ROOT) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    repo, failures, test_models = Path(root).resolve(), [], 0

    for filename, cols, specs in (
        ("baseline_val_runs.csv", ("experiment",), (("tree", "Tree Baselines — Validation", TREE_TOL), ("linear", "Linear Baselines — Validation", LINEAR_TOL))),
        ("final_test_runs.csv", ("run",), (
            ("tree", "Tree Baselines — Test", TREE_TOL), ("linear", "Linear Baselines — Test", LINEAR_TOL),
            ("neural", "Neural — Test (5-seed mean)", None), ("hybrid", "Hybrid — Test (5-seed mean, incl. E03H/E04H)", None),
        )),
    ):
        if pair := _load_pair(repo, filename, failures):
            names = tuple(name for name, _, _ in specs)
            old_g, new_g = _split_groups(_with_model(pair[0], cols), names, filename, failures), _split_groups(_with_model(pair[1], cols), names, filename, failures)
            for name, title, tol in specs:
                matched = _compare_group(title, filename, old_g[name], new_g[name], failures, tol)
                test_models += matched if filename == "final_test_runs.csv" else 0

    for title, filename, cols in (
        ("Neural — Validation (5-seed mean)", "neural_val_runs.csv", ("experiment",)),
        ("Hybrid — Validation (5-seed mean, incl. E03H/E04H)", "hybrid_val_runs.csv", ("experiment", "mode")),
        ("Ablation — Validation (5-seed mean)", "ablation_val_runs.csv", ("variant",)),
    ):
        if pair := _load_pair(repo, filename, failures):
            _compare_group(title, filename, _with_model(pair[0], cols), _with_model(pair[1], cols), failures)

    pairs = _compare_comparisons(repo, failures)
    print(f"\n== Summary ==\nTest models matched: {test_models} | Comparison pairs matched: {pairs}")
    if failures:
        print(f"Failures ({len(failures)}):\n" + "\n".join(f"  - {item}" for item in failures) + "\nRESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
