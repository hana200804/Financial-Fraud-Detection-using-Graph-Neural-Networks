"""Select and confirm research review policies on the same saved scores."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from finguard.evaluation.attempts import attempt_hits, compare_queues
from finguard.evaluation.policies import POLICIES, DailyQueue

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["tx_id", "time_step"]
METRICS = ["attempts", "attempts_total", "illicit", "none", "none_total"]


@dataclass
class Discoveries:
    attempts: set[str]
    illicit: int
    none: int


@dataclass
class PeriodResults:
    attempts: set[str]
    none_total: int
    opened: dict[tuple[str, int | None, int, int], Discoveries]

    def rows(self, period):
        for (policy, m, k, seed), found in self.opened.items():
            yield {
                "policy": policy, "m": m, "k": k, "seed": seed, "period": period,
                "attempts": len(found.attempts), "attempts_total": len(self.attempts),
                "illicit": found.illicit, "none": found.none, "none_total": self.none_total,
            }


def _review_days(tx, scores, days, policies, budgets, seeds, settings, history):
    results = {}
    for day in sorted(days):
        rows = tx["time_step"].eq(day)
        tx_id, src, dst, label = (tx.loc[rows, col].to_numpy() for col in ("tx_id", "src", "dst", "label"))
        attempt = tx.loc[rows, "attempt"]
        none = attempt.eq("NONE").to_numpy()
        results[day] = PeriodResults(set(attempt.unique()) - {"", "NONE"}, int(none.sum()), {})

        for seed, column in seeds.items():
            queue = DailyQueue(tx_id, src, dst, scores.loc[rows, column])
            for policy, m in policies:
                for k in budgets:
                    key = policy, m, k, seed
                    previous = Counter()
                    if policy == "cap_memory":
                        past = history.setdefault(key, {})
                        for old_day in tuple(past):
                            if old_day <= day - settings["memory_days"]:
                                del past[old_day]
                        for counts in past.values():
                            previous.update(counts)

                    mask = queue.select(
                        policy, k, m, prior_counts=previous, component_pool=settings["component_pool"],
                    )
                    opened = np.flatnonzero(mask)
                    if policy == "cap_memory":
                        # All reviews, including any score-order fill, count toward the next days' caps.
                        opened_src, opened_dst = src[opened], dst[opened]
                        counts = Counter(opened_src)
                        counts.update(opened_dst[opened_src != opened_dst])
                        past[day] = counts

                    reviewed_attempts = attempt.iloc[opened]
                    hits = attempt_hits(reviewed_attempts, np.ones(len(reviewed_attempts), dtype=bool))
                    results[day].opened[key] = Discoveries(
                        set(hits.index), int(np.count_nonzero(label[opened] == 1)),
                        int(np.count_nonzero(none[opened])),
                    )
    return results


def _combine(days):
    periods = list(days)
    opened = {}
    for key in periods[0].opened:
        found = [period.opened[key] for period in periods]
        opened[key] = Discoveries(
            set().union(*(item.attempts for item in found)),
            sum(item.illicit for item in found),
            sum(item.none for item in found),
        )
    return PeriodResults(
        set().union(*(period.attempts for period in periods)),
        sum(period.none_total for period in periods),
        opened,
    )


def _choose_policy(selection, policies, k, seeds):
    def sort_key(candidate):
        policy, m = candidate
        mean = np.mean([len(selection.opened[policy, m, k, seed].attempts) for seed in seeds])
        return -mean, m, POLICIES.index(policy)

    return min((candidate for candidate in policies if candidate[0] != "transaction"), key=sort_key)


def _compare(result, chosen, k, seeds, bootstrap):
    index = pd.Index(sorted(result.attempts), dtype=object)

    def queue(policy, m):
        found = {seed: result.opened[policy, m, k, seed] for seed in seeds}
        hits = pd.DataFrame({seed: index.isin(item.attempts) for seed, item in found.items()}, index=index)
        return hits, np.mean([item.none for item in found.values()])

    hits_a, none_a = queue(*chosen)
    hits_b, none_b = queue("transaction", None)
    return compare_queues(hits_a, hits_b, none_a, none_b, **bootstrap)


def evaluate(tx, scores, config):
    """Return the selected (policy, m), the review metrics, and the paired comparisons."""
    settings = config["policies"]
    budgets = config["queue"]["k"]
    seeds = {int(col.removeprefix("seed_")): col for col in scores.columns.drop(KEYS)}
    if not seeds:
        raise ValueError("The score file must include at least one seed")
    policies = [("transaction", None)] + [
        (policy, m) for policy in settings.get("names", POLICIES[1:]) for m in settings["per_group"]
    ]

    select_days, confirm_days = settings["select_days"], settings["confirm_days"]
    if (not select_days or not confirm_days or max(select_days) >= min(confirm_days)
            or set(select_days + confirm_days) != set(config["folds"]["score_days"])):
        raise ValueError("Selection days must precede confirmation days and together cover the scored days")

    history = {}
    selected_daily = _review_days(tx, scores, select_days, policies, budgets, seeds, settings, history)
    selection = _combine(selected_daily.values())
    chosen = _choose_policy(selection, policies, config["queue"]["primary_k"], seeds)
    confirmed_daily = _review_days(tx, scores, confirm_days, policies, budgets, seeds, settings, history)
    daily = selected_daily | confirmed_daily

    periods = {"select": selection, "confirm": _combine(confirmed_daily.values()), "all": _combine(daily.values())}
    metrics = pd.DataFrame([
        row for period, result in (periods | {f"day_{day}": result for day, result in daily.items()}).items()
        for row in result.rows(period)
    ]).astype({"m": "Int64"})
    policy, m = chosen
    comparisons = pd.DataFrame([
        {"a": f"{policy}:m={m}", "b": "transaction", "k": k,
         **_compare(periods[period], chosen, k, seeds, config["bootstrap"]), "period": period}
        for period in ("confirm", "all") for k in budgets
    ])
    return chosen, metrics, comparisons


def main(argv=None, root: Path = ROOT):
    parser = argparse.ArgumentParser(description="Evaluate review policies for research question R2.")
    parser.parse_args(argv)
    config = yaml.safe_load((root / "configs/research.yaml").read_text(encoding="utf-8"))
    run = config["policies"]["score"]
    tx = pd.read_parquet(
        root / config["replay"]["processed_dir"] / "transactions.parquet",
        columns=[*KEYS, "src", "dst", "label", "attempt"],
    )
    tx = tx.loc[tx["time_step"].isin(config["folds"]["score_days"])].reset_index(drop=True)
    scores = pd.read_parquet(root / f"data/predictions/research/{run}.parquet")
    if not scores[KEYS].equals(tx[KEYS]):
        raise ValueError(f"Scores of {run} do not cover the scored days in order")

    (policy, m), metrics, comparisons = evaluate(tx, scores, config)
    metrics.to_csv(root / "reports/research_r2_policies.csv", index=False)
    comparisons.to_csv(root / "reports/research_r2_comparisons.csv", index=False)

    primary = config["queue"]["primary_k"]
    print(f"Selected on days {config['policies']['select_days']}: {policy}, m={m}, K={primary}")
    at_primary = metrics.loc[metrics["k"].eq(primary)]
    by_day = at_primary["period"].str.startswith("day_")
    chosen_or_baseline = (
        (at_primary["policy"].eq(policy) & at_primary["m"].eq(m)) | at_primary["policy"].eq("transaction")
    )
    for title, table in [("Period means", at_primary.loc[~by_day]),
                         ("Daily means for the selected policy and baseline", at_primary.loc[by_day & chosen_or_baseline])]:
        means = table.groupby(["period", "policy", "m"], sort=False, dropna=False)[METRICS].mean()
        print(f"\n{title} over seeds at K={primary}\n{means.round(2).to_string()}")
    print(f"\n{comparisons.round(3).to_string(index=False)}")
    better = comparisons.loc[comparisons["period"].eq("confirm") & comparisons["k"].eq(primary), "better"].item()
    print(f"\nConfirmation at K={primary}: {'better than transaction' if better else 'insufficient evidence'}")


if __name__ == "__main__":
    main()
