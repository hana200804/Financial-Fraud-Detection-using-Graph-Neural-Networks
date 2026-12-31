import pandas as pd

from scripts.research_new_attempts import PAIRS, count_new


def test_only_attempts_unknown_before_their_first_day_count():
    # A began on day 1. B begins on day 6 and is opened that day. C begins on day 6 but is opened on day 7.
    tx = pd.DataFrame({
        "tx_id": range(7), "time_step": [1, 6, 6, 6, 7, 7, 7],
        "attempt": ["A", "A", "B", "C", "C", "NONE", ""],
    })
    keys = tx.loc[tx["time_step"].ge(6), ["tx_id", "time_step"]].reset_index(drop=True)
    good = keys.assign(seed_1=[0.9, 0.8, 0.1, 0.9, 0.8, 0.0])
    poor = keys.assign(seed_1=[0.0, 0.0, 0.0, 0.0, 0.9, 0.8])
    runs = dict.fromkeys(name for pair in PAIRS for name in pair)
    scores = {run: poor if run == "tx" else good for run in runs}

    table = count_new(tx, scores, [6, 7], 2, {"samples": 20, "seed": 1})
    row = table.loc[table["a"].eq("minute") & table["b"].eq("tx")].set_index("counted")
    assert row["attempts_a"].to_dict() == {"all": 3, "started_later": 2, "first_day": 1}
    assert row["attempts_total"].to_dict() == {"all": 3, "started_later": 2, "first_day": 2}
