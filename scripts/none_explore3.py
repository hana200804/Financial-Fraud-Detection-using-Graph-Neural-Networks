"""Throwaway exploration 3: two kinds of NONE, identical twins, and longer memory."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urllib.request import urlretrieve

from finguard.evaluation.queue import review_rank
from finguard.ibm.data import _BASE_URL, load_transactions
from finguard.models import baselines

ROOT = Path(__file__).resolve().parents[1]
RAW, DATA = ROOT / "data/raw/ibm", ROOT / "data/processed/ibm_replay"
KEYS = ["tx_id", "time_step"]
part = sys.argv[1]
tx = load_transactions(RAW, {"train": [1, 4], "score": [5, 10]})
stored = pd.read_parquet(DATA / "transactions.parquet", columns=[*KEYS, "minute"])
assert stored[KEYS].equals(tx[KEYS])
minute = stored["minute"].to_numpy(); day = tx["time_step"].to_numpy(); src, dst = tx["src"].to_numpy(), tx["dst"].to_numpy()
ill = tx["label"].eq(1).to_numpy(); none = tx["attempt"].eq("NONE").to_numpy(); named = ill & ~none
ach = tx["payment_format"].eq("ACH").to_numpy()
amount = tx["amount_paid"].to_numpy(); usd = amount / tx.groupby("payment_currency")["amount_paid"].transform("median").to_numpy()
STRIDE = int(minute.max()) + 2
self_tx = src == dst


def prior(event_key, event_rows, query_key, value=None, last=False):
    """Count or sum over events with the same key at strictly earlier minutes."""
    packed = event_key[event_rows].astype(np.int64) * STRIDE + minute[event_rows]
    order = np.argsort(packed, kind="stable"); packed = packed[order]
    q = query_key.astype(np.int64) * STRIDE
    right, left = np.searchsorted(packed, q + minute), np.searchsorted(packed, q)
    if last:  # minute and value of the latest event
        found = right > left
        when = np.full(len(q), -1.0); what = np.full(len(q), np.nan)
        when[found] = packed[right[found] - 1] % STRIDE
        what[found] = value[event_rows][order][right[found] - 1]
        return when, what
    if value is None:
        return (right - left).astype(float)
    total = np.r_[0.0, np.cumsum(value[event_rows][order])]
    return total[right] - total[left]


def long_features():
    real, own = np.flatnonzero(~self_tx), np.flatnonzero(self_tx)
    pair = pd.factorize(src.astype(np.int64) * (max(src.max(), dst.max()) + 1) + dst)[0]
    pair_amount = tx.groupby(["src", "dst", "amount_paid", "payment_format"], sort=False).ngroup().to_numpy()
    payer_amount = tx.groupby(["src", "amount_paid"], sort=False).ngroup().to_numpy()
    f = {
        "src_out_n": prior(src, real, src), "src_in_n": prior(dst, real, src), "dst_out_n": prior(src, real, dst), "dst_in_n": prior(dst, real, dst),
        "src_out_usd": prior(src, real, src, usd), "src_in_usd": prior(dst, real, src, usd), "dst_in_usd": prior(dst, real, dst, usd), "dst_out_usd": prior(src, real, dst, usd),
        "src_self_n": prior(src, own, src), "src_self_usd": prior(src, own, src, usd), "dst_self_n": prior(src, own, dst),
        "pair_n": prior(pair, real, pair), "pair_amount_n": prior(pair_amount, real, pair_amount), "payer_amount_n": prior(payer_amount, real, payer_amount),
        "src_out_ach_n": prior(src, np.flatnonzero(~self_tx & ach), src), "dst_in_ach_n": prior(dst, np.flatnonzero(~self_tx & ach), dst),
        "usd": usd,
    }
    when, what = prior(dst, real, src, usd, last=True); f["since_src_in"] = np.where(when >= 0, minute - when, 20000); f["ratio_last_in"] = np.nan_to_num(usd / what, nan=-1, posinf=-1)
    when, what = prior(src, real, src, usd, last=True); f["since_src_out"] = np.where(when >= 0, minute - when, 20000); f["ratio_last_out"] = np.nan_to_num(usd / what, nan=-1, posinf=-1)
    f["net_usd"] = f["src_in_usd"] - f["src_out_usd"]; f["visible_cover"] = np.minimum(f["net_usd"] / np.maximum(usd, 1e-9), 1e6)
    acc_file = RAW / "HI-Small_accounts.csv"
    if not acc_file.exists():
        urlretrieve(f"{_BASE_URL}/HI-Small_accounts.csv", acc_file)
    acc = pd.read_csv(acc_file, dtype={"Bank ID": "int64", "Account Number": str, "Entity ID": str}).drop_duplicates(["Bank ID", "Account Number"])
    acc["owner"] = pd.factorize(acc["Entity ID"])[0]; acc["kind"] = pd.factorize(acc["Entity Name"].str.split(" #").str[0])[0]
    key = acc.set_index(["Bank ID", "Account Number"]); size = np.bincount(acc["owner"])
    owners = {}
    for side in ("from", "to"):
        hit = key.reindex(pd.MultiIndex.from_frame(tx[[f"{side}_bank", f"{side}_account"]]))
        owners[side] = hit["owner"].to_numpy(dtype=np.int64); f[f"{side}_kind"] = hit["kind"].to_numpy(); f[f"{side}_owner_accounts"] = size[owners[side]]
    f["same_owner"] = owners["from"] == owners["to"]
    f["owner_out_n"] = prior(owners["from"], real, owners["from"]); f["owner_in_n"] = prior(owners["to"], real, owners["from"])
    return pd.DataFrame(f).astype(np.float32)


long = long_features()
if part == "types":
    late = day >= 6
    bins = pd.cut(long["src_out_n"], [-1, 0, 3, 30, 1000, 1e9], labels=["0", "1-3", "4-30", "31-1000", ">1000"])
    for g, m in {"NONE": none, "licit": ~ill, "attempt": named}.items():
        print(g, "\n", pd.crosstab(tx.loc[m & late, "payment_format"], bins[m & late]).to_string())
    groups = {"NONE ACH": none & ach, "NONE other": none & ~ach, "licit ACH": ~ill & ach, "licit other": ~ill & ~ach, "attempt": named}
    groups = {k: v & late for k, v in groups.items()}
    print(pd.DataFrame({g: long.loc[m].median() for g, m in groups.items()}).round(3).to_string())
    print(pd.DataFrame({g: (long.loc[m] == 0).mean() for g, m in groups.items()}).round(3).to_string())
    twin = ["src", "dst", "amount_paid", "payment_format"]
    licit = tx.loc[~ill].groupby(twin).size().rename("licit_twins")
    for g in ("NONE ACH", "NONE other", "attempt"):
        t = tx.loc[groups[g]].join(licit, on=twin)["licit_twins"].fillna(0)
        print(g, "rows", len(t), "with an identical licit payment (payer, payee, amount, format):", round((t > 0).mean(), 4), "median twins", t[t > 0].median())
    big = np.bincount(src)[src] > 1000
    for lab, m in (("big payers", big & late), ("big payers, non-ACH", big & late & ~ach), ("rest ACH", ~big & late & ach), ("rest non-ACH", ~big & late & ~ach)):
        print(lab, "payers", len(np.unique(src[m])), "rows", m.sum(), "NONE", (none & m).sum(), "rate", round(none[m].mean(), 6))
    # Is the label random inside a big payer? AUC of amount inside account 115 and friends.
    rate = pd.DataFrame({"src": src[big], "none": none[big]}).groupby("src")["none"].agg(["size", "sum", "mean"]).sort_values("size", ascending=False)
    print("big payers\n", rate.head(20).to_string(), "\nwith none", (rate["sum"] > 0).mean(), len(rate), "overall rate", none[big].mean())
    print("expected sum if the rate were equal: chi2/df", (((rate["sum"] - rate["size"] * none[big].mean()) ** 2) / (rate["size"] * none[big].mean())).mean())
    first = (long["src_out_n"] == 0).to_numpy() & ach & late & ~self_tx
    print("first ever payment and ACH: rows/day", first.sum() / 5, "NONE", none[first].sum(), "attempt", named[first].sum())
    sys.exit()

feats = pd.concat([pd.read_parquet(DATA / f"{n}.parquet").drop(columns=KEYS) for n in ("tx", "minute")], axis=1)
if "long" in part:
    feats = pd.concat([feats, long], axis=1)
params = yaml.safe_load((ROOT / "configs/ibm.yaml").read_text(encoding="utf-8"))["params"]["xgboost"]
tid = tx["tx_id"].to_numpy(); att = tx["attempt"].to_numpy()


def report(name, score, rows):
    line = {"run": name}
    rank = review_rank(day[rows], tid[rows], score)
    for K in (100, 200, 500, 1000, 5000):
        top = rows[rank <= K]
        line[f"@{K}"] = f"NONE-ACH {(none & ach)[top].sum()} other {(none & ~ach)[top].sum()} attempts {len(set(att[top][named[top]]))}"
    for g, pos in (("ACH", none & ach), ("other", none & ~ach)):
        keep = ~named[rows]; y = pos[rows][keep]; s = score[keep]; d = day[rows][keep]
        line[f"{g}_ap"] = round(float(np.mean([average_precision_score(y[d == x], s[d == x]) for x in range(6, 11)])), 4)
        line[f"{g}_auc"] = round(float(np.mean([roc_auc_score(y[d == x], s[d == x]) for x in range(6, 11)])), 4)
    print("RESULT", line, flush=True)


if part.startswith("within"):
    # A model of its own for each kind, trained and tested on the same days: can anything tell them apart?
    groups = {"big payers": (long["src_out_n"] > 1000).to_numpy() & ~ach, "one-off ACH": ach & (long["payer_amount_n"] == 0).to_numpy() & (long["pair_n"] == 0).to_numpy(),
              "first ever payment, ACH": ach & (long["src_out_n"] == 0).to_numpy() & ~self_tx}
    for name, g in groups.items():
        rows = np.flatnonzero(g & (day >= 6) & ~named)
        y = none[rows].astype(int)
        for label in (y, np.random.default_rng(0).permutation(y)):
            score, gains = np.zeros(len(rows)), 0
            for tr, te in KFold(5, shuffle=True, random_state=0).split(rows):
                m = baselines.build_model("xgboost", {**params, "early_stopping_rounds": None, "n_estimators": 100, "max_depth": 4}, 42)
                m.fit(feats.iloc[rows[tr]], label[tr], verbose=False); score[te] = m.predict_proba(feats.iloc[rows[te]])[:, 1]
                gains = gains + pd.Series(m.get_booster().get_score(importance_type="total_gain")).reindex(feats.columns).fillna(0)
            kind = "true labels" if label is y else "shuffled labels"
            top = np.argsort(-score)
            print("WITHIN", name, kind, "rows", len(rows), "NONE", y.sum(), "rate", round(y.mean(), 5), "auc", round(roc_auc_score(label, score), 4), "ap", round(average_precision_score(label, score), 5),
                  "caught in top 500/2500", label[top[:500]].sum(), label[top[:2500]].sum(), flush=True)
            if label is y:
                print((gains / gains.sum()).sort_values(ascending=False).head(12).round(3).to_dict())
    sys.exit()
if part.startswith("cv"):  # Not causal on purpose: a generous ceiling for these features
    rows = np.flatnonzero((day >= 6) & ~named); score = np.zeros(len(rows)); gains = 0
    for tr, te in KFold(5, shuffle=True, random_state=0).split(rows):
        m = baselines.build_model("xgboost", {**params, "early_stopping_rounds": None, "n_estimators": 200}, 42)
        m.fit(feats.iloc[rows[tr]], none[rows[tr]].astype(int), verbose=False); score[te] = m.predict_proba(feats.iloc[rows[te]])[:, 1]
        gains = gains + pd.Series(m.get_booster().get_score(importance_type="total_gain")).reindex(feats.columns).fillna(0)
    report(part, score, rows); print((gains / gains.sum()).sort_values(ascending=False).head(20).round(3).to_string()); sys.exit()
scores, positions = [], []
for d in range(6, 11):
    known = (day <= d - 1) & ((day >= 1) if part.startswith("minute") else ~named)
    train = feats.loc[known].assign(label=tx.loc[known, "label"], split=np.where(day[known] == d - 1, "val", "train"))
    model = baselines.train(train, "xgboost", feats.columns.tolist(), params, 42)["model"]
    target = np.flatnonzero(day == d); scores.append(model.predict_proba(feats.iloc[target])[:, 1]); positions.append(target)
    print(d, "trees", model.best_iteration + 1, flush=True)
report(part, np.concatenate(scores), np.concatenate(positions))
