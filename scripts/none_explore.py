"""Throwaway exploration on HI-Small: why is laundering outside described attempts missed?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finguard.evaluation.queue import review_rank
from finguard.ibm.columns import CURRENCIES, PAYMENT_FORMATS
from finguard.models import baselines

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/ibm_replay"
KEYS = ["tx_id", "time_step"]
part = sys.argv[1]
tx = pd.read_parquet(DATA / "transactions.parquet")
day, src, dst, minute = (tx[c].to_numpy() for c in ("time_step", "src", "dst", "minute"))
none, named = tx["attempt"].eq("NONE").to_numpy(), (~tx["attempt"].isin(["", "NONE"])).to_numpy()
illicit = tx["label"].eq(1).to_numpy()
n_acc = int(max(src.max(), dst.max())) + 1
FAR = 20000.0


def cases(known_mask):
    out = {}
    def put(name, rows, values):
        out.setdefault(name, np.zeros(len(tx), np.float32))[rows] = values
    for d in range(1, 11):
        q = np.flatnonzero(day == d)
        k = known_mask & (day < d)
        past = day < d
        ks, kd, km = src[k], dst[k], minute[k]
        cin, cout = np.bincount(kd, minlength=n_acc), np.bincount(ks, minlength=n_acc)
        lin, lout = np.full(n_acc, -np.inf), np.full(n_acc, -np.inf)
        np.maximum.at(lin, kd, km); np.maximum.at(lout, ks, km)
        flag = (cin + cout) > 0
        ps, pd_ = src[past], dst[past]
        other = ps != pd_
        exp_in = np.bincount(pd_[other & flag[ps]], minlength=n_acc)
        exp_out = np.bincount(ps[other & flag[pd_]], minlength=n_acc)
        pair = pd.Series(ks.astype(np.int64) * n_acc + kd).value_counts()
        for side, a in (("src", src[q]), ("dst", dst[q])):
            put(f"{side}_case_in", q, cin[a]); put(f"{side}_case_out", q, cout[a])
            put(f"{side}_since_case_in", q, np.minimum(minute[q] - lin[a], FAR))
            put(f"{side}_since_case_out", q, np.minimum(minute[q] - lout[a], FAR))
            put(f"{side}_exposure_in", q, exp_in[a]); put(f"{side}_exposure_out", q, exp_out[a])
        put("pair_case", q, pd.Series(src[q].astype(np.int64) * n_acc + dst[q]).map(pair).fillna(0).to_numpy())
    return pd.DataFrame(out)


def report(name, score, rows):
    """rows: positions of the scored rows."""
    d, tid, nn, nm = day[rows], tx["tx_id"].to_numpy()[rows], none[rows], named[rows]
    att = tx["attempt"].to_numpy()[rows]
    rank = review_rank(d, tid, score)
    keep = ~nm
    rank2 = review_rank(d[keep], tid[keep], score[keep])
    line = {"run": name}
    for K in (100, 200, 500, 1000, 5000):
        line[f"none@{K}"] = int((nn & (rank <= K)).sum())
        line[f"none_no_attempts@{K}"] = int((nn[keep] & (rank2 <= K)).sum())
        line[f"attempts@{K}"] = len(set(att[nm & (rank <= K)]))
    aps = [average_precision_score(nn[keep][d[keep] == x], score[keep][d[keep] == x]) for x in np.unique(d)]
    aucs = [roc_auc_score(nn[keep][d[keep] == x], score[keep][d[keep] == x]) for x in np.unique(d)]
    line |= {"none_ap": np.mean(aps), "none_auc": np.mean(aucs), "none_base": nn[keep].mean()}
    line["median_rank_none"] = float(np.median(rank[nn])); line["rows_per_day"] = len(rows) / len(np.unique(d))
    print("RESULT", {k: round(v, 4) if isinstance(v, float) else v for k, v in line.items()}, flush=True)


if part == "describe":
    feats = pd.read_parquet(DATA / "tx.parquet")
    fmt = feats[[f"format_{i}" for i in range(7)]].to_numpy().argmax(1)
    cur = feats[[f"paid_currency_{i}" for i in range(15)]].to_numpy().argmax(1)
    hist = pd.read_parquet(DATA / "minute.parquet")
    groups = {"licit": ~illicit, "attempt": named, "NONE": none}
    print(pd.DataFrame({g: m[day > 0].sum() for g, m in groups.items()}, index=["rows"]).to_string())
    print(pd.DataFrame({g: pd.Series(day[m]).value_counts().sort_index() for g, m in groups.items()}).to_string())
    print(pd.DataFrame({g: pd.Series(fmt[m]).value_counts(normalize=True) for g, m in groups.items()}).set_axis(
        [PAYMENT_FORMATS[i] for i in range(7)]).fillna(0).round(4).to_string())
    print(pd.DataFrame({g: pd.Series(cur[m]).value_counts(normalize=True) for g, m in groups.items()}).rename(
        index=dict(enumerate(CURRENCIES))).fillna(0).round(4).to_string())
    allf = pd.concat([feats.drop(columns=KEYS)[["amount_z", "hour", "same_bank", "same_account", "same_currency"]], hist.drop(columns=KEYS)], axis=1)
    print(pd.DataFrame({g: allf.loc[m].mean() for g, m in groups.items()}).round(3).to_string())
    print(pd.DataFrame({g: allf.loc[m, "amount_z"].quantile([.05, .25, .5, .75, .95]) for g, m in groups.items()}).round(3).to_string())
    ach = fmt == 0
    # How well does any single feature separate NONE from licit with the same payment format?
    for label, sel in (("all formats", np.ones(len(tx), bool)), ("ACH only", ach)):
        pos = np.flatnonzero(none & sel & (day >= 6)); neg = np.flatnonzero(~illicit & sel & (day >= 6))
        neg = np.random.default_rng(0).choice(neg, min(200000, len(neg)), replace=False)
        rows = np.r_[pos, neg]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        auc = {c: roc_auc_score(y, allf[c].to_numpy()[rows]) for c in allf}
        auc = pd.Series(auc); print(label, len(pos)); print(auc.loc[(auc - .5).abs().sort_values(ascending=False).index].head(15).round(3).to_string())
    c = cases(illicit)
    c["fmt"] = fmt
    for s in ("src", "dst"):
        c[f"{s}_case_any"] = (c[f"{s}_case_in"] + c[f"{s}_case_out"]) > 0
        c[f"{s}_exposed"] = (c[f"{s}_exposure_in"] + c[f"{s}_exposure_out"]) > 0
    flags = {
        "src was paid in a known case": c.src_case_in > 0, "src paid in a known case": c.src_case_out > 0,
        "src any": c.src_case_any, "dst was paid in a known case": c.dst_case_in > 0,
        "dst paid in a known case": c.dst_case_out > 0, "dst any": c.dst_case_any, "src or dst any": c.src_case_any | c.dst_case_any,
        "same pair in a known case": c.pair_case > 0, "src exposed": c.src_exposed, "dst exposed": c.dst_exposed,
    }
    late = day >= 6
    print(pd.DataFrame({g: {k: v[m & late].mean() for k, v in flags.items()} for g, m in groups.items()}).round(4).to_string())
    for k, v in flags.items():
        sel = v.to_numpy() & late & ~named
        print(f"{k}: rows/day={sel.sum() / 5:.0f} NONE caught={none[sel].sum()} precision={none[sel].mean():.4f}")
    # Concentration on accounts
    print("NONE tx per src account", pd.Series(src[none]).value_counts().describe().round(2).to_dict())
    print("top src", pd.Series(src[none]).value_counts().head(15).to_dict())
    tot = np.bincount(src, minlength=n_acc)
    s = pd.Series(src[none]).value_counts()
    share = (s / tot[s.index]); print("share of an account's payments that are NONE", share.describe().round(3).to_dict())
    print("share weighted by NONE tx", np.average(share, weights=s).round(3))
    # Is the source of NONE also the destination of an attempt, at any time, earlier, later?
    first_in = np.full(n_acc, np.inf); np.minimum.at(first_in, dst[illicit], minute[illicit])
    first_in_att = np.full(n_acc, np.inf); np.minimum.at(first_in_att, dst[named], minute[named])
    print("NONE whose src received laundering earlier (any minute before)", (first_in[src[none]] < minute[none]).mean().round(3),
          "from an attempt", (first_in_att[src[none]] < minute[none]).mean().round(3))
    print("self transfers", {g: (src[m] == dst[m]).mean().round(3) for g, m in groups.items()})
    sys.exit()

params = yaml.safe_load((ROOT / "configs/ibm.yaml").read_text(encoding="utf-8"))["params"]["xgboost"]
base = pd.read_parquet(DATA / "tx.parquet").drop(columns=KEYS)
base = pd.concat([base, pd.read_parquet(DATA / "minute.parquet").drop(columns=KEYS)], axis=1)
if part.endswith("_cases"):
    base = pd.concat([base, cases(illicit)], axis=1)
columns = base.columns.tolist()
if part.startswith("cv"):
    # Not causal on purpose: is there any signal in these features at all?
    from sklearn.model_selection import GroupKFold, KFold
    rows = np.flatnonzero((day >= 6) & ~named)
    score = np.zeros(len(rows))
    splitter = GroupKFold(5) if part == "cv_account" else KFold(5, shuffle=True, random_state=0)
    for tr, te in splitter.split(rows, groups=src[rows]):
        m = baselines.build_model("xgboost", {**params, "early_stopping_rounds": None, "n_estimators": 200}, 42)
        m.fit(base.iloc[rows[tr]], none[rows[tr]].astype(int), verbose=False)
        score[te] = m.predict_proba(base.iloc[rows[te]])[:, 1]
    report(part, score, rows); sys.exit()
scores, positions = [], []
for d in range(6, 11):
    known = day <= d - 1
    if part.startswith("none"):
        known &= ~named
    training = base.loc[known].assign(label=tx.loc[known, "label"], split=np.where(day[known] == d - 1, "val", "train"))
    model = baselines.train(training, "xgboost", columns, params, 42)["model"]
    target = np.flatnonzero(day == d)
    scores.append(model.predict_proba(base.iloc[target])[:, 1]); positions.append(target)
    gain = pd.Series(model.get_booster().get_score(importance_type="total_gain")).sort_values(ascending=False)
    print(d, "trees", model.best_iteration + 1, (gain / gain.sum()).head(8).round(3).to_dict(), flush=True)
report(part, np.concatenate(scores), np.concatenate(positions))
