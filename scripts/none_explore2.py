"""Throwaway exploration 2: does the owner of the account explain laundering outside attempts?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finguard.ibm.data import _BASE_URL, load_transactions
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/ibm"
pd.set_option("display.width", 220, "display.max_columns", 40)
tx = load_transactions(RAW, {"train": [1, 4], "score": [5, 10]})
acc_file = RAW / "HI-Small_accounts.csv"
if not acc_file.exists():
    urlretrieve(f"{_BASE_URL}/HI-Small_accounts.csv", acc_file)
acc = pd.read_csv(acc_file, dtype={"Bank ID": "int64", "Account Number": str, "Entity ID": str})
acc = acc.drop_duplicates(["Bank ID", "Account Number"])
acc["owner"] = pd.factorize(acc["Entity ID"])[0]
acc["kind"] = acc["Entity Name"].str.split(" #").str[0]
key = acc.set_index(["Bank ID", "Account Number"])
for side in ("from", "to"):
    hit = key.reindex(pd.MultiIndex.from_frame(tx[[f"{side}_bank", f"{side}_account"]]))
    tx[f"{side}_owner"] = hit["owner"].fillna(-1).astype(int).to_numpy()
    tx[f"{side}_kind"] = hit["kind"].fillna("missing").to_numpy()
none = tx["attempt"].eq("NONE").to_numpy(); named = (~tx["attempt"].isin(["", "NONE"])).to_numpy(); ill = tx["label"].eq(1).to_numpy()
groups = {"licit": ~ill, "attempt": named, "NONE": none}
day = tx["time_step"].to_numpy(); minute = ((tx["timestamp"] - pd.Timestamp("2022-09-01")) // pd.Timedelta(minutes=1)).to_numpy()
fo, to = tx["from_owner"].to_numpy(), tx["to_owner"].to_numpy()
print("owner missing", (fo < 0).mean(), (to < 0).mean())
for side in ("from", "to"):
    print(side, "\n", pd.DataFrame({g: tx.loc[m, f"{side}_kind"].value_counts(normalize=True) for g, m in groups.items()}).fillna(0).round(4).to_string())
print("kind pairs NONE\n", tx.loc[none].groupby(["from_kind", "to_kind"]).size().sort_values(ascending=False).head(12))
print("same owner on both sides", {g: round((fo[m] == to[m]).mean(), 4) for g, m in groups.items()})
nacc = np.bincount(acc["owner"]); 
print("accounts of payer owner", {g: pd.Series(nacc[fo[m]]).describe().round(1).to_dict() for g, m in groups.items()})
n = acc["owner"].max() + 1
def earliest(rows, who, mask):
    first = np.full(n, np.inf); np.minimum.at(first, who[mask], minute[mask]); return first[rows] 
late = day >= 6
tab = {}
for label, who, mask in [
    ("payer's owner received any laundering before", to, ill), ("... from an attempt", to, named), ("... from NONE", to, none),
    ("payer's owner sent any laundering before", fo, ill), ("... in an attempt", fo, named), ("... in NONE", fo, none)]:
    f = earliest(fo, who, mask)
    tab[label] = {g: (f[m & late] < minute[m & late]).mean() for g, m in groups.items()}
    sel = (f < minute) & late & ~named
    tab[label] |= {"rows/day": sel.sum() / 5, "precision": none[sel].mean()}
print(pd.DataFrame(tab).T.round(4).to_string())
# Owner-level share
s = pd.Series(fo[none]).value_counts(); tot = np.bincount(fo[fo >= 0], minlength=n)
print("NONE per payer owner", s.describe().round(2).to_dict(), s.head(12).to_dict()); print("share of owner's payments", (s / tot[s.index]).describe().round(3).to_dict())
att_owner = set(fo[named]) | set(to[named])
print("payer owner ever in an attempt (any day)", {g: round(pd.Series(fo[m]).isin(att_owner).mean(), 4) for g, m in groups.items()})
none_owner = set(fo[none])
print("attempt senders whose owner also pays NONE", round(pd.Series(fo[named]).isin(none_owner).mean(), 4))
# What is the recipient?
cents = (tx["amount_paid"] * 100).round().astype("int64")
print("round amounts", {g: [(cents[m] % q == 0).mean().round(4) for q in (100, 1000, 10000)] for g, m in groups.items()})
print("paid equals received", {g: (tx.loc[m, "amount_paid"] == tx.loc[m, "amount_received"]).mean().round(4) for g, m in groups.items()})
# Repeats: same pair, same amount, same format anywhere else in the data
k = tx.groupby(["src", "dst", "amount_paid", "payment_format"])["tx_id"].transform("size").to_numpy()
k2 = tx.groupby(["src", "dst"])["tx_id"].transform("size").to_numpy()
k3 = tx.groupby(["src", "amount_paid"])["tx_id"].transform("size").to_numpy()
for lab, v in (("pair+amount+format repeats", k), ("pair repeats", k2), ("payer+amount repeats", k3)):
    print(lab, {g: round((v[m] > 1).mean(), 4) for g, m in groups.items()})
usd = tx["payment_currency"].eq("US Dollar").to_numpy()
print("USD amount quantiles\n", pd.DataFrame({f"{g}/{f}": tx.loc[m & usd & tx["payment_format"].eq(f).to_numpy(), "amount_paid"].quantile([.05, .25, .5, .75, .95, .99]) for f in ("ACH", "Cheque", "Credit Card", "Cash") for g, m in groups.items() if g != "attempt" or f == "ACH"}).round(2).to_string())
print("hour of day", pd.DataFrame({g: tx.loc[m, "timestamp"].dt.hour.value_counts(normalize=True) for g, m in groups.items()}).sort_index().round(3).T.to_string())
cols = ["timestamp", "src", "dst", "from_owner", "to_owner", "from_kind", "to_kind", "amount_paid", "payment_currency", "payment_format", "attempt", "label"]
print(tx.loc[none & late, cols].sample(25, random_state=1).sort_values("timestamp").to_string())
# Everything done by some low-activity NONE payers
cnt = np.bincount(tx["src"]); cand = [a for a in pd.unique(tx.loc[none & late, "src"]) if 2 <= cnt[a] <= 8][:10]
for a in cand:
    print("---", a); print(tx.loc[(tx["src"] == a) | (tx["dst"] == a), cols].to_string(header=False))
for a in (115, 4049):
    r = tx.loc[tx["src"] == a]; print("big", a, r["from_kind"].iloc[0], len(r), r["label"].sum(), r["payment_format"].value_counts().to_dict(), r.loc[r.label == 1, "payment_format"].value_counts().to_dict())
    print(r.groupby("time_step")["label"].agg(["size", "sum"]).T.to_string())
    print(r.groupby("label")["amount_paid"].describe().round(1).to_string()); print(r.groupby("label")["payment_currency"].value_counts().head(8).to_string())
