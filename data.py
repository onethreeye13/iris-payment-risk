import hashlib
import urllib.request
from pathlib import Path
import pandas as pd
import numpy as np

URL = "https://huggingface.co/datasets/EpiphanyTech/SynSEPA/resolve/bf1496693743159874b53e051c657b3e5dd20393/data/synsep_full_dataset.csv"
DIGEST = "ebf1a76e105ec869da276708fef916cc50080c7f956be191ba782dfd93cd5ff5"


def prepare(d):
    d = d.drop_duplicates().sort_values(["account_id", "timestamp"]).copy()
    if d.isna().any().any() or not d.transaction_id.is_unique:
        raise ValueError("Incomplete or conflicting records")
    # Simultaneous events must not influence one another.
    g = d.groupby("account_id")
    n = g.cumcount()
    d["prior"] = (g.amount.cumsum() - d.amount) / n.replace(0, np.nan)
    d["prior"] = d.groupby(["account_id", "timestamp"]).prior.transform("first")
    d["new"] = (
        d.timestamp
        == d.groupby(["account_id", "beneficiary_iban"]).timestamp.transform("min")
    ).astype(int)
    d["cross"] = d.country_type.ne("domestic").astype(int)
    d["hour"] = d.timestamp.dt.hour
    d["weekend"] = (d.timestamp.dt.weekday >= 5).astype(int)
    d = d.dropna(subset=["prior"]).sort_values("timestamp").reset_index(drop=True)
    d["id"] = ["P%06d" % i for i in d.index]
    return d[
        [
            "id",
            "timestamp",
            "amount",
            "prior",
            "new",
            "cross",
            "hour",
            "weekend",
            "is_fraud",
        ]
    ]


def acquire():
    p = Path("raw.csv")
    if not p.exists():
        urllib.request.urlretrieve(URL, p)
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Check source hash and remove incomplete raw.csv")
    columns = "transaction_id account_id timestamp amount beneficiary_iban country_type is_fraud".split()
    parts = [
        c[c.account_id < "ACC_002000"]
        for c in pd.read_csv(
            p, usecols=columns, parse_dates=["timestamp"], chunksize=100000
        )
    ]
    return prepare(pd.concat(parts))
