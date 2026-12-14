"""Regenerate the report tables from stored out-of-time scores."""

import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, average_precision_score
from risk import stats


def main():
    d = pd.read_parquet("artifacts/test.parquet")
    models = json.loads(Path("artifacts/results.json").read_text())["models"]
    rows = []
    for name, r in models.items():
        precision, recall, _ = precision_recall_curve(d.is_fraud, d[name])
        rows.append(
            dict(
                model=name,
                PR_AUC=auc(recall, precision),
                AP=r["AP"],
                ROC_AUC=r["ROC"],
                threshold=r["threshold"],
                **stats(d.is_fraud, d[name], r["threshold"]),
            )
        )
    pd.DataFrame(rows).to_csv("docs/evaluation.csv", index=False)
    rows = []
    for month, s in d.groupby(d.timestamp.dt.month):
        rows.append(
            dict(
                month=month,
                fraud=int(s.is_fraud.sum()),
                AP=average_precision_score(s.is_fraud, s.XGBoost),
                **stats(s.is_fraud, s.XGBoost, models["XGBoost"]["threshold"]),
            )
        )
    pd.DataFrame(rows).to_csv("docs/drift.csv", index=False)


if __name__ == "__main__":
    main()
