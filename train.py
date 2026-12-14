import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)
from xgboost import XGBClassifier
import numpy as np
from data import acquire
from risk import features, stats, explain


def tune(y, p):
    a, b, t = precision_recall_curve(y, p)
    f = 2 * a * b / (a + b + 1e-15)
    return float(t[np.argmax(f[:-1])])


def main():
    d = acquire()
    m = d.timestamp.dt.month
    d.groupby(m).is_fraud.agg(["size", "sum", "mean"]).to_csv("docs/monthly.csv")
    d.groupby("is_fraud").amount.describe().to_csv("docs/amounts.csv")
    train, val, test = d[m <= 7], d[m.between(8, 9)], d[m >= 10].copy()
    x, v, z = map(features, [train, val, test])
    y, w, u = [a.is_fraud for a in [train, val, test]]
    choices = {
        "Logistic": [
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, class_weight="balanced", max_iter=500),
            )
            for c in [0.01, 1]
        ],
        "Forest": [
            RandomForestClassifier(
                n_estimators=60,
                max_depth=h,
                class_weight="balanced",
                min_samples_leaf=5,
                n_jobs=2,
                random_state=42,
            )
            for h in [7, 13]
        ],
        "XGBoost": [
            XGBClassifier(
                n_estimators=110,
                max_depth=h,
                learning_rate=0.09,
                scale_pos_weight=15,
                n_jobs=2,
                random_state=42,
            )
            for h in [3, 6]
        ],
    }
    results = {}
    for name, models in choices.items():
        preds = [a.fit(x, y).predict_proba(v)[:, 1] for a in models]
        aps = [float(average_precision_score(w, p)) for p in preds]
        i = int(np.argmax(aps))
        t = tune(w, preds[i])
        a = models[i]
        p = a.predict_proba(z)[:, 1]
        test[name] = p
        results[name] = dict(
            candidate_AP=aps,
            chosen=i,
            threshold=t,
            AP=float(average_precision_score(u, p)),
            ROC=float(roc_auc_score(u, p)),
            **stats(u, p, t),
        )
        print(name, results[name], flush=True)
        if name == "XGBoost":
            a.get_booster().save_model("artifacts/model.ubj")
            sample = test.sample(4096, random_state=42)
            _, s = explain(a.get_booster(), sample)
            importance = dict(zip(x.columns, np.abs(s[:, :-1]).mean(0).tolist()))
    test.to_parquet("artifacts/test.parquet", index=False)
    with open("artifacts/results.json", "w") as f:
        json.dump(
            dict(
                models=results,
                importance=importance,
                splits=[[len(b), int(b.sum())] for b in [y, w, u]],
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
