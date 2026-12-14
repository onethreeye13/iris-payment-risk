import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix


def features(d):
    for k, limit in dict(new=1, cross=1, weekend=1, hour=23).items():
        if not d[k].isin(range(limit + 1)).all():
            raise ValueError(k)
    for k in ["amount", "prior"]:
        if not d[k].between(0.01, 100000).all():
            raise ValueError(k)
    return pd.DataFrame(
        {
            "Log amount": np.log1p(d.amount),
            "Log prior mean": np.log1p(d.prior),
            "Log spend ratio": np.log(d.amount / d.prior),
            "First payment to recipient": d.new,
            "Cross-border": d.cross,
            "Hour": d.hour,
            "Weekend": d.weekend,
        }
    )


def classify(p, t):
    if not (0 <= p <= 1 and 0 < t <= 1):
        raise ValueError("Invalid score or cutoff")
    return "High" if p >= t else "Medium" if p >= t / 2 else "Low"


def stats(y, p, t):
    tn, fp, fn, tp = map(
        int, confusion_matrix(y, np.asarray(p) >= t, labels=[0, 1]).ravel()
    )
    return dict(
        Precision=tp / max(1, tp + fp),
        Recall=tp / max(1, tp + fn),
        F1=2 * tp / max(1, 2 * tp + fp + fn),
        FPR=fp / max(1, fp + tn),
        FNR=fn / max(1, tp + fn),
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
    )


def explain(model, d):
    x = xgb.DMatrix(features(d), nthread=1)
    return model.predict(x), model.predict(x, pred_contribs=True)
