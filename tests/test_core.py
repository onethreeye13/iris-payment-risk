import json
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
import xgboost as xgb
from data import prepare
from risk import features, explain, classify, stats
from train import tune

d = pd.read_parquet("artifacts/test.parquet")


def test_history():
    x = pd.DataFrame(
        dict(
            transaction_id=list("abcd"),
            account_id=["a"] * 4,
            timestamp=pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"]
            ),
            amount=[10, 20, 30, 400],
            beneficiary_iban=list("abba"),
            country_type=["domestic"] * 4,
            is_fraud=[1, 0, 0, 0],
        )
    )
    out = prepare(pd.concat([x, x]).iloc[::-1])
    assert out.prior.tolist() == [10, 10, 20]
    assert out.new.tolist() == [1, 1, 0]
    assert "account_id" not in out


@pytest.mark.parametrize(
    "k,v",
    [
        ("hour", 24),
        ("amount", 0),
        ("prior", np.nan),
        ("weekend", 2),
        ("new", -1),
        ("cross", 0.1),
    ],
)
def test_input(k, v):
    with pytest.raises(ValueError):
        features(d.head().assign(**{k: v}))


def test_feature_contract():
    x = d.head()
    pd.testing.assert_frame_equal(
        features(x), features(x.iloc[:, ::-1].assign(is_fraud=1))
    )
    assert features(x).shape == (5, 7)


def test_inference():
    model = xgb.Booster(params={"nthread": 1})
    model.load_model("artifacts/model.ubj")
    x = d.sample(500, random_state=3)
    p, s = explain(model, x)
    np.testing.assert_allclose(p, x.XGBoost, atol=1e-6)
    np.testing.assert_allclose(1 / (1 + np.exp(-s.sum(axis=1))), p, atol=1e-5)


def test_policy():
    assert [classify(p, 0.8) for p in [0.39, 0.4, 0.8]] == ["Low", "Medium", "High"]
    with pytest.raises(ValueError):
        classify(np.nan, 0.8)
    assert tune([0, 1, 1], [0.1, 0.6, 0.8]) == 0.6


def test_metrics():
    for k, r in json.loads(Path("artifacts/results.json").read_text())[
        "models"
    ].items():
        for metric, value in stats(d.is_fraud, d[k], r["threshold"]).items():
            assert value == r[metric]
    assert stats([0, 1], [0.1, 0.2], 0.8)["Precision"] == 0
