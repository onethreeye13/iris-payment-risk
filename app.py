import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from risk import explain, features, stats, classify
from charts import trend, amounts, bars, curves

st.set_page_config(page_title="Iris · Payment intelligence", layout="wide")
st.markdown(
    """<style>
[data-testid=stHeader]{background:transparent}
.block-container{padding:3rem 4% 3rem;max-width:1560px}
[data-testid=stSidebar]{background:#101529;border-right:1px solid #252c43}
[data-testid=stSidebar] h1{font-size:2rem;letter-spacing:-1px}
h1{letter-spacing:-1.3px;font-weight:650}
[data-testid=stMetric], [data-testid=stVerticalBlockBorderWrapper]{background:#13192D;border:1px solid #29314A!important;border-radius:16px}
[data-testid=stMetric]{padding:14px 18px;background:linear-gradient(120deg,#201F3C,#141A30)}
[data-testid=stMetricValue]{font-size:1.8rem;font-weight:600}
[data-testid=stMetricLabel]{color:#CAC9E6}
.kicker{color:#C2AEFF;font-size:11px;font-weight:700;letter-spacing:2px}
[data-testid=stSidebar] [role=radiogroup] label{padding:10px;width:100%;border-radius:9px}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:#302952}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load():
    model = xgb.Booster(params={"nthread": 1})
    model.load_model("artifacts/model.ubj")
    return (
        model,
        pd.read_parquet("artifacts/test.parquet"),
        json.loads(Path("artifacts/results.json").read_text()),
    )


model, d, r = load()
res = r["models"]
t = res["XGBoost"]["threshold"]
levels = ["Low", "Medium", "High"]
bands = pd.cut(d.XGBoost, [-1, t / 2, t, 2], labels=levels, right=False)
pages = ["Risk overview", "Transaction simulator", "Explainability", "Performance lab"]
with st.sidebar:
    st.markdown("# :violet[◉]  Iris")
    st.caption("PAYMENT INTELLIGENCE")
    st.divider()
    page = st.radio("Workspace", pages, label_visibility="collapsed")
    st.divider()
    st.markdown("**SynSEPA**  ·  Q4 2024")
    st.caption("Synthetic payments · EUR\n\nResearch demo only. No live decisions.")
    st.markdown(
        "[Data credits ↗](https://huggingface.co/datasets/EpiphanyTech/SynSEPA)"
    )
st.markdown(
    "<div class=kicker>IRIS &nbsp; / &nbsp; RISK ANALYTICS &nbsp; / &nbsp; 0"
    + str(pages.index(page) + 1)
    + "</div>",
    unsafe_allow_html=True,
)
st.title(page)


def cards(items):
    for col, (k, v) in zip(st.columns(len(items)), items.items()):
        col.metric(k, v)


def local(row):
    p, s = explain(model, row)
    contributions = pd.Series(s[0, :-1], index=features(row).columns)
    st.markdown("**Score drivers** · :red[↑ raises]  /  :green[↓ lowers]")
    bars(contributions)
    st.caption(
        f"TreeSHAP · baseline {s[0, -1]:+.2f} plus contributions = {s.sum():+.2f} log-odds. These describe model behaviour, not causes."
    )
    return float(p[0])


if page == pages[0]:
    a, b, c = st.columns([1, 1, 1.6])
    month = a.selectbox("Period", ["All Q4", "October", "November", "December"])
    band = b.selectbox("Risk band", ["All levels"] + levels)
    query = c.text_input("Payment ID", placeholder="Search payments, e.g. P300012")
    view = d.assign(Band=bands)
    if month != "All Q4":
        view = view[
            view.timestamp.dt.month
            == ["October", "November", "December"].index(month) + 10
        ]
    if band != "All levels":
        view = view[view.Band == band]
    view = view[view.id.str.contains(query.strip().upper(), regex=False)]
    if view.empty:
        st.info("No payments match. Clear the ID or widen your filters.")
        st.stop()
    cards(
        {
            "Payments": f"{len(view):,}",
            "Volume": f"€{view.amount.sum():,.0f}",
            "Labelled fraud": f"{view.is_fraud.sum():,}",
            "Fraud rate": f"{view.is_fraud.mean():.3%}",
        }
    )
    a, b = st.columns([1.35, 1])
    with a.container(border=True):
        st.markdown("**Daily fraud rate**  ·  share of payments")
        trend(view)
    with b.container(border=True):
        st.markdown("**Payment amounts**  ·  count by EUR range")
        amounts(view)
    st.markdown("#### Payment ledger")
    st.caption(
        "Sorted by XGBoost score. Enter a payment ID in Explainability to inspect it."
    )
    table = view[
        ["id", "timestamp", "amount", "XGBoost", "Band", "is_fraud"]
    ].sort_values("XGBoost", ascending=False)
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "XGBoost": st.column_config.ProgressColumn(
                "Risk score", min_value=0, max_value=1, format="%.4f"
            ),
            "amount": st.column_config.NumberColumn("Amount", format="€%.2f"),
            "id": "Payment ID",
            "timestamp": "Time",
            "is_fraud": "Fraud label",
        },
    )
elif page == pages[1]:
    choices = {
        "Routine payment": (45.0, 160.0, 0, 0, 13, 0),
        "Repeat transfer": (267.26, 140.90, 0, 1, 16, 0),
        "Night transfer": (4261.93, 618.89, 0, 1, 1, 1),
    }
    key = st.segmented_control(
        "Scenario", list(choices), default="Night transfer", selection_mode="single"
    )
    if not key:
        st.stop()
    amount, prior, new, cross, hour, weekend = choices[key]
    a, b = st.columns([1, 1.12])
    with a.form(key):
        st.markdown("#### Payment details")
        amt = st.number_input(
            "Transfer amount (€)", 0.01, 100000.0, amount, key=key + "a"
        )
        avg = st.number_input(
            "Mean of previous payments (€)", 0.01, 100000.0, prior, key=key + "p"
        )
        h = st.slider("Hour of day", 0, 23, hour, key=key + "h")
        flags = [
            int(st.toggle(k, bool(v), key=key + k))
            for k, v in [
                ("First payment to recipient", new),
                ("Cross-border", cross),
                ("Weekend", weekend),
            ]
        ]
        st.form_submit_button("Analyse payment", type="primary", width="stretch")
    row = pd.DataFrame(
        [
            dict(
                amount=amt,
                prior=avg,
                new=flags[0],
                cross=flags[1],
                weekend=flags[2],
                hour=h,
            )
        ]
    )
    p = float(explain(model, row)[0][0])
    level = classify(p, t)
    with b.container(border=True):
        action = {
            "Low": "Approve",
            "Medium": "Verify identity",
            "High": "Manual review",
        }[level]
        st.markdown(f"### {p:.4f}  ·  {level} risk")
        st.progress(p)
        st.markdown("**Simulated decision**  →  " + action)
        st.caption(
            f"Last submitted inputs · €{amt:,.2f} at {h:02d}:00. Score is uncalibrated. Verify from {t / 2:.4f}, review from {t:.4f}."
        )
        local(row)
elif page == pages[2]:
    pid = st.text_input("Payment ID", d.loc[d.XGBoost.idxmax(), "id"])
    row = d[d.id == pid.upper().strip()]
    if row.empty:
        st.warning("Enter an exact ID from the unfiltered ledger.")
        st.stop()
    x = row.iloc[0]
    cards(
        {
            "Amount": f"€{x.amount:,.2f}",
            "Prior mean": f"€{x.prior:,.2f}",
            "Risk score": f"{x.XGBoost:.4f}",
            "Actual label": "Fraud" if x.is_fraud else "Legitimate",
        }
    )
    st.caption(
        f"{x.timestamp}   ·   {'Cross-border' if x.cross else 'Domestic'}   ·   {'First payment' if x.new else 'Known recipient'}"
    )
    a, b = st.columns(2)
    with a.container(border=True):
        local(row)
    with b.container(border=True):
        st.markdown("**Global importance** · mean absolute impact")
        bars(pd.Series(r["importance"]), False)
        st.caption(
            "4,096 sampled Q4 payments. Longer bars indicate a larger typical score change in log-odds, in either direction."
        )
    st.info(
        "Spend ratio compares this amount with past payments. The model can split credit between related inputs. A strong cross-border effect may reflect the simulation rules."
    )
else:
    st.caption(
        "Q4 holdout · each model uses its own validation F1 cutoff. AP summarizes the precision–recall curve."
    )
    table = (
        pd.DataFrame(res)
        .T[["threshold", "AP", "ROC", "Precision", "Recall", "F1", "FPR", "FNR"]]
        .astype(float)
    )
    st.dataframe(
        table.style.format("{:.5f}"),
        column_config={"ROC": "ROC AUC", "threshold": "Cutoff"},
    )
    a, b, c = st.columns([1, 1, 2])
    name = a.selectbox("Classifier", list(res), index=2)
    period = b.selectbox("Test window", ["All Q4", "October", "November", "December"])
    data = (
        d
        if period == "All Q4"
        else d[
            d.timestamp.dt.month
            == ["October", "November", "December"].index(period) + 10
        ]
    )
    cutoff = c.slider(
        "Alert cutoff",
        0.0,
        1.0,
        res[name]["threshold"],
        step=0.0001,
        format="%.6f",
        key=name,
    )
    s = stats(data.is_fraud, data[name], cutoff)
    cards(
        {
            "Precision": f"{s['Precision']:.2%}",
            "Recall": f"{s['Recall']:.2%}",
            "False alarms": f"{s['FP']:,}",
            "Missed fraud": f"{s['FN']:,}",
        }
    )
    a, b = st.columns(2)
    with a.container(border=True):
        st.markdown("**Confusion matrix** · " + name + " / " + period)
        st.table(
            pd.DataFrame(
                [[s["TN"], s["FP"]], [s["FN"], s["TP"]]],
                index=["Legitimate", "Fraud"],
                columns=["Pass", "Alert"],
            )
        )
    with b.container(border=True):
        st.markdown("**Review workload**")
        st.write(
            f"{s['TP'] + s['FP']:,} alerts from {len(data):,} payments. Lowering the threshold expands the queue and can catch additional fraud."
        )
        st.caption(
            f"F1 {s['F1']:.4f} · False positive rate {s['FPR']:.3%} · False negative rate {s['FNR']:.2%}. Undefined ratios display as zero."
        )
    a, b = st.columns(2)
    for col, pr in [(a, True), (b, False)]:
        with col.container(border=True):
            st.markdown("**Precision–recall**" if pr else "**ROC**")
            curves(data, res, pr)
    st.caption(
        "Curves show sampled points for the selected period. Dotted lines mark random baselines. Lab changes never update the deployed demo cutoff."
    )
