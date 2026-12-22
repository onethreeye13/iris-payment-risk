import plotly.graph_objects as go
import streamlit as st
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve

CORAL = "#cc453f"
TEAL = "#15786f"
PINK = "#a63762"


def draw(fig, height=240):
    fig.update_layout(
        height=height,
        margin=dict(t=12, b=10, l=5, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#594c49", size=12),
        legend=dict(orientation="h", y=1.18),
        hovermode="closest",
    )
    fig.update_xaxes(automargin=True, showgrid=False, zeroline=False)
    fig.update_yaxes(automargin=True, gridcolor="#eee5dc", zeroline=False)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def trend(d):
    s = d.groupby(d.timestamp.dt.date).is_fraud.agg(["mean", "size", "sum"])
    f = go.Figure(
        go.Scatter(
            x=s.index,
            y=s["mean"],
            customdata=s[["size", "sum"]],
            hovertemplate="%{x}<br>%{y:.2%} fraud<br>%{customdata[1]} of %{customdata[0]}<extra></extra>",
            line=dict(color=CORAL, width=2),
            fill="tozeroy",
            fillcolor="rgba(253,118,76,.14)",
        )
    )
    draw(f.update_yaxes(tickformat=".1%"))


def amounts(d):
    counts, b = np.histogram(
        d.amount, bins=[0, 50, 100, 500, 1000, 5000, 10000, 100001]
    )
    f = go.Figure(
        go.Bar(
            x=["<50", "50–99", "100–499", "500–999", "1–5k", "5–10k", "10k+"],
            y=counts,
            marker_color=["#ffbf86","#ffa371","#ff8867","#f26855","#de5353","#bf4254","#9b3354"],
        )
    )
    draw(f.update_xaxes(type="category", tickangle=-30))


def bars(s, local=True):
    s = s.loc[s.abs().sort_values().index]
    f = go.Figure(
        go.Bar(
            y=s.index,
            x=s.values,
            orientation="h",
            marker_color=[CORAL if a > 0 else TEAL for a in s] if local else CORAL,
            text=[f"{i:+.2f}" if local else f"{i:.2f}" for i in s],
            textposition="outside",
            cliponaxis=False,
        )
    )
    r = max(s.abs().max(), 0.1)
    draw(f.update_xaxes(range=[min(0, s.min()) - 0.19 * r, s.max() + 0.21 * r]), 290)


def curves(d, names, pr):
    y = d.is_fraud
    f = go.Figure()
    for name, color in zip(names, [CORAL, TEAL, PINK]):
        if pr:
            b, a, _ = precision_recall_curve(y, d[name])
        else:
            a, b, _ = roc_curve(y, d[name])
        idx = np.unique(
            np.r_[
                np.arange(min(250, len(a))), np.linspace(0, len(a) - 1, 1400, dtype=int)
            ]
        )
        f.add_scatter(x=a[idx], y=b[idx], name=name, line_color=color, mode="lines")
    if pr:
        f.add_hline(y=y.mean(), line_dash="dot")
    else:
        f.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dot")
    f.update_xaxes(title="Recall" if pr else "False positive rate", range=[0, 1])
    f.update_yaxes(title="Precision" if pr else "Recall", range=[0, 1.03])
    draw(f, 320)
