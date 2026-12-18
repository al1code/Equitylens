"""Grafikler için ortak biçim. İnternet gerektirmeyen alternatif çizim."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn import metrics as sk_metrics
from sklearn.calibration import calibration_curve
from src.features import PCT

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    go = None
    make_subplots = None

GREEN = "#26a69a"
BLUE = "#38bdf8"
ACCENT = "#2962ff"
LOSS = "#f23645"
CYAN = "#38bdf8"
GRID = "rgba(56,189,248,0.10)"
ZERO = "#3a4f6b"

INDICATORS = {
    "returnOnAssets": "Kaynak ROA", "Profit Margin": "Net kâr marjı",
    "Gross Margin": "Brüt kâr marjı", "EBIT Margin": "FVÖK marjı",
    "PE ratio": "F/K", "PB ratio": "PD/DD", "Enterprise Value over EBITDA": "FD/FAVÖK",
    "Price to Sales Ratio": "Fiyat / Satış", "Earnings Yield": "Kazanç verimi",
    "Debt to Equity": "Borç / Öz kaynak", "Debt to Assets": "Borç / Varlıklar",
    "Interest Coverage": "Faiz karşılama", "Net Debt to EBITDA": "Net borç / FAVÖK",
    "currentRatio": "Cari oran", "quickRatio": "Asit test oranı", "cashRatio": "Nakit oranı",
    "Revenue Growth": "Hasılat büyümesi", "Asset Growth": "Varlık büyümesi",
    "EPS Growth": "Hisse başına kâr büyümesi", "Operating Income Growth": "Faaliyet kârı büyümesi",
    "assetTurnover": "Aktif devir hızı", "inventoryTurnover": "Stok devir hızı",
    "Receivables Turnover": "Alacak devir hızı", "Free Cash Flow Yield": "Serbest nakit akışı verimi",
    "Free Cash Flow margin": "Serbest nakit akışı marjı",
    "Operating Cash Flow per Share": "Hisse başına faaliyet nakit akışı",
    "Capex to Revenue": "Yatırım harcamaları / Hasılat",
    "Sector": "Sektör",
}


def indicator(name):
    return INDICATORS.get(name, name)


def value(name, number):
    if pd.isna(number):
        return "—"
    if name in PCT:
        return f"%{100*number:.2f}".replace(".", ",")
    return f"{number:,.2f}".translate(str.maketrans(".,", ",."))


def _style_figure(fig, height=285, right_axis=True, showlegend=False):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=10, t=14, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6,10,18,0.48)",
        font=dict(family="Cascadia Mono, Consolas, monospace", color="#a3b7ce", size=11),
        template="plotly_dark",
        showlegend=showlegend,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0a1220", font_color="#e8eff8", bordercolor="#2962ff"),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(56,189,248,0.07)",
        zeroline=False,
        linecolor="rgba(56,189,248,0.18)",
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="#38bdf8",
        spikethickness=1,
        spikedash="dot",
    )
    fig.update_yaxes(
        side="right" if right_axis else "left",
        gridcolor=GRID,
        zeroline=True,
        zerolinecolor=ZERO,
        zerolinewidth=1,
        linecolor="rgba(56,189,248,0.18)",
    )
    return fig


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _render(fig):
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False, "displayModeBar": False})


def chart(data, x, y, kind="bar", color=GREEN, height=285, ref_line=None, ref_label=None):
    frame = data[[x, y]].copy()
    if kind != "line":
        frame = frame.dropna()
    if frame[y].notna().sum() == 0:
        st.info("Bu gösterge için gözlem yok.")
        return
    if go is not None:
        fig = go.Figure()
        if kind == "line":
            fig.add_trace(go.Scatter(
                x=frame[x].tolist(),
                y=frame[y].tolist(),
                mode="lines+markers",
                connectgaps=False,
                line=dict(color=color, width=2.3),
                marker=dict(size=7, color=color, line=dict(color="#060a12", width=1.4)),
                fill="tozeroy",
                fillcolor=_rgba(color, 0.12),
                name=y,
            ))
        else:
            colors = [LOSS if v < 0 else color for v in frame[y]]
            fig.add_trace(go.Bar(
                x=frame[x].tolist(),
                y=frame[y].tolist(),
                marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.08)", width=0.6)),
                width=0.52,
                name=y,
            ))
        if ref_line is not None and pd.notna(ref_line):
            fig.add_hline(
                y=float(ref_line),
                line_dash="dot",
                line_color=BLUE,
                line_width=1.4,
                annotation_text=ref_label or "",
                annotation_position="top left",
                annotation_font=dict(color=BLUE, size=10),
            )
        fig.update_xaxes(type="category", title=None)
        fig.update_yaxes(title=None)
        _style_figure(fig, height=height, right_axis=True)
        _render(fig)
    else:
        import altair as alt
        base = alt.Chart(frame).encode(
            x=alt.X(x + ":N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(y + ":Q", title=None),
            tooltip=[x, y],
        )
        if kind == "line":
            frame["segment"] = frame[y].isna().cumsum()
            plot = base.mark_line(color=color, point=True).encode(detail="segment:N")
        else:
            plot = base.mark_bar(color=color, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        st.altair_chart(plot.properties(height=height - 45), width="stretch")


def ml_lift_chart(pred_df, height=275):
    """Score-decile realized win-rate chart proving ML ranking separation."""
    if pred_df.empty:
        st.info("Tahmin verisi bulunamadı.")
        return
    df = pred_df[["score", "Class", "next_year_return"]].dropna().copy()
    df["decile"] = pd.qcut(df["score"].rank(method="first"), 10, labels=[f"D{i}" for i in range(1, 11)])
    summary = df.groupby("decile", observed=True).agg(
        win_rate=("Class", lambda s: 100.0 * s.mean()),
        med_ret=("next_year_return", "median"),
        mean_score=("score", "mean"),
        n=("Class", "size"),
    ).reset_index()
    base_rate = 100.0 * df["Class"].mean()
    if go is not None:
        colors = [
            LOSS if w < base_rate - 4 else (ACCENT if w < base_rate + 4 else GREEN)
            for w in summary["win_rate"]
        ]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=summary["decile"].astype(str).tolist(),
            y=summary["win_rate"].round(2).tolist(),
            marker=dict(color=colors, opacity=0.90),
            width=0.58,
            customdata=np.stack([summary["mean_score"], summary["med_ret"], summary["n"]], axis=-1),
            hovertemplate="Dilim %{x}<br>Yükseliş oranı: %{y:.1f}%<br>Ort. ML skor: %{customdata[0]:.3f}<br>Medyan getiri: %{customdata[1]:+.1f}%<br>Hisse: %{customdata[2]}<extra></extra>",
        ))
        fig.add_hline(
            y=base_rate,
            line_dash="dot",
            line_color=BLUE,
            line_width=1.4,
            annotation_text=f"Piyasa ort. %{base_rate:.1f}",
            annotation_position="top left",
            annotation_font=dict(color=BLUE, size=10),
        )
        fig.update_xaxes(type="category", title=None)
        fig.update_yaxes(range=[0, 100], ticksuffix="%")
        _style_figure(fig, height=height, right_axis=True)
        _render(fig)
    else:
        chart(summary.assign(Dilim=summary["decile"].astype(str), Oran=summary["win_rate"]), "Dilim", "Oran", height=height)


def importance_chart(imp_df, top_n=10, height=275):
    """Horizontal feature-driver bar chart from permutation importance."""
    if imp_df.empty:
        st.info("Önem verisi bulunamadı.")
        return
    top = imp_df.head(top_n).copy().iloc[::-1]
    top["label"] = top["indicator"].map(indicator)
    if go is not None:
        fig = go.Figure()
        colors = [ACCENT if i == len(top) - 1 else CYAN if v > 0 else LOSS for i, v in enumerate(top["mean"])]
        fig.add_trace(go.Bar(
            x=(100.0 * top["mean"]).round(3).tolist(),
            y=top["label"].tolist(),
            orientation="h",
            marker=dict(color=colors, opacity=0.90),
            error_x=dict(type="data", array=(100.0 * top["std"]).tolist(), color="#6c84a1", thickness=1.1, width=3),
            hovertemplate="%{y}<br>Dengeli doğruluk kaybı: %{x:.3f} puan<extra></extra>",
        ))
        _style_figure(fig, height=height, right_axis=False)
        fig.update_layout(hovermode="y unified", margin=dict(l=10, r=12, t=10, b=8))
        fig.update_xaxes(ticksuffix=" p", zeroline=True, zerolinecolor=ZERO)
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
        _render(fig)
    else:
        chart(top, "label", "mean", height=height)


def return_candlestick_chart(data, height=270):
    """TradingView candlestick representation of annual market return regimes (0% -> median, P25..P75 wick)."""
    q = data.groupby("year")["next_year_return"].quantile([0.25, 0.50, 0.75]).unstack().reset_index()
    q["Hedef"] = (q["year"] + 1).astype(str)
    if go is not None:
        fig = go.Figure(data=[go.Candlestick(
            x=q["Hedef"].tolist(),
            open=[0.0] * len(q),
            high=q[0.75].round(2).tolist(),
            low=q[0.25].round(2).tolist(),
            close=q[0.50].round(2).tolist(),
            increasing=dict(line=dict(color=GREEN, width=1.8), fillcolor="rgba(38,166,154,0.50)"),
            decreasing=dict(line=dict(color=LOSS, width=1.8), fillcolor="rgba(242,54,69,0.50)"),
            name="Getiri rejimi",
        )])
        fig.update_xaxes(type="category", rangeslider_visible=False)
        fig.update_yaxes(ticksuffix="%")
        _style_figure(fig, height=height, right_axis=True)
        fig.update_layout(hovermode="x")
        _render(fig)
    else:
        chart(q.rename(columns={0.50: "Medyan (%)"}), "Hedef", "Medyan (%)", height=height)


def cv_comparison_chart(scores_df, height=295):
    """Interactive grouped bar chart for chronological CV model comparison."""
    if go is None:
        summary = scores_df.pivot(index="name", columns="mode", values="mean")
        st.bar_chart(summary, stack=False, y_label="Dengeli doğruluk")
        return
    order = scores_df.groupby("name")["mean"].max().sort_values(ascending=False).index.tolist()
    fig = go.Figure()
    for mode, label, col in [("baseline", "Başlangıç", "#38bdf8"), ("optimized", "Optimize", "#2962ff")]:
        sub = scores_df[scores_df["mode"] == mode].set_index("name").reindex(order)
        valid = sub["mean"].notna()
        fig.add_trace(go.Bar(
            name=label,
            x=[n for n, ok in zip(order, valid) if ok],
            y=(100.0 * sub.loc[valid, "mean"]).round(2).tolist(),
            marker=dict(color=col, opacity=0.90),
            hovertemplate="%{x} (" + label + ")<br>Ort. dengeli doğruluk: %{y:.2f}%<extra></extra>",
        ))
    fig.add_hline(y=50.0, line_dash="dot", line_color="#6c84a1", line_width=1.2)
    fig.update_xaxes(type="category", title=None)
    fig.update_yaxes(range=[45, 62], ticksuffix="%")
    _style_figure(fig, height=height, right_axis=True, showlegend=True)
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10.5)),
    )
    _render(fig)


def interactive_curves_charts(pred_df, meta, height=300):
    """Interactive 3-panel ROC, Precision-Recall, and Calibration curves replacing curves.png."""
    if go is None:
        return False
    y = pred_df["Class"].to_numpy()
    s = pred_df["score"].to_numpy()
    fpr, tpr, _ = sk_metrics.roc_curve(y, s)
    prec, rec, _ = sk_metrics.precision_recall_curve(y, s)
    auc_val = meta["classification"]["test"]["roc_auc"]
    ap_val = meta["classification"]["test"]["average_precision"]

    c1, c2, c3 = st.columns(3)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=BLUE, width=2.2),
                                 fill="tozeroy", fillcolor=_rgba(BLUE, 0.12), name=f"ROC (AUC {auc_val:.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#6c84a1", dash="dash", width=1.2),
                                 hoverinfo="skip", name="Rastgele"))
        _style_figure(fig, height=height, right_axis=False)
        fig.update_layout(title=dict(text=f"ROC · AUC {auc_val:.3f}", font=dict(size=12, color="#e8eff8"), x=0.02),
                          margin=dict(l=38, r=10, t=34, b=28))
        fig.update_xaxes(title="Yanlış pozitif oranı", range=[0, 1])
        fig.update_yaxes(title="Duyarlılık", range=[0, 1.02])
        _render(fig)

    with c2:
        base_pos = float(y.mean())
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", line=dict(color=ACCENT, width=2.2),
                                 fill="tozeroy", fillcolor=_rgba(ACCENT, 0.14), name=f"PR (AP {ap_val:.3f})"))
        fig.add_hline(y=base_pos, line_dash="dash", line_color="#6c84a1", line_width=1.2)
        _style_figure(fig, height=height, right_axis=False)
        fig.update_layout(title=dict(text=f"Kesinlik – Duyarlılık · AP {ap_val:.3f}", font=dict(size=12, color="#e8eff8"), x=0.02),
                          margin=dict(l=38, r=10, t=34, b=28))
        fig.update_xaxes(title="Duyarlılık", range=[0, 1])
        fig.update_yaxes(title="Kesinlik", range=[0, 1.02])
        _render(fig)

    with c3:
        fig = go.Figure()
        if meta["classification"]["score_type"] == "raw_probability":
            true_p, prob_p = calibration_curve(y, s, n_bins=10, strategy="quantile")
            fig.add_trace(go.Scatter(x=prob_p, y=true_p, mode="lines+markers",
                                     line=dict(color=GREEN, width=2.2),
                                     marker=dict(size=7, color=GREEN, line=dict(color="#060a12", width=1.2)),
                                     name="Kalibrasyon"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                     line=dict(color="#6c84a1", dash="dash", width=1.2), hoverinfo="skip"))
            fig.update_xaxes(title="Ham skor", range=[0, 1])
            fig.update_yaxes(title="Gerçek pozitif oranı", range=[0, 1.02])
            title_txt = "Kalibrasyon (10 dilim)"
        else:
            fig.add_trace(go.Histogram(x=s, nbinsx=40, marker_color=GREEN))
            title_txt = "Karar skoru dağılımı"
        _style_figure(fig, height=height, right_axis=False)
        fig.update_layout(title=dict(text=title_txt, font=dict(size=12, color="#e8eff8"), x=0.02),
                          margin=dict(l=38, r=10, t=34, b=28))
        _render(fig)
    return True


def _symlog(arr):
    a = np.asarray(arr, dtype=float)
    return np.sign(a) * np.log10(1.0 + np.abs(a))


def interactive_residuals_charts(pred_df, height=315):
    """Interactive 2-panel symlog regression diagnostics replacing residuals.png."""
    if go is None:
        return False
    y = pred_df["next_year_return"].to_numpy()
    p = pred_df["return_prediction"].to_numpy()
    err = y - p
    tickers = pred_df["ticker"].astype(str).tolist()
    ticks = [-100, -50, -10, 0, 10, 50, 200, 1000]
    tick_pos = _symlog(ticks).tolist()
    tick_lbl = [f"{t}%" for t in ticks]

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(
            x=_symlog(y), y=_symlog(p), mode="markers",
            marker=dict(size=4.5, color=BLUE, opacity=0.42),
            customdata=np.stack([tickers, np.round(y, 2), np.round(p, 2)], axis=-1),
            hovertemplate="%{customdata[0]}<br>Gerçek: %{customdata[1]}%<br>Tahmin: %{customdata[2]}%<extra></extra>",
        ))
        lo, hi = float(min(_symlog(y).min(), _symlog(p).min())), float(max(_symlog(y).max(), _symlog(p).max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                 line=dict(color="#6c84a1", dash="dash", width=1.2), hoverinfo="skip"))
        _style_figure(fig, height=height, right_axis=False)
        fig.update_layout(title=dict(text="Gerçek vs Tahmin (Simetrik Log)", font=dict(size=12, color="#e8eff8"), x=0.02),
                          hovermode="closest", margin=dict(l=48, r=12, t=34, b=34))
        fig.update_xaxes(title="Gerçek (%)", tickvals=tick_pos, ticktext=tick_lbl)
        fig.update_yaxes(title="Tahmin (%)", tickvals=tick_pos, ticktext=tick_lbl)
        _render(fig)

    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(
            x=p, y=_symlog(err), mode="markers",
            marker=dict(size=4.5, color=GREEN, opacity=0.42),
            customdata=np.stack([tickers, np.round(p, 2), np.round(err, 2)], axis=-1),
            hovertemplate="%{customdata[0]}<br>Tahmin: %{customdata[1]}%<br>Artık: %{customdata[2]} puan<extra></extra>",
        ))
        fig.add_hline(y=0.0, line_dash="dash", line_color="#6c84a1", line_width=1.2)
        _style_figure(fig, height=height, right_axis=False)
        fig.update_layout(title=dict(text="Tahmin vs Artık (Simetrik Log)", font=dict(size=12, color="#e8eff8"), x=0.02),
                          hovermode="closest", margin=dict(l=48, r=12, t=34, b=34))
        fig.update_xaxes(title="Tahmin (%)", ticksuffix="%")
        fig.update_yaxes(title="Artık (yüzde puan)", tickvals=tick_pos, ticktext=tick_lbl)
        _render(fig)
    return True


def interactive_histograms(dev_df, height=285):
    """Interactive 1%-99% feature histograms replacing histograms.png."""
    if go is None:
        return False
    cols = st.columns(2)
    for col_ui, field, color in zip(cols, ["ROE", "Revenue Growth"], [BLUE, GREEN]):
        s = (100.0 * dev_df[field].dropna())
        lo, hi = s.quantile([0.01, 0.99])
        clipped = s[s.between(lo, hi)]
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=clipped, nbinsx=45, marker=dict(color=color, opacity=0.84,
                                   line=dict(color="#060a12", width=0.5))))
        _style_figure(fig, height=height, right_axis=False)
        fig.update_layout(title=dict(text=f"{indicator(field)} (%) · Merkez %98", font=dict(size=12, color="#e8eff8"), x=0.02),
                          margin=dict(l=42, r=12, t=34, b=30))
        fig.update_xaxes(ticksuffix="%")
        fig.update_yaxes(title="Kayıt")
        with col_ui:
            _render(fig)
    return True


def interactive_boxes(dev_df, height=285):
    """Interactive annual boxplots (without outlier dots) replacing boxes.png."""
    if go is None:
        return False
    cols = st.columns(2)
    years = sorted(dev_df["year"].unique())
    for col_ui, field, color in zip(cols, ["ROE", "Profit Margin"], [BLUE, GREEN]):
        fig = go.Figure()
        for y in years:
            vals = (100.0 * dev_df.loc[dev_df["year"] == y, field].dropna())
            fig.add_trace(go.Box(y=vals, name=str(y), boxpoints=False,
                                 line=dict(color=color, width=1.6),
                                 fillcolor=_rgba(color, 0.22)))
        _style_figure(fig, height=height, right_axis=False)
        fig.update_layout(title=dict(text=f"{indicator(field)} (%) · Çeyrekler ve Medyan", font=dict(size=12, color="#e8eff8"), x=0.02),
                          margin=dict(l=42, r=12, t=34, b=28))
        fig.update_yaxes(ticksuffix="%")
        with col_ui:
            _render(fig)
    return True


def interactive_correlation(corr_df, height=400):
    """Interactive Spearman correlation heatmap replacing correlation.png."""
    if go is None:
        return False
    names = ["ROE", "ROIC", "returnOnAssets", "Profit Margin", "Debt to Assets", "currentRatio", "quickRatio", "Class"]
    avail = [n for n in names if n in corr_df.index and n in corr_df.columns]
    if not avail:
        return False
    sub = corr_df.loc[avail, avail]
    labels = [indicator(n) if n != "Class" else "Hedef (Class)" for n in avail]
    z = sub.to_numpy()
    text = [[f"{v:.2f}" for v in row] for row in z]
    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=labels,
        y=labels,
        zmin=-1, zmax=1,
        colorscale=[[0.0, "#f23645"], [0.5, "#101b2e"], [1.0, "#26a69a"]],
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=11, color="#e8eff8"),
        hovertemplate="%{y} ↔ %{x}<br>Spearman ρ = %{z:.3f}<extra></extra>",
        colorbar=dict(thickness=12, tickfont=dict(size=10, color="#9ab0c9")),
    ))
    _style_figure(fig, height=height, right_axis=False)
    fig.update_layout(
        title=dict(text="Spearman Sıra Korelasyonu", font=dict(size=12, color="#e8eff8"), x=0.01),
        hovermode="closest",
        margin=dict(l=120, r=20, t=36, b=80),
    )
    fig.update_xaxes(showgrid=False, showspikes=False, tickangle=-25)
    fig.update_yaxes(showgrid=False, showspikes=False, autorange="reversed")
    _render(fig)
    return True
