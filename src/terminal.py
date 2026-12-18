import base64
from html import escape
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

SECTORS = dict(zip(
    ["Basic Materials", "Communication Services", "Consumer Cyclical", "Consumer Defensive", "Energy",
     "Financial Services", "Healthcare", "Industrials", "Real Estate", "Technology", "Utilities"],
    ["Malzeme", "İletişim", "Döngüsel tüketim", "Temel tüketim", "Enerji", "Finans", "Sağlık", "Sanayi",
     "Gayrimenkul", "Teknoloji", "Kamu hizmetleri"]))
WATCH = ["AAPL", "MSFT", "AMZN", "GOOGL", "JPM", "WMT", "NVDA", "XOM", "JNJ", "KO", "PFE", "INTC"]
ICONS = [
    "M2 17l7-7 4 4 8-9M14 5h7v7",
    "M3 5h18L14 13v6l-4 2v-8z",
    "M3 7h5m4 0h9M3 17h10m4 0h4M8 4h4v6H8z M13 14h4v6h-4z",
    "M8 3h8M10 3v7L3 21h18L14 10V3M7 15h10",
]


def _asset_data(filename, mime):
    path = Path(__file__).with_name("assets") / filename
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _asset_uri(filename, mime):
    data = _asset_data(filename, mime)
    return f'url("{data}")' if data else "none"


def skin():
    css = Path(__file__).with_name("terminal.css").read_text(encoding="utf8")
    for i, path in enumerate(ICONS, 1):
        svg = (
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
            f"stroke='black' stroke-width='1.8'><path d='{path}'/></svg>"
        )
        css += (
            f'[data-testid=stSidebar] [role=radiogroup] > :nth-child({i}) label, '
            f'[data-testid=stSidebar] [role=radiogroup] > label:nth-child({i})'
            f'{{--icon:url("data:image/svg+xml,{quote(svg)}")}}'
        )
    photo = _asset_data("terminal-backdrop.webp", "image/webp")
    candles = _asset_data("candlesticks.svg", "image/svg+xml")
    layers = []
    if photo:
        layers.append(f'<img class="el-bg-photo" src="{photo}" alt="" />')
    if candles:
        layers.append(f'<img class="el-bg-candles" src="{candles}" alt="" />')
    layers.append('<div class="el-bg-vignette"></div>')
    st.markdown(
        f"<style>{css}</style><div class='el-bg-stage' aria-hidden='true'>{''.join(layers)}</div>",
        unsafe_allow_html=True,
    )


def brand():
    st.html(
        '<div class="el-brand"><span class="el-logo">▂▅▇</span><div>Equity<span>Lens</span></div></div>'
        '<div class="el-mini"><span><i class="el-live-dot"></i>ABD HİSSELERİ / ML</span><span>TERMİNAL</span></div>'
    )


def pane_head(title, code=""):
    right = f'<span class="el-pane-code">{escape(code)}</span>' if code else ""
    st.html(f'<div class="el-pane-head"><span class="el-pane-title">{escape(title)}</span>{right}</div>')


def number(x):
    return f"{x:,}".replace(",", ".")


def signed(x):
    if pd.isna(x):
        return "—"
    style = "el-up" if x > 0 else "el-down" if x < 0 else ""
    return f'<span class="{style}">{x:+.2f}%</span>'.replace(".", ",")


def tape(data, year, pred_df=None):
    rows = data[data.year == year].set_index("ticker")
    scores = {}
    if pred_df is not None and not pred_df.empty and year == 2018:
        scores = pred_df.set_index("ticker")["score"].to_dict()
    parts = [f"<b>{year+1} · PİYASA</b>"]
    for code in WATCH[:9]:
        if code in rows.index:
            ml_tag = f'<span class="el-tape-ml">ML {scores[code]:.2f}</span>' if code in scores else ""
            parts.append(f"<span><b>{code}</b> {signed(rows.at[code, 'next_year_return'])}{ml_tag}</span>")
    st.html('<div class="el-tape">' + "".join(parts) + "</div>")


def instrument(item):
    st.html(
        f'<div class="el-instrument"><strong>{escape(item.ticker)}</strong>'
        f'<div><small>Sektör</small>{SECTORS.get(item.Sector, "—")}</div>'
        f'<div><small>Mali yıl</small>{item.year}</div>'
        f'<div><small>{item.year+1} gerçekleşen</small>{signed(item.next_year_return)}</div>'
        f'<div><small>Gözlenen oran</small>{item.observed} / 29</div></div>'
    )


def _fmt(val, fmt):
    return format(val, fmt).replace(".", ",")


def pipeline_banner(predictions, cv):
    correct = predictions.prediction.eq(predictions.Class)
    def percent(value):
        return "%" + _fmt(100*value, ".2f")
    figures = [
        ("2019 doğruluğu", percent(correct.mean()), f"{number(int(correct.sum()))} / {number(len(correct))} doğru"),
        ("Dengeli doğruluk", percent(correct.groupby(predictions.Class).mean().mean()), "İki sınıf eşit ağırlıklı"),
    ]
    if cv is not None:
        figures.append(("Önceki yıllar", percent(cv.accuracy.mean()), "2016–2018 ortalaması"))
    cells = "".join(f"<div><small>{label}</small><strong>{value}</strong><span>{note}</span></div>"
                    for label,value,note in figures)
    st.html(f'<div class="el-pipeline">{cells}</div>')


def stock_forecast_spotlight(item, row, chance, threshold):
    ticker = escape(str(item.ticker))
    sector = escape(SECTORS.get(item.Sector,"—"))
    observed = int(item.observed)
    direction,verdict,color = "Tahmin üretilmiyor","Yıllık değişim",""
    visual = '<div class="el-spot-sub">Olasılık hesaplanamadı</div>'
    note = "Bu model için kalibrasyon yok."
    if not observed:
        note = "2018 mali verileri eksik."
    else:
        direction = "↗ Yükseliş" if row.prediction else "Yatay / düşüş"
        color = "el-up" if row.prediction else "el-down"
        verdict = "✓ Yön doğru" if row.prediction==item.Class else "✕ Yön yanlış"
        if chance is not None:
            up = round(100*chance,1)
            visual = (
                f'<div class="el-prob-values"><strong>%{_fmt(up,".1f")}</strong>'
                f'<span>Yatay / düşüş &nbsp; %{_fmt(100-up,".1f")}</span></div>'
                f'<div class="el-prob-meter"><i style="width:{up:.1f}%"></i></div>'
            )
            note = "Olasılık, fiyatın artma ihtimalini gösterir. Artışın büyüklüğünü tahmin etmez."
            if (chance>.5)!=bool(row.prediction):
                note = f'Model yalnızca %{_fmt(100*threshold,".2f")} üzerindeki olasılıklarda yükseliş tahmin eder.'
            note += " Kalibrasyon 2019’da olasılık hatasını azaltmadı."
    st.html(
        f'<section class="el-spotlight">'
        f'<header><b>{ticker}</b><span>{sector}</span><small>2018 bilançosu · {observed}/29 temel oran</small></header>'
        f'<div class="el-forecast-row">'
        f'<div><small>2019 yön tahmini</small><div class="el-spot-val {color}">{direction}</div></div>'
        f'<div class="el-conviction-inline"><small>Yükseliş olasılığı <em>Deneysel</em></small>{visual}</div>'
        f'<div><small>2019 gerçekleşen değişim</small><div class="el-spot-val">{signed(item.next_year_return)}</div>'
        f'<div class="el-verdict">{verdict}</div></div></div>'
        f'<footer>{note}</footer></section>'
    )


def threshold_summary(pred_df, threshold):
    base_rate = 100.0 * pred_df["Class"].mean()
    base_med = float(pred_df["next_year_return"].median())
    sel = pred_df[pred_df["score"] >= threshold]
    if sel.empty:
        st.info("Seçilen eşik üzerinde hisse kalmadı.")
        return
    win = 100.0 * sel["Class"].mean()
    med = float(sel["next_year_return"].median())
    share = 100.0 * len(sel) / len(pred_df)
    st.html(
        f'<div class="el-stats">'
        f'<div><small>Eşik ≥ {_fmt(threshold, ".2f")} · Seçilen Havuz</small>'
        f'<strong>{number(len(sel))} <span style="font-size:13px;color:var(--dim)">/ {number(len(pred_df))} (%{_fmt(share, ".1f")})</span></strong></div>'
        f'<div><small>2019 Yükselen Oranı</small>'
        f'<strong class="el-up">%{_fmt(win, ".1f")}</strong>'
        f'<div class="el-ml-sub">Piyasa geneli %{_fmt(base_rate, ".1f")} ({_fmt(win - base_rate, "+.1f")} p)</div></div>'
        f'<div><small>2019 Medyan Getiri</small>'
        f'<strong>{signed(med)}</strong>'
        f'<div class="el-ml-sub">Piyasa medyanı {_fmt(base_med, "+.1f")}%</div></div>'
        f'<div><small>Model Ayrıştırma Katkısı</small>'
        f'<strong class="{"el-up" if win >= base_rate else "el-down"}">{_fmt(win - base_rate, "+.1f")} p</strong>'
        f'<div class="el-ml-sub">Seçici skor filtresi etkisi</div></div>'
        f'</div>'
    )


def ml_signal_table(pred_df, mode, threshold=0.50):
    if mode == "Eşik Üstü Güçlüler":
        pool = pred_df[pred_df["score"] >= threshold]
        view = (pool if not pool.empty else pred_df).nlargest(12, "score")
    elif mode == "En Düşük Skor":
        view = pred_df.nsmallest(12, "score")
    else:
        view = pred_df.set_index("ticker").reindex(WATCH).dropna(subset=["score"]).reset_index()
        view = view.sort_values("score", ascending=False)
    body = ""
    for _, row in view.iterrows():
        is_pos = int(row["prediction"]) == 1
        badge = (
            '<span class="el-badge el-badge-pos">POZİTİF</span>'
            if is_pos
            else '<span class="el-badge el-badge-neg">YATAY / DÜŞÜŞ</span>'
        )
        score = float(row["score"])
        bar_w = max(4, min(100, int(round(score * 100))))
        bar_col = "#26a69a" if is_pos else "#ff5b69"
        hit = int(row["prediction"]) == int(row["Class"])
        hit_html = '<span class="el-hit">✓</span>' if hit else '<span class="el-miss">✗</span>'
        ret_ref = float(row["return_prediction"])
        body += (
            f'<tr><td class="el-sym">{escape(str(row["ticker"]))}</td>'
            f'<td class="el-sector">{SECTORS.get(row["Sector"], "—")}</td>'
            f'<td style="text-align:center">{badge}</td>'
            f'<td><div class="el-scorecell"><span>{score:.3f}</span>'
            f'<span class="el-scorebar"><i style="width:{bar_w}%;background:{bar_col}"></i></span></div></td>'
            f'<td>{signed(ret_ref)}</td>'
            f'<td>{signed(row["next_year_return"])}</td>'
            f'<td style="text-align:center">{hit_html}</td></tr>'
        )
    grid(
        "<th>Kod</th><th>Sektör</th><th style='text-align:center'>ML Yönü</th>"
        "<th>Ham Skor</th><th>Medyan Ref.</th><th>2019 Gerçek</th><th style='text-align:center'>İsabet</th>",
        body,
    )


def ml_conviction_panel(ticker, pred_val, score_val, threshold=.5):
    pct = max(2.0, min(98.0, float(score_val) * 100.0))
    stance = "YÜKSELİŞ" if pred_val else "YATAY / DÜŞÜŞ"
    cls = "el-up" if pred_val else "el-down"
    st.html(
        f'<div class="el-conviction">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;font:600 11px var(--mono)">'
        f'<span style="color:var(--cyan)">HAM MODEL SKORU · {escape(ticker)}</span>'
        f'<span class="{cls}">{stance} ({score_val:.3f})</span></div>'
        f'<div class="el-conviction-bar"><i style="position:absolute;left:{threshold*100}%;height:100%;border-left:2px solid white"></i><div class="el-conviction-pin" style="left:{pct:.1f}%"></div></div>'
        f'<div style="display:flex;justify-content:space-between;font:500 10px var(--mono);color:var(--dim)">'
        f'<span>0 · Yatay / düşüş</span><span>Karar eşiği {_fmt(threshold, ".2f")} · Skor olasılık değildir</span><span>1 · Yükseliş</span></div>'
        f'</div>'
    )


def breadth(rows):
    r = rows.next_year_return
    up, flat, down = int((r > 0).sum()), int((r == 0).sum()), int((r < 0).sum())
    share = f"{100 * up / len(rows):.2f}".replace(".", ",")
    st.html(
        f'<div class="el-stats">'
        f'<div><small>Yükselenlerin payı · {number(len(rows))} hisse</small>'
        f'<strong>{share}%</strong>'
        f'<div class="el-breadth"><i style="flex:{up}"></i><i style="flex:{flat}"></i><i style="flex:{down}"></i></div></div>'
        f'<div><small>Yükselen</small><strong class="el-up">↑ {number(up)}</strong></div>'
        f'<div><small>Düşen · {flat} yatay</small><strong class="el-down">↓ {number(down)}</strong></div>'
        f'<div><small>Medyan değişim</small><strong>{signed(r.median())}</strong></div></div>'
    )


def grid(headers, body):
    st.html(
        '<div class="el-scroll"><table class="el-grid"><thead><tr>'
        + headers
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def heatmap(data, year):
    med = data.groupby(["Sector", "year"]).next_year_return.median().unstack()
    med = med.sort_values(year, ascending=False)
    headers = "<th>Sektör</th>" + "".join(
        f'<th class="{"chosen" if y == year else ""}">{y+1}</th>' for y in med.columns
    )
    body = ""
    for name, values in med.iterrows():
        body += f"<tr><td>{SECTORS.get(name, '—')}</td>"
        for x in values:
            if pd.isna(x):
                body += "<td>—</td>"
                continue
            color = "8,153,129" if x > 0 else "242,54,69" if x < 0 else "40,56,78"
            intensity = min(0.84, 0.16 + abs(x) / 50)
            change = f"{x:+.1f}".replace(".", ",")
            body += f'<td class="signal" style="background:rgba({color},{intensity})">{change}%</td>'
        body += "</tr>"
    grid(headers, body)


def leaders(rows, mode):
    if mode == "Yükselenler":
        top = rows[rows.Class == 1].nlargest(10, "next_year_return")
    elif mode == "Düşenler":
        top = rows[rows.next_year_return < 0].nsmallest(10, "next_year_return")
    else:
        top = rows.set_index("ticker").reindex(WATCH).dropna(subset=["year"]).head(10).reset_index()
    body = ""
    for _, row in top.iterrows():
        body += (
            f'<tr><td class="el-sym">{escape(row.ticker)}</td>'
            f'<td class="el-sector">{SECTORS.get(row.Sector, "—")}</td>'
            f'<td>{signed(row.next_year_return)}</td></tr>'
        )
    grid("<th>Kod</th><th>Sektör</th><th>Değişim</th>", body)


def overview(data, target, pred_df=None):
    year = target - 1
    rows = data[data.year == year]
    tape(data, year, pred_df=pred_df)
    breadth(rows)
    left, right = st.columns([1.55, 1])
    with left.container(border=True):
        pane_head("Sektör Isı Haritası · Medyan Getiri (%)", f"FİYAT YILI {target}")
        heatmap(data, year)
    with right.container(border=True):
        pane_head(f"Hisse Hareketleri / {target}", "PİYASA AKIŞI")
        mode = (
            st.segmented_control(
                "Hisse listesi",
                ["Seçili", "Yükselenler", "Düşenler"],
                default="Seçili",
                label_visibility="collapsed",
            )
            or "Seçili"
        )
        leaders(rows, mode)
