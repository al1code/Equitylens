"""Tarihsel piyasa özetinde ve ML tahmin terminalinde ortak arayüz bileşenleri."""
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


def pipeline_banner(total_test, model_meta):
    m = model_meta["test"]
    st.html(
        f'<div class="el-pipeline">'
        f'<div><small>1 · Eğitim (2014–2017)</small>'
        f'<strong>Geçmiş Bilançolar</strong>'
        f'<span>Model yalnızca geçmiş yıllarla eğitildi.</span></div>'
        f'<div><small>2 · Test Havuzu (2018)</small>'
        f'<strong>{number(total_test)} Hisse</strong>'
        f'<span>Seçilen hissenin 2018 mali verileri kullanılır.</span></div>'
        f'<div><small>3 · Tahmin (2019)</small>'
        f'<strong>{escape(model_meta["name"])} · %{_fmt(100*m["balanced_accuracy"], ".1f")} Başarı</strong>'
        f'<span>2019 fiyat yönü ve model güven skoru.</span></div>'
        f'</div>'
    )


def _confidence_tier(score):
    dist = abs(float(score) - 0.50)
    if dist >= 0.12:
        return "Yüksek güven", "el-up" if score >= 0.50 else "el-down"
    if dist >= 0.05:
        return "Orta güven", ""
    return "Sınırda (düşük güven)", ""


def stock_forecast_spotlight(item, pred_df):
    ticker = str(item.ticker)
    sector = SECTORS.get(item.Sector, "—")
    obs = int(item.observed)
    obs_note = (
        f"{obs}/29 mali gösterge mevcut"
        if obs >= 24
        else (f"Kısmi veri: {obs}/29 gösterge (eksikler medyanla dolar)" if obs > 0 else "Mali veri yok (0/29)")
    )
    if obs == 0 or pred_df.empty:
        st.html(
            f'<div class="el-spotlight">'
            f'<div><small>Seçili Hisse · 2018 Bilançosu</small>'
            f'<div class="el-spot-ticker">{escape(ticker)}</div>'
            f'<div class="el-spot-sub">{sector} · {obs_note}</div></div>'
            f'<div><small>2019 Tahmini ve Model Güveni</small>'
            f'<div class="el-spot-val">Tahmin üretilmiyor</div>'
            f'<div class="el-spot-sub">2018 mali verileri boş olduğu için güvenilir tahmin yapılmaz.</div></div>'
            f'<div><small>2019 Gerçekleşen</small>'
            f'<div class="el-spot-val">{signed(item.next_year_return)}</div>'
            f'<div class="el-spot-sub">Tarihsel fiyat değişimi</div></div>'
            f'</div>'
        )
        return

    scored = pred_df[["ticker", "score", "prediction", "Class", "next_year_return"]].copy()
    scored["decile"] = pd.qcut(scored["score"].rank(method="first"), 10, labels=list(range(1, 11)))
    match = scored[scored["ticker"] == ticker]
    if match.empty:
        return
    prow = match.iloc[0]
    score = float(prow["score"])
    pred_pos = int(prow["prediction"]) == 1
    actual_pos = int(prow["Class"]) == 1
    dec = int(prow["decile"])
    dec_df = scored[scored["decile"] == dec]
    dec_win = 100.0 * dec_df["Class"].mean()
    hit = pred_pos == actual_pos

    badge = (
        '<span class="el-badge el-badge-pos">YÜKSELİŞ (POZİTİF)</span>'
        if pred_pos
        else '<span class="el-badge el-badge-neg">TEMKİNLİ (POZİTİF DEĞİL)</span>'
    )
    hit_badge = (
        '<span class="el-hit">✓ Model tahmini tuttu</span>'
        if hit
        else '<span class="el-miss">✗ Tersi gerçekleşti</span>'
    )
    conf_lbl, conf_cls = _confidence_tier(score)
    st.html(
        f'<div class="el-spotlight">'
        f'<div><small>Seçili Hisse · 2018 Bilançosu</small>'
        f'<div class="el-spot-ticker">{escape(ticker)}</div>'
        f'<div class="el-spot-sub">{sector}</div>'
        f'<div class="el-spot-sub">{obs_note}</div></div>'
        f'<div><small>2019 Model Tahmini &amp; Güveni</small>'
        f'<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">{badge}'
        f'<span class="el-spot-val {conf_cls}">{conf_lbl} ({_fmt(score, ".3f")})</span></div>'
        f'<div class="el-spot-sub">Benzer skorlu hisselerin (<b>D{dec}/10</b>) 2019’da yükselme oranı: <b>%{_fmt(dec_win, ".1f")}</b>.</div></div>'
        f'<div><small>2019 Gerçekleşen Değişim</small>'
        f'<div class="el-spot-val">{signed(item.next_year_return)}</div>'
        f'<div class="el-spot-sub">{hit_badge}</div></div>'
        f'</div>'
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


def ml_hero(model_meta, dummy_meta, pred_df):
    m = model_meta["test"]
    pos_n = int((pred_df["prediction"] == 1).sum())
    neg_n = int((pred_df["prediction"] == 0).sum())
    total = max(1, len(pred_df))
    pos_pct = 100.0 * pos_n / total
    ba_lift = 100.0 * (m["balanced_accuracy"] - dummy_meta["balanced_accuracy"])
    pos_hit = 100.0 * pred_df.loc[pred_df["prediction"] == 1, "Class"].mean() if pos_n else 0.0
    neg_hit = 100.0 * (1.0 - pred_df.loc[pred_df["prediction"] == 0, "Class"].mean()) if neg_n else 0.0
    st.html(
        f'<div class="el-ml-hero">'
        f'<div><small>Aktif ML Tahmin Motoru · 2018 → 2019 Test</small>'
        f'<strong class="el-ml-model">{escape(model_meta["name"])}</strong>'
        f'<div class="el-ml-sub">Pozitif sinyal: <b>{number(pos_n)}</b> (%{_fmt(pos_pct, ".1f")}) · Negatif: <b>{number(neg_n)}</b></div>'
        f'<div class="el-signal-bar"><i style="flex:{pos_n}"></i><i style="flex:{neg_n}"></i></div></div>'
        f'<div><small>Dengeli Doğruluk</small><strong class="el-up">%{_fmt(100*m["balanced_accuracy"], ".2f")}</strong>'
        f'<div class="el-ml-sub">Referansa göre +{_fmt(ba_lift, ".2f")} puan</div></div>'
        f'<div><small>ROC-AUC / PR-AUC</small><strong>{_fmt(m["roc_auc"], ".3f")}</strong>'
        f'<div class="el-ml-sub">Ort. hassasiyet {_fmt(m["average_precision"], ".3f")}</div></div>'
        f'<div><small>Pozitif Sinyal İsabeti</small><strong class="el-up">%{_fmt(pos_hit, ".1f")}</strong>'
        f'<div class="el-ml-sub">Precision ({number(m["matrix"][1][1])} / {number(pos_n)})</div></div>'
        f'<div><small>Düşüş Ayrım İsabeti</small><strong>%{_fmt(neg_hit, ".1f")}</strong>'
        f'<div class="el-ml-sub">{number(m["matrix"][0][0])} doğru negatif</div></div>'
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
            else '<span class="el-badge el-badge-neg">RİSK</span>'
        )
        score = float(row["score"])
        bar_w = max(4, min(100, int(round(score * 100))))
        bar_col = "#26a69a" if score >= 0.50 else "#ff5b69"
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


def ml_conviction_panel(ticker, pred_val, score_val):
    pct = max(2.0, min(98.0, float(score_val) * 100.0))
    stance = "POZİTİF YÖN SİNYALİ" if pred_val else "TEMKİNLİ / POZİTİF DEĞİL"
    cls = "el-up" if pred_val else "el-down"
    st.html(
        f'<div class="el-conviction">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;font:600 11px var(--mono)">'
        f'<span style="color:var(--cyan)">ML GÜVEN SPEKTRUMU · {escape(ticker)}</span>'
        f'<span class="{cls}">{stance} ({score_val:.3f})</span></div>'
        f'<div class="el-conviction-bar"><div class="el-conviction-pin" style="left:{pct:.1f}%"></div></div>'
        f'<div style="display:flex;justify-content:space-between;font:500 10px var(--mono);color:var(--dim)">'
        f'<span>0.00 (Düşük olasılık)</span><span>Eşik 0.50</span><span>1.00 (Yüksek olasılık)</span></div>'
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
        st.caption("Renk yoğunluğu sektör medyanının büyüklüğünü gösterir; sıralama seçilen fiyat yılına göredir.")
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
        st.caption(
            "Seçili liste sabit izleme grubudur."
            if mode == "Seçili"
            else "Kaynakta aşırı fiyat değişimleri bulunur; bölünme/temettü düzeltmeleri doğrulanmamıştır."
        )
