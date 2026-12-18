"""EquityLens • streamlit run app.py"""
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.data_processing import OUT, MODELS, PANEL, TEST, ROOT, RUN_ID
from src.quality import history_for, with_quality
from src.bundle import verify, version
from src.features import BASE, GROUPS, PCT, inputs
from src.visualization import (
    BLUE, chart, value, indicator,
    ml_lift_chart, importance_chart, return_candlestick_chart,
    cv_comparison_chart, interactive_curves_charts, interactive_residuals_charts,
    interactive_histograms, interactive_boxes, interactive_correlation,
)

from src.research_ui import research_available, show_research_lab, show_research_prediction
from src.terminal import (
    brand, skin, instrument, overview, number,
    pane_head, ml_signal_table, ml_conviction_panel,
    pipeline_banner, stock_forecast_spotlight,
)

st.set_page_config(page_title="EquityLens · 2019 ML Tahmin Terminali", page_icon=":material/candlestick_chart:", layout="wide")
skin()


@st.cache_data
def load_panel(version):
    verify()
    frame = pd.read_csv(PANEL, keep_default_na=False, na_values=[""], usecols=BASE + [
        "ticker", "year", "Class", "Sector", "next_year_return", "Revenue", "Net Income", "Free Cash Flow",
        "Total assets", "Total shareholders equity", "Market Cap"])
    return with_quality(frame)


@st.cache_resource
def load_models(version):
    return (joblib.load(MODELS / "classification_model.joblib"),
            joblib.load(MODELS / "regression_model.joblib"))


def table(df, **kwargs):
    st.dataframe(df, width="stretch", hide_index=True, **kwargs)


def get(name):
    try:
        return pd.read_csv(OUT / (name + ".csv"), keep_default_na=False)
    except (OSError, ValueError) as error:
        st.error(f"{name}.csv okunamadı. Koşu dosyalarını kontrol edin.")
        st.caption(str(error))
        st.stop()


def metrics(pairs):
    for col, (label, val) in zip(st.columns(len(pairs)), pairs):
        col.metric(label, val)


def figure(name):
    path = OUT / "figures" / (name + ".png")
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.info("Bu koşuda grafik bulunamadı. README içindeki yeniden üretim adımlarına bakın.")


def predict(rows):
    if rows.observed.eq(0).any():
        raise ValueError("Gözlenmiş finansal gösterge yok.")
    x = inputs(rows)
    score = clf.predict_proba(x)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(x)
    return clf.predict(x), score, reg.predict(x)


def ticker_select(rows, container=None, label="Hisse kodu", key=None):
    names = sorted(rows.ticker.unique())
    box = container or st
    return box.selectbox(label, names, index=names.index("AAPL") if "AAPL" in names else 0, key=key)


def period(y):
    if y == TEST:
        st.caption("TEST DÖNEMİ · 2018 bilançoları → 2019 fiyat değişimi (model 2018 verisini eğitimde görmedi)")
    else:
        st.warning(f"Eğitim kaydı · {y} → {y+1}. Model bu satırı eğitimde gördü.")


def quality_warnings(item):
    if item.observed < 6:
        st.warning("Çok az gösterge gözlenmiş. Eksikler eğitim medyanıyla doldurulur.")
    if item["PE ratio"] == 0 and item["Net Income"] < 0:
        st.warning("Zarar döneminde kaynak P/E sıfır. Bu değer düşük fiyat anlamına gelmez.")
    if item["Total shareholders equity"] < 0:
        st.warning("Öz kaynak negatif. ROE ve borç oranları yanıltıcı olabilir.")


pages = [
    "2019 Tahmin Terminali",
    "Hisse Keşif & Kıyas",
    "Canlı Tahmin & Senaryo",
    "Model Laboratuvarı & Kanıtlar",
]

with st.sidebar:
    brand()
    page = st.radio("Çalışma alanı", pages, label_visibility="collapsed", key="desk")
    st.divider()

try:
    stamp = (RUN_ID, version())
    data = load_panel(stamp)
    meta = json.loads((MODELS / "model_metadata.json").read_text(encoding="utf8"))
    clf, reg = load_models(stamp)
except (OSError, ValueError, ImportError, EOFError, KeyError) as error:
    st.error("Dosyalar eksik veya birbiriyle uyumsuz. Hazır iki model varsa python restore.py çalıştırın. Eksik modeller için README’deki tam üretim yolunu izleyin.")
    st.caption(str(error))
    st.stop()

model = meta["classification"]
has_research = not RUN_ID and research_available()
m = model["test"]
dummy = meta["reference"]["Dummy"]

section = "2019 ML TAHMİNİ" if page in [pages[0], pages[2]] else ("HİSSE ANALİZİ" if page == pages[1] else "MODEL KANITLARI")
st.html(
    f'<div class="el-line">'
    f'<span><strong>NYSE / NASDAQ</strong> &nbsp; / &nbsp; {section} &nbsp; '
    f'<span class="el-tag el-tag-ml">MODEL: {model["name"]}</span></span>'
    f'<span>EĞİTİM <b>2014–2017</b> &nbsp; / &nbsp; TEST <b>2018 → 2019</b></span>'
    f'</div>'
)

if page == pages[0]:
    head_l, head_r = st.columns([1.6, 1], vertical_alignment="bottom")
    head_l.title(page)
    test_rows = data[data.year == TEST]
    home_ticker = ticker_select(test_rows, container=head_r, label="2018 havuzundan hisse seçin", key="home_ticker")
elif page in [pages[1], pages[2]]:
    year = st.sidebar.selectbox("Finansal yıl", sorted(data.year.unique(), reverse=True))
    current = data[data.year == year]
    if page == pages[2]:
        head_l, head_r = st.columns([2, 1], vertical_alignment="bottom")
        head_l.title(page)
        ticker = ticker_select(current, container=head_r, key="live_ticker")
    else:
        st.title(page)
else:
    st.title(page)

with st.sidebar:
    st.caption("Tarihsel ML araştırması · Yatırım tavsiyesi içermez.")
    with st.expander("Kaynak ve yöntem"):
        st.caption(f"Koşu · {RUN_ID or 'Temel model'}")
        st.caption("2014–2017 eğitim, 2018→2019 ayrılmış test dönemidir. Bilanço açıklanma günleri doğrulanmadı.")
        st.link_button("Kaggle veri kartı", "https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018")


if page == pages[0]:
    pred_path = OUT / "predictions.csv"
    pred_all = pd.read_csv(pred_path, keep_default_na=False) if pred_path.exists() else pd.DataFrame()

    pipeline_banner(len(test_rows), model)

    home_item = test_rows[test_rows.ticker == home_ticker].iloc[0]
    stock_forecast_spotlight(home_item, pred_all)
    if home_item.observed > 0 and not pred_all.empty:
        match = pred_all[pred_all.ticker == home_ticker]
        if not match.empty:
            ml_conviction_panel(home_ticker, int(match.iloc[0]["prediction"]), float(match.iloc[0]["score"]))
    if home_item["PE ratio"] == 0 and home_item["Net Income"] < 0:
        st.caption("Not: Zarar döneminde kaynak F/K sıfır girilmiştir; düşük değerleme anlamına gelmez.")

    if not pred_all.empty:
        left_col, right_col = st.columns([1.05, 1.2])
        with left_col.container(border=True):
            pane_head("Güven Skoru Ne Kadar Güvenilir?", "10 DİLİM (2019)")
            ml_lift_chart(pred_all, height=300)
            st.caption("Modelin daha yüksek skor (D8–D10) verdiği hisselerde 2019 yükselme oranı belirgin biçimde artar.")
        with right_col.container(border=True):
            pane_head("Öne Çıkan Hisselerde 2019 Tahminleri", "ÖRNEK İZLEME LİSTESİ")
            ml_signal_table(pred_all, "İzleme Listesi")
            st.caption("Diğer 4.392 hissenin tümü için yukarıdaki kutudan arama yapabilir veya sol menüden tarayıcıya geçebilirsiniz.")


elif page == pages[1]:
    submode = st.segmented_control(
        "İnceleme modu",
        ["Hisse tarayıcı", "Şirket analizi", "Karşılaştırma", "Piyasa & Sektör"],
        default="Hisse tarayıcı",
        label_visibility="collapsed",
        key="explore_mode",
    ) or "Hisse tarayıcı"

    if submode == "Hisse tarayıcı":
        a, b, reset = st.columns([2, 2, 1], vertical_alignment="bottom")
        def reset_filters():
            for key in list(st.session_state):
                if key.startswith("scan_"):
                    del st.session_state[key]
        reset.button("Filtreleri sıfırla", on_click=reset_filters)
        sectors = a.multiselect("Sektör", sorted(current.Sector.dropna().unique()), key="scan_sector")
        names = b.multiselect("Hisse kodları", sorted(current.ticker), key="scan_ticker")
        subset = current.copy()
        if sectors:
            subset = subset[subset.Sector.isin(sectors)]
        if names:
            subset = subset[subset.ticker.isin(names)]
        with st.expander("Finansal filtreler"):
            for field in ["ROE", "PE ratio", "Debt to Equity", "currentRatio", "PB ratio", "Revenue Growth", "Profit Margin", "Free Cash Flow Yield", "Market Cap"]:
                unit = " (%)" if field in PCT else (" (kaynak tutarı)" if field == "Market Cap" else " (kat)")
                low, high = st.columns(2)
                lo = low.number_input(field + unit + " · en az", value=None, key="scan_min_" + field)
                hi = high.number_input(field + unit + " · en çok", value=None, key="scan_max_" + field)
                if lo is not None and hi is not None and lo > hi:
                    st.error("Alt sınır üst sınırı aşamaz.")
                    st.stop()
                s = subset[field] * (100 if field in PCT else 1)
                subset = subset[(s >= lo if lo is not None else True) & (s <= hi if hi is not None else True)] if lo is not None or hi is not None else subset
        st.caption(f"{year}   ·   {len(subset):,} eşleşme   ·   Boş filtreler eksik gözlemleri korur.")
        if subset.empty:
            st.info("Filtrelerle eşleşen kayıt yok.")
        else:
            view = subset[["ticker", "Sector", "ROE", "PE ratio", "Debt to Equity", "currentRatio", "Profit Margin", "Revenue Growth", "PB ratio", "Free Cash Flow Yield", "Market Cap", "observed"]].copy()
            for c in set(view) & PCT:
                view[c] = 100 * view[c]
                view = view.rename(columns={c: c + " (%)"})
            view = view.rename(columns={"observed": "Gözlenen (29)"})
            table(view.round(3), height=460, column_config={
                "ticker": st.column_config.TextColumn("Kod", pinned=True, width="small"),
                "Sector": "Sektör", "PE ratio": "F/K", "Debt to Equity": "Borç / Öz kaynak",
                "currentRatio": "Cari oran", "Market Cap": "Piyasa değeri", "PB ratio": "PD/DD",
                "Revenue Growth (%)": "Satış büyümesi (%)", "Profit Margin (%)": "Net marj (%)",
                "Free Cash Flow Yield (%)": "Serbest nakit getirisi (%)"})
            st.caption("Tablo üç ondalık basamağa yuvarlanır. CSV filtrelenmiş kayıtları tam hassasiyetle içerir.")
            st.download_button("CSV indir", view.to_csv(index=False).encode("utf-8-sig"), f"tarama-{year}.csv", "text/csv")

    elif submode == "Şirket analizi":
        ticker = ticker_select(current, key="company_ticker")
        row = current[current.ticker == ticker]
        item = row.iloc[0]
        instrument(item)
        quality_warnings(item)
        metrics([(label, value(c, item[c])) for c, label in [("ROE", "ROE"), ("PE ratio", "F/K"),
                 ("Debt to Equity", "Borç / Öz kaynak"), ("currentRatio", "Cari oran")]] +
                [("Kaynak ROA", value("returnOnAssets", item.returnOnAssets)),
                 ("Hesaplanan ROA", value("returnOnAssets", item.computed_roa))])
        st.caption("Kaynak ROA formülü doğrulanamadı. Hesaplanan ROA, net kârın ardışık iki yılın ortalama varlıklarına oranıdır.")
        first, second = st.columns(2)
        group = first.selectbox("Gösterge grubu", list(GROUPS), key="comp_group")
        field = second.selectbox("Gösterge", GROUPS[group], format_func=indicator, key="comp_field")
        history = history_for(data, ticker, year)
        history["Yıl"] = history.year.astype(str)
        label = indicator(field) + (" (%)" if field in PCT else " · ham")
        history[label] = history[field] * (100 if field in PCT else 1)
        peers = current[current.Sector == item.Sector]
        peer_med = peers[field].median() * (100 if field in PCT else 1)
        trend, ratios = st.columns([1.2, 1])
        with trend.container(border=True):
            pane_head(f"{ticker} / {label}", "TARİHSEL TREND")
            chart(history, "Yıl", label, "line", ref_line=peer_med, ref_label=f"{year} sektör medyanı")
        with ratios.container(border=True):
            pane_head(f"{group} / {year}", "SEKTÖR KIYASLAMASI")
            table(pd.DataFrame([{"Gösterge": indicator(c), ticker: value(c, item[c]), "Sektör medyanı": value(c, peers[c].median())} for c in GROUPS[group]]))
        st.caption("Eksik yıllarda çizgi kesilir. Ticker sürekliliği kesin değildir.")

    elif submode == "Karşılaştırma":
        period(year)
        names = st.multiselect("İki veya üç hisse seçin", sorted(current.ticker),
                               default=[t for t in ["AAPL", "MSFT"] if t in set(current.ticker)], max_selections=3, key="cmp_tickers")
        if len(names) < 2:
            st.info("En az iki şirket seçin.")
            st.stop()
        rows = current.set_index("ticker").loc[names].reset_index()
        usable = rows.observed.gt(0)
        scores = pd.DataFrame({"Hisse": names, "Sektör": rows.Sector, "Gözlenen": rows.observed,
                               "Ham skor": np.nan, "Sınıf": "Veri yok"})
        if usable.any():
            pred, s, _ = predict(rows.loc[usable])
            scores.loc[usable, "Ham skor"] = s
            scores.loc[usable, "Sınıf"] = np.where(pred == 1, "Pozitif", "Pozitif değil")
        table(scores)
        st.caption("Ham skorlar kalibre edilmedi. Kaynak ROA tanımı ve zarar döneminde sıfır P/E yorumu belirsiz.")
        selected = st.selectbox("Gösterge grubu", list(GROUPS), key="cmp_group")
        ratios = {"Gösterge": [indicator(c) for c in GROUPS[selected]]}
        for _, cmp_item in rows.iterrows():
            ratios[cmp_item.ticker] = [value(c, cmp_item[c]) for c in GROUPS[selected]]
            ratios[cmp_item.Sector + " · medyan"] = [value(c, current.loc[current.Sector == cmp_item.Sector, c].median()) for c in GROUPS[selected]]
            ratios[cmp_item.Sector + " · ort."] = [value(c, current.loc[current.Sector == cmp_item.Sector, c].mean()) for c in GROUPS[selected]]
        table(pd.DataFrame(ratios))
        field = st.selectbox("Grafik", GROUPS[selected], key="cmp_field")
        label = indicator(field) + (" (%)" if field in PCT else " · ham")
        rows[label] = rows[field] * (100 if field in PCT else 1)
        chart(rows, "ticker", label)
        st.caption("Sektör ortalamaları gözlenen ham değerlerden hesaplanır ve uç değerlere duyarlıdır.")

    else:
        target = int(year) + 1
        pred_path = OUT / "predictions.csv"
        pred_all = pd.read_csv(pred_path, keep_default_na=False) if pred_path.exists() else pd.DataFrame()
        overview(data, target, pred_df=pred_all)
        annual = data.groupby("year").agg(rate=("Class", "mean"), n=("ticker", "size"), med=("next_year_return", "median")).reset_index()
        annual["Hedef yıl"] = (annual.year + 1).astype(str)
        annual["Pozitif (%)"] = (100 * annual.rate).round(2)
        annual["Medyan (%)"] = annual.med.round(2)
        a, b, c = st.columns([1.05, 1, 1])
        with a.container(border=True):
            pane_head("Yıllık Getiri Rejimi · Mum Grafiği", "MEDYAN & P25–P75")
            return_candlestick_chart(data, height=255)
            st.caption("Gövde 0% → medyan getiri, fitiller P25–P75 dağılımını gösterir.")
        with b.container(border=True):
            pane_head("Fiyatı Yükselen Hisselerin Payı", "% POZİTİF")
            chart(annual, "Hedef yıl", "Pozitif (%)", height=255, ref_line=50.0, ref_label="%50")
            st.caption("Yatay eksen hedef fiyat yılını gösterir.")
        with c.container(border=True):
            pane_head("Medyan Fiyat Değişimi", "YILLIK %")
            chart(annual, "Hedef yıl", "Medyan (%)", "line", BLUE, height=255)
            st.caption("Medyan, uç getirilerin ortalamaya etkisini azaltır.")


elif page == pages[2]:
    row = current[current.ticker == ticker]
    item = row.iloc[0]
    instrument(item)
    period(year)
    if not item.observed:
        st.warning("Finansal veri yok. Bu kayıt için yön, skor veya senaryo gösterilmiyor.")
        st.stop()
    quality_warnings(item)
    pred, s, r = predict(row)
    metrics([("Yön", "Pozitif" if pred[0] else "Pozitif değil"), ("Ham skor", f"{s[0]:.3f}"),
             ("Gerçek değişim", f"%{item.next_year_return:.2f}"), ("Regresyon referansı", f"%{r[0]:.2f}")])
    ml_conviction_panel(ticker, pred[0], s[0])
    st.info(f"{model['name']} · 2014–2017 eğitimi. Ham skor kalibre edilmedi. Regresyonda seçilen {meta['regression']['name']} tüm hisselere aynı eğitim medyanını verir.")
    if year == TEST and has_research:
        show_research_prediction(ticker, s[0], r[0], table)

    scen_col, obs_col = st.columns([1.05, 1])
    with scen_col.container(border=True):
        pane_head("Canlı Senaryo (What-If) Simülatörü", f"{ticker} · {year}")
        field = st.selectbox("Değiştirilecek gösterge", ["ROE", "Profit Margin", "currentRatio", "Debt to Equity", "PE ratio", "Revenue Growth"], format_func=indicator)
        k = 100 if field in PCT else 1
        if pd.isna(item[field]):
            st.warning("Başlangıç değeri eksik. Başka bir gösterge seçin.")
        else:
            scenario_key = f"scenario_{ticker}_{year}_{field}"
            st.caption(f"Başlangıç · {value(field, item[field])}")
            if st.button("Varsayımı sıfırla") or scenario_key not in st.session_state:
                st.session_state[scenario_key] = float(k * item[field])
            new = st.number_input("Varsayım" + (" (%)" if k == 100 else " (kat)"), value=None,
                                  step=0.01, format="%.4f", key=scenario_key)
            if new is None:
                st.info("Varsayım için sayısal bir değer girin.")
            else:
                new_scaled = new / k
                flt = clf["prep"].named_transformers_["num"]["filter"]
                if not np.isfinite(new_scaled):
                    st.error("Sonlu bir sayı girin.")
                else:
                    if field in ["currentRatio", "PE ratio"] and new_scaled < 0 or field == "Revenue Growth" and new_scaled < -1:
                        st.warning("Bu değer ekonomik olarak olağandışı olabilir. Payda ve işareti kontrol edin.")
                    if field in flt.columns_ and not flt.low_[field] <= new_scaled <= flt.high_[field]:
                        st.warning("Eğitim dağılımının merkezindeki %98'in dışındasınız. Model değeri sınırlar.")
                    change = row.copy()
                    change[field] = new_scaled
                    _, new_score, _ = predict(change)
                    st.html(
                        f'<div class="el-stats" style="grid-template-columns:repeat(3,1fr)">'
                        f'<div><small>İlk skor</small><strong>{s[0]:.4f}</strong></div>'
                        f'<div><small>Senaryo skoru</small><strong>{new_score[0]:.4f}</strong></div>'
                        f'<div><small>Fark</small><strong class="{"el-up" if new_score[0]>=s[0] else "el-down"}">{new_score[0]-s[0]:+.4f}</strong></div>'
                        f'</div>'
                    )
                    st.caption("Diğer oranlar sabit tutuldu. Muhasebe eşitlikleri korunmayabilir; bu deney nedensel bir stres testi değildir.")
    with obs_col.container(border=True):
        pane_head("Girdi Bilanço Oranları (29 Gösterge)", f"{int(item.observed)}/29 DOLU")
        st.caption(f"{row[BASE].isna().sum(axis=1).iloc[0]} eksik gösterge için eğitim medyanları kullanılır.")
        table(pd.DataFrame([{"Gösterge": indicator(c), "Gözlem": value(c, item[c])} for c in BASE]), height=360)


else:
    if has_research:
        show_research_lab(table)
    perf_tab, cv_tab, imp_tab, extra_tab, regr_tab = st.tabs([
        "2019 Test & Hatalar", "Doğrulama (CV)", "Öznitelik Önemi", "Duyarlılık & Veri", "Regresyon"
    ])
    with perf_tab:
        pred_tbl = get("predictions")
        st.caption("2018 finansalları → 2019 fiyat değişimi · Test sonuçları işlem maliyeti ve temettü içermez.")
        metrics([("Kayıt", len(pred_tbl)), ("Doğru", int((pred_tbl.Class == pred_tbl.prediction).sum())),
                 ("Yanlış pozitif", m["matrix"][0][1]), ("Kaçan pozitif", m["matrix"][1][0])])
        c_mat, c_cmp = st.columns([0.9, 1.4])
        with c_mat:
            st.subheader("Karışıklık matrisi")
            st.dataframe(pd.DataFrame(m["matrix"], index=["Gerçek 0", "Gerçek 1"], columns=["Tahmin 0", "Tahmin 1"]))
        with c_cmp:
            st.subheader("Model aileleri · 2019 test")
            tbl = {**meta["reference"], model["name"]: m}
            st.dataframe(pd.DataFrame(tbl).T.drop(columns=["matrix", "report"]).astype(float).round(4))
        if not interactive_curves_charts(pred_tbl, meta):
            figure("curves")
        st.caption("Kesikli çizgiler ROC için rastgele sıralamayı, PR için pozitif payını ve kalibrasyon için kusursuz uyumu gösterir.")
        with st.expander("Sınıf raporu"):
            st.json(m["report"])
        if (OUT / "subgroups.csv").exists():
            st.subheader("Alt grup performansı (Sektör ve Eğitimde Görülme)")
            table(get("subgroups").round(4))
        pred_view = pred_tbl.merge(data.loc[data.year == TEST, ["ticker", "observed"]], on="ticker", validate="1:1")
        if st.checkbox("Yalnız yanlış tahminler"):
            pred_view = pred_view[pred_view.Class != pred_view.prediction]
            kind = st.radio("Hata türü", ["Tümü", "Yanlış pozitif", "Kaçan pozitif"], horizontal=True)
            if kind != "Tümü":
                pred_view = pred_view[pred_view.prediction == int(kind == "Yanlış pozitif")]
        st.caption(f"{len(pred_view):,} kayıt")
        table(pred_view.round(4), height=440, column_config={
            "ticker": st.column_config.TextColumn("Kod", pinned=True),
            "Sector": "Sektör", "year": "Mali yıl", "next_year_return": "Değişim (%)", "observed": "Gözlenen",
            "prediction": "Tahmin", "Class": "Gerçek", "score": "Ham skor", "return_prediction": "Referans (%)"})

    with cv_tab:
        st.info("2015, 2016 ve 2017 finansal yıllarına ait dengeli doğrulukların ortalaması en yüksek olan aday seçildi. Her adımda önceki yılların tümü eğitimde.")
        scores = get("model_comparison").sort_values("mean", ascending=False)
        cv_comparison_chart(scores, height=295)
        st.caption("Her yıl eşit ağırlıklı. Optimize sütunu yalnız o ailedeki en iyi ayarı gösterir.")
        table(scores.assign(fark=scores.train - scores["mean"]).round(4))
        with st.expander("Aday ayarları ve eğitim farkı"):
            directory = OUT if RUN_ID else ROOT / "results/study_01"
            st.caption("Yeniden üretim · Tam parametreler ve dilim ortalamaları.")
            for target_name, title in [("classification", "Sınıflandırma · BA"), ("regression", "Regresyon · MAE")]:
                path = directory / (target_name + "_candidates.json")
                if path.exists():
                    candidates = pd.DataFrame(json.loads(path.read_text(encoding="utf8")))
                    candidates["parameters"] = candidates.parameters.map(json.dumps)
                    st.write(title)
                    table(candidates.drop(columns="params").round(5))
        with st.expander("GridSearchCV ile seçilen ayarlar"):
            st.json(json.loads((OUT / "best_parameters.json").read_text(encoding="utf8")))
        if (OUT / "learning.csv").exists():
            st.caption("Lojistik regresyon · eğitim büyüklüğü ve yıllara göre doğrulama")
            table(get("learning"))

    with imp_tab:
        st.subheader("Bir gösterge karıştırılınca model ne kaybediyor?")
        if (OUT / "importance.csv").exists():
            imp = get("importance")
            with st.container(border=True):
                pane_head("Permütasyon Önem Sıralaması · 2018 Test Girdileri", model["name"])
                importance_chart(imp, top_n=18, height=450)
            st.caption(f"{model['name']} · Dengeli doğruluk kaybı · 2018 girdilerinde beş karıştırma.")
            st.write("Sektör bilgisinin bozulması modelin performansını düşürüyor. Sektörel koşullar ve şirketlerin farklı bilanço yapıları birlikte etkili olabilir; bu ilişki nedensellik göstermez.")
            table(imp.round(5))
        else:
            st.info("Bu koşuda önem tablosu bulunamadı.")

    with extra_tab:
        study = ROOT / "results/study_01"
        if (study / "classification.csv").exists() and (study / "regression.csv").exists():
            st.subheader("Duyarlılık deneyleri · 2014–2017")
            st.caption("Sabit orman, yalnız geliştirme yılları. Her satır kendi referansıyla karşılaştırılır.")
            forest = pd.read_csv(study / "classification.csv")
            group = forest.groupby("experiment").ba.mean()
            pairs = [("Fiyat girdileri hariç", "no_price", "main"), ("Kaynak ROA hariç", "no_roa", "main"),
                     ("Her ikisi hariç", "neither", "main"), ("Bir yıl gecikme", "lag", "matched"),
                     ("Bir yıl boşluk", "gap", "gap_reference")]
            table(pd.DataFrame([{"Deney": label, "BA (%)": 100 * group[test], "Referans (%)": 100 * group[ref],
                                 "Fark (puan)": 100 * (group[test] - group[ref])} for label, test, ref in pairs]).round(2))
            with st.expander("Orman ayarları, kapsam ve dayanıklı regresyon"):
                table(forest.round(4))
                robust = pd.read_csv(study / "regression.csv")
                st.caption("MAE ve RMSE yüzde puan. Bütün değerlendirmeler özgün ölçekte.")
                st.dataframe(robust.groupby("experiment")[["mae", "rmse", "r2"]].mean().round(3), width="stretch")
        if (OUT / "experiments.csv").exists():
            st.subheader("Lojistik regresyon deneyleri")
            table(get("experiments"))
            st.caption("random yılları karıştırır, group hisse kodlarını ayırır. matched ve lag aynı şirket-yıl alt kümesini kullanır.")
        dev_slice = data[data.year < TEST]
        if not interactive_histograms(dev_slice):
            figure("histograms")
        st.caption("Aşırı kuyrukları saklamadan merkezi incelemek için %1–99 aralığı kullanıldı.")
        if not interactive_boxes(dev_slice):
            figure("boxes")
        st.caption("Kutu medyanı ve orta %50’yi gösterir.")
        spearman_path = OUT / "spearman.csv"
        if not (spearman_path.exists() and interactive_correlation(pd.read_csv(spearman_path, index_col=0))):
            figure("correlation")

    with regr_tab:
        st.caption("Doğrulamada MAE en düşük model seçildi. Test sonuçları bu tercihi değiştirmedi.")
        table(get("regression_cv").round(3))
        st.dataframe(pd.DataFrame(meta["regression_reference"]).T.round(3))
        pred_file = OUT / "predictions.csv"
        if not (pred_file.exists() and interactive_residuals_charts(pd.read_csv(pred_file, keep_default_na=False))):
            figure("residuals")
        st.caption("Simetrik log ölçeği kullanıldı. Sabit medyan tahmin yüzünden artıklar tek dikey çizgi üzerindedir.")
