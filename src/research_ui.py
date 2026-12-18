"""Sabit araştırma sonuçları. Uygulama ek eğitim paketlerini yüklemez."""
import json
import pandas as pd
import streamlit as st
from src.data_processing import ROOT
from src.bundle import digest

research_dir = ROOT/"results/study_02"


@st.cache_data(show_spinner=False)
def _check_files(stamp):
    hashes = json.loads((research_dir/"checksums.json").read_text(encoding="utf8"))
    return all(digest(research_dir/name)==hashes[name] for name,_,_ in stamp if name!="checksums.json")


def research_available():
    try:
        files = ["checksums.json","summary.csv","folds.csv","choice.json","history.csv","predictions.csv"]
        return _check_files(tuple((f,(research_dir/f).stat().st_size,(research_dir/f).stat().st_mtime_ns)
                                  for f in files))
    except (OSError,KeyError,ValueError):
        return False


def show_research_prediction(ticker, score, change, table):
    candidates = json.loads((research_dir/"choice.json").read_text(encoding="utf8"))["selected"]
    historical = pd.read_csv(research_dir/"predictions.csv",keep_default_na=False)
    sample = historical[historical.ticker==ticker]
    if len(sample)==1:
        with st.expander("2019 · Araştırma modelleriyle karşılaştır"):
            result = sample.iloc[0]
            st.caption("Aynı 2018 finansallarından üretilmiş arşiv tahminleri. Skorlar kalibre edilmedi.")
            table(pd.DataFrame({"Yön modeli":["Random Forest",candidates["direction"]],
                                "Ham skor":[score,result["direction_"+candidates["direction"]]],
                                "Regresyon":["Medyan",candidates["return"]],
                                "Değişim tahmini (%)":[change,result["return_"+candidates["return"]]]}).round(4))


def show_research_lab(table):
    with st.expander("Yeni model karşılaştırması · 2015–2017 doğrulama ve 2019 fiyat sonuçları", expanded=True):
        summary = pd.read_csv(research_dir/"summary.csv")
        history = pd.read_csv(research_dir/"history.csv")
        st.caption("Üç doğrulama yılı eşit ağırlıklı. Kazanılan yıl sayısı mevcut ormana veya medyana göre hesaplanır. Adaylar araştırma amaçlıdır.")
        left,right=st.columns(2)
        for container, task, title, columns in [
            (left,"direction","Yön tahmini",["name","ba","accuracy","auc","macro_f1"]),
            (right,"return","Yıllık değişim",["name","mae","median_ae","r2"])]:
            with container:
                st.subheader(title)
                for frame, label, extra in [(summary,"Doğrulama",["wins","passed"]),(history,"2019 · Önceden görülmüş dönem",[])]:
                    st.caption(label)
                    view = frame.loc[frame.task==task,columns+extra].copy()
                    for col in ["ba","accuracy"]:
                        if col in view:
                            view[col] *= 100
                    table(view.rename(columns={"name":"Model","ba":"Dengeli (%)","accuracy":"Doğruluk (%)",
                        "wins":"Kazanılan yıl","passed":"Eşiği geçti","auc":"AUC","macro_f1":"Makro F1",
                        "mae":"MAE","median_ae":"Medyan mutlak hata","r2":"R²"}).round(4),height="auto")
        st.caption("Yön için en az 0,5 puan dengeli doğruluk artışı, değişim için en az %1 MAE düşüşü ve her ikisinde en az iki yıl iyileşme aranır. Hatalar yüzde puan cinsinden.")
        st.download_button("Yıllık ölçümleri indir",(research_dir/"folds.csv").read_bytes(),"model_dilimleri.csv","text/csv")
