import json
import numpy as np
import pandas as pd
import streamlit as st
from src.calibration import STUDY, calibration_for, probability

from src.bundle import digest
from src.data_processing import TEST
from src.terminal import grid, pane_head, signed

def model_details(item, row, threshold, calibration, name):
    with st.expander("Model detayları"):
        if not item.observed:
            st.caption("2018 için temel göstergeler boş. Bu hissede tahmin gösterilmiyor.")
            return
        st.write(f"**{name}** · Ham skor {row.score:.4f} · Karar eşiği {threshold:.2f}".replace(".",","))
        if calibration is None:
            st.info("Bu model için doğrulanmış kalibrasyon dosyası bulunamadı.")
            return
        meta,_ = calibration
        boundary = f"%{probability(threshold,meta)*100:.2f}".replace(".",",")
        st.write(f"Yön kararının olasılık karşılığı **{boundary}**. Bu yüzden olasılık %50’yi biraz aşsa bile model yatay veya düşüş diyebilir.")


@st.cache_data(show_spinner=False)
def _archive(stamp):
    checks = json.loads((STUDY/"checksums.json").read_text())
    for name, _, _ in stamp:
        if name!="checksums.json" and digest(STUDY/name)!=checks[name]:
            raise ValueError("Araştırma dosyası değişti")
    choice = json.loads((STUDY/"choice.json").read_text())
    pred = pd.read_csv(STUDY/"predictions.csv", keep_default_na=False)
    cv = pd.read_csv(STUDY/"folds.csv")
    cv = cv[(cv.name==choice["name"]) & (cv.threshold==choice["threshold"])]
    return choice,pred,cv


def direction_archive():
    files = ["checksums.json","choice.json","predictions.csv","folds.csv"]
    return _archive(tuple((f,(STUDY/f).stat().st_size,(STUDY/f).stat().st_mtime_ns) for f in files))


def combine(base, choice, result):
    threshold = float(choice["threshold"])
    if choice["name"]!="ExtraTrees-9" or not 0<threshold<1:
        raise ValueError("Model ayarı uyuşmuyor")
    if len(result)!=len(base) or not result.year.eq(TEST).all():
        raise ValueError("Test havuzu uyuşmuyor")
    if not result.ticker.is_unique or not base.ticker.is_unique:
        raise ValueError("Hisse kodu tekrarlanıyor")
    ordered = result.set_index("ticker").loc[base.ticker]
    if (not np.array_equal(ordered.Class,base.Class)
            or not np.allclose(ordered.next_year_return,base.next_year_return)
            or not ordered.score.between(0,1).all()
            or not np.array_equal(ordered.score>threshold,ordered.prediction)):
        raise ValueError("Skor veya hedef uyuşmuyor")
    return base.assign(score=ordered.score.to_numpy(),prediction=ordered.prediction.to_numpy())


def timeline(data,ticker):
    rows = data[data.ticker==ticker].set_index("year").sort_index()
    years = pd.Index(range(TEST,2013,-1),name="year")
    values = rows[["Revenue Growth","Profit Margin","ROE","PE ratio"]].reindex(years)
    values["price"] = rows.next_year_return.rename(index=lambda year: year+1).reindex(years)
    return values


def show_history(data,ticker):
    pane_head(f"{ticker} · 2018 ve önceki yıllar", "YILLIK")
    body = ""
    for year,row in timeline(data,ticker).iterrows():
        ratios = "".join(f"<td>{signed(100*row[c])}</td>" for c in ["Revenue Growth","Profit Margin","ROE"])
        pe = "—" if pd.isna(row["PE ratio"]) else f'{row["PE ratio"]:.2f}'.replace(".",",")
        body += f"<tr><td>{year}</td><td>{signed(row.price)}</td>{ratios}<td>{pe}</td></tr>"
    grid("<th>Yıl</th><th>Fiyat değişimi</th><th>Gelir büyümesi</th><th>Net kâr marjı</th><th>ROE</th><th>F/K</th>",body)
