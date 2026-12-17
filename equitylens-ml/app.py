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
from src.visualization import BLUE, chart, value

st.set_page_config(page_title="EquityLens · Finansal araştırma", page_icon="◈", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.1rem;padding-bottom:3rem;max-width:1560px}
[data-testid=stSidebar]{background:#0e1725;border-right:1px solid #233043}
[data-testid=stMetric]{background:linear-gradient(120deg,#132135,#101a29);border:1px solid #233247;
border-radius:12px;padding:14px 18px;min-height:108px}
[data-testid=stMetricValue]{font-size:1.85rem;font-weight:600;letter-spacing:-.03em}
[data-testid=stMetricLabel] p{color:#9fb3ca}
h1{font-size:2.05rem!important;letter-spacing:-.035em}h3{font-size:1.12rem!important}
[data-testid=stVerticalBlockBorderWrapper]{border-color:#243248}
small,.eyebrow{color:#52d9b9;font-size:11px;letter-spacing:1.8px;font-weight:700}
@media(max-width:700px){
.block-container{padding:3.5rem 1rem 1rem}
[data-testid=stMetric]{min-height:80px;padding:10px}
[data-testid=stMetricValue]{font-size:1.45rem}
}
.brand{font-size:26px;font-weight:700;letter-spacing:-1px;margin-bottom:4px}
</style>""",unsafe_allow_html=True)


@st.cache_data
def load_panel(version):
    verify()
    frame = pd.read_csv(PANEL,keep_default_na=False,na_values=[""],usecols=BASE+[
        "ticker","year","Class","Sector","next_year_return","Revenue","Net Income","Free Cash Flow",
        "Total assets","Total shareholders equity","Market Cap"])
    return with_quality(frame)


@st.cache_resource
def load_models(version):
    return (joblib.load(MODELS/"classification_model.joblib"),
            joblib.load(MODELS/"regression_model.joblib"))


def table(df,**kwargs):
    st.dataframe(df,width="stretch",hide_index=True,**kwargs)


def get(name):
    try:
        return pd.read_csv(OUT/(name+".csv"),keep_default_na=False)
    except (OSError, ValueError) as error:
        st.error(f"{name}.csv okunamadı. Koşu dosyalarını kontrol edin.")
        st.caption(str(error))
        st.stop()


def metrics(pairs):
    for col,(label,number) in zip(st.columns(len(pairs)),pairs):
        col.metric(label,number)


def figure(name):
    path=OUT/"figures"/(name+".png")
    if path.exists():
        st.image(str(path),width="stretch")
    else:
        st.info("Bu koşuda grafik bulunamadı. README içindeki yeniden üretim adımlarına bakın.")


def predict(rows):
    if rows.observed.eq(0).any():
        raise ValueError("Gözlenmiş finansal gösterge yok.")
    x=inputs(rows)
    score=clf.predict_proba(x)[:,1] if hasattr(clf,"predict_proba") else clf.decision_function(x)
    return clf.predict(x),score,reg.predict(x)


def ticker_select(rows):
    names=sorted(rows.ticker.unique())
    return st.selectbox("Hisse kodu",names,index=names.index("AAPL") if "AAPL" in names else 0)


def period(y):
    if y==TEST:
        st.caption("TARİHSEL KARŞILAŞTIRMA  ·  2018 finansalları → 2019 fiyat değişimi")
    else:
        st.warning(f"Eğitim kaydı · {y} → {y+1}. Model bu satırı eğitimde gördü.")


pages=["Piyasa özeti","Hisse tarayıcı","Şirket analizi","Model tahmini","Karşılaştırma",
       "Model laboratuvarı","Model açıklaması","Senaryo analizi","Tarihsel değerlendirme"]
with st.sidebar:
    st.markdown('<div class="brand"><span style="color:#44d7b0">◈</span> EquityLens</div><small>FİNANSAL ARAŞTIRMA</small>',unsafe_allow_html=True)
    st.divider()
    page=st.radio("Çalışma alanı",pages,label_visibility="collapsed")
    st.divider()
    st.caption("ABD hisseleri  ·  2014–2018\n\nTarihsel veri. Yatırım tavsiyesi içermez.")
    st.link_button("Kaggle veri kartı","https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018")
try:
    stamp = (RUN_ID, version())
    data=load_panel(stamp)
    meta=json.loads((MODELS/"model_metadata.json").read_text(encoding="utf8"))
    clf,reg=load_models(stamp)
except (OSError,ValueError,ImportError,EOFError,KeyError) as error:
    st.error("Dosyalar eksik veya birbiriyle uyumsuz. Hazır iki model varsa python restore.py çalıştırın. Eksik modeller için README’deki tam üretim yolunu izleyin.")
    st.caption(str(error))
    st.stop()

model=meta["classification"]
m=model["test"]
dummy=meta["reference"]["Dummy"]
st.markdown('<div class="eyebrow">EQUITYLENS  /  ABD HİSSELERİ  /  TARİHSEL VERİ</div>',unsafe_allow_html=True)
st.title(page)
st.sidebar.caption(f"Koşu · {RUN_ID or 'Temel model'}")
st.sidebar.caption("2019 daha önce görüldü. Raporların açıklanma günleri doğrulanmadı.")
if page in pages[1:5]+[pages[7]]:
    year=st.sidebar.selectbox("Finansal yıl",sorted(data.year.unique(),reverse=True))
    current=data[data.year==year]
    if page in [pages[2],pages[3],pages[7]]:
        ticker=ticker_select(current)
        row=current[current.ticker==ticker]
        item=row.iloc[0]
        st.caption(f"Gözlenen gösterge · {item.observed}/{len(BASE)}")
        if page in [pages[3],pages[7]] and not item.observed:
            st.warning("Finansal veri yok. Bu kayıt için yön, skor veya senaryo gösterilmiyor.")
            st.stop()
        if item.observed < 6:
            st.warning("Çok az gösterge gözlenmiş. Eksikler eğitim medyanıyla doldurulur.")
        if item["PE ratio"] == 0 and item["Net Income"] < 0:
            st.warning("Zarar döneminde kaynak P/E sıfır. Bu değer düşük fiyat anlamına gelmez.")
        if item["Total shareholders equity"] < 0:
            st.warning("Öz kaynak negatif. ROE ve borç oranları yanıltıcı olabilir.")
        st.caption(f"{ticker}   ·   {item.Sector}   ·   {year} finansalları")

if page==pages[0]:
    st.caption("Şirketlerin yıllık finansal göstergeleri, sonraki yıl fiyatın yükselip yükselmeyeceği hakkında ne söylüyor?")
    metrics([("Benzersiz hisse kodu",f"{data.ticker.nunique():,}"),("Şirket-yıl",f"{len(data):,}"),
             ("Sektör",data.Sector.nunique()),("Test ROC-AUC",f"{m['roc_auc']:.3f}")])
    annual=data.groupby("year").agg(rate=("Class","mean"),n=("ticker","size"),med=("next_year_return","median")).reset_index()
    annual["Hedef yıl"]=(annual.year+1).astype(str)
    annual["Pozitif (%)"]=(100*annual.rate).round(2)
    annual["Medyan (%)"]=annual.med.round(2)
    a,b=st.columns([1.15,1])
    with a.container(border=True):
        st.subheader("Fiyatı yükselen hisselerin payı  ·  %")
        chart(annual,"Hedef yıl","Pozitif (%)")
        st.caption("Yatay eksen fiyat yılını gösterir. Sıfır değişimler pozitif sayılmaz.")
    with b.container(border=True):
        st.subheader("Medyan fiyat değişimi  ·  %")
        chart(annual,"Hedef yıl","Medyan (%)","line",BLUE)
        st.caption("Medyan, aşırı değişimlerin ortalamaya etkisini azaltır.")
    with st.container(border=True):
        st.subheader("Model özeti   /   2019")
        metrics([("Dengeli doğruluk",f"{m['balanced_accuracy']:.2%}"),("Referans · dengeli",f"{dummy['balanced_accuracy']:.2%}"),
                 ("Doğruluk",f"{m['accuracy']:.2%}"),("Referans · doğruluk",f"{dummy['accuracy']:.2%}")])
        st.caption(f"{model['name']} · Seçim ölçütü kronolojik doğrulama dönemlerinin ortalama dengeli doğruluğudur.")
    with st.expander("Veri kapsamı ve sektörler"):
        quality=data.groupby("year").agg(kayıt=("ticker","size"),tamamen_boş=("observed",lambda v:v.eq(0).sum()),
                                         ortalama_gösterge=("observed","mean"))
        st.dataframe(quality.round(1),width="stretch")
        st.caption("Finansal girdileri tamamen boş satırlar özgün deney sonuçlarına dahildir. Şirket ekranında bu satırlara tahmin verilmiyor.")
        st.dataframe(pd.crosstab(data.Sector,data.year),width="stretch")
    with st.expander("Fiyat dağılımı ve finansal özet"):
        target=st.selectbox("Fiyat yılı",range(2015,2020),index=4)
        d=data[data.year==target-1]
        bands=pd.cut(d.next_year_return,[-np.inf,-50,-25,0,25,50,100,np.inf],labels=["≤−50","−50…−25","−25…0","0…25","25…50","50…100",">100"])
        bins=bands.value_counts(sort=False).rename_axis("Değişim").reset_index(name="Kayıt")
        chart(bins,"Değişim","Kayıt")
        st.dataframe(d[BASE].describe().T,width="stretch")

elif page==pages[1]:
    a,b=st.columns(2)
    def reset_filters():
        for key in list(st.session_state):
            if key.startswith("scan_"):
                del st.session_state[key]
    st.button("Filtreleri sıfırla", on_click=reset_filters)
    sectors=a.multiselect("Sektör",sorted(current.Sector.dropna().unique()),key="scan_sector")
    names=b.multiselect("Hisse kodları",sorted(current.ticker),key="scan_ticker")
    subset=current.copy()
    if sectors:
        subset=subset[subset.Sector.isin(sectors)]
    if names:
        subset=subset[subset.ticker.isin(names)]
    with st.expander("Finansal filtreler"):
        for field in ["ROE","PE ratio","Debt to Equity","currentRatio","PB ratio","Revenue Growth","Profit Margin","Free Cash Flow Yield","Market Cap"]:
            unit=" (%)" if field in PCT else (" (kaynak tutarı)" if field=="Market Cap" else " (kat)")
            low,high=st.columns(2)
            lo=low.number_input(field+unit+" · en az",value=None,key="scan_min_"+field)
            hi=high.number_input(field+unit+" · en çok",value=None,key="scan_max_"+field)
            if lo is not None and hi is not None and lo>hi:
                st.error("Alt sınır üst sınırı aşamaz.")
                st.stop()
            s=subset[field]*(100 if field in PCT else 1)
            subset=subset[(s>=lo if lo is not None else True) & (s<=hi if hi is not None else True)] if lo is not None or hi is not None else subset
    st.caption(f"{year}   ·   {len(subset):,} eşleşme   ·   Boş filtreler eksik gözlemleri korur.")
    if subset.empty:
        st.info("Filtrelerle eşleşen kayıt yok.")
    else:
        view=subset[["ticker","Sector","ROE","PE ratio","Debt to Equity","currentRatio","Profit Margin","Revenue Growth","PB ratio","Free Cash Flow Yield","Market Cap","observed"]].copy()
        for c in set(view)&PCT:
            view[c]=100*view[c]
            view=view.rename(columns={c:c+" (%)"})
        view=view.rename(columns={"observed":"Gözlenen (29)"})
        table(view.round(3))
        st.caption("Tablo üç ondalık basamağa yuvarlanır. CSV filtrelenmiş kayıtları tam hassasiyetle içerir.")
        st.download_button("CSV indir",view.to_csv(index=False).encode("utf-8-sig"),f"tarama-{year}.csv","text/csv")

elif page==pages[2]:
    metrics([(c,value(c,item[c])) for c in ["ROE","PE ratio","Debt to Equity","currentRatio"]])
    st.caption("Kaynak ROA formülü doğrulanamadı. Hesaplanan ROA, net kârın ardışık iki yılın ortalama varlıklarına oranıdır.")
    metrics([("Kaynak ROA",value("returnOnAssets",item.returnOnAssets)),
             ("Hesaplanan ROA",value("returnOnAssets",item.computed_roa))])
    group=st.selectbox("Gösterge grubu",list(GROUPS))
    field=st.selectbox("Gösterge",GROUPS[group])
    history=history_for(data,ticker,year)
    history["Yıl"]=history.year.astype(str)
    label=field+(" (%)" if field in PCT else " · ham")
    history[label]=history[field]*(100 if field in PCT else 1)
    chart(history,"Yıl",label,"line")
    peers=current[current.Sector==item.Sector]
    table(pd.DataFrame([{"Gösterge":c,ticker:value(c,item[c]),"Sektör medyanı":value(c,peers[c].median())} for c in GROUPS[group]]))
    st.caption("Eksik yıllarda çizgi kesilir. Ticker sürekliliği kesin değildir.")

elif page in [pages[3],pages[7]]:
    period(year)
    pred,s,r=predict(row)
    if page==pages[3]:
        metrics([("Yön","Pozitif" if pred[0] else "Pozitif değil"),("Ham skor",f"{s[0]:.3f}"),
                 ("Gerçek değişim",f"%{item.next_year_return:.2f}"),("Regresyon referansı",f"%{r[0]:.2f}")])
        st.info(f"{model['name']} · 2014–2017 eğitimi. Ham skor kalibre edilmedi. Regresyonda seçilen {meta['regression']['name']} tüm hisselere aynı eğitim medyanını verir.")
        st.caption(f"{row[BASE].isna().sum(axis=1).iloc[0]} eksik gösterge için eğitim medyanları kullanılır. Finansal raporların açıklanma günleri bilinmiyor.")
        st.caption("returnOnAssets kaynak alanının hesaplama yöntemi belirsiz. Şirket analizinde alternatif hesabı inceleyin.")
        table(pd.DataFrame([{"Gösterge":c,"Gözlem":value(c,item[c])} for c in BASE]))
    else:
        field=st.selectbox("Değiştirilecek gösterge",["ROE","Profit Margin","currentRatio","Debt to Equity","PE ratio","Revenue Growth"])
        k=100 if field in PCT else 1
        if pd.isna(item[field]):
            st.warning("Başlangıç değeri eksik. Başka bir gösterge seçin.")
            st.stop()
        scenario_key=f"scenario_{ticker}_{year}_{field}"
        st.caption(f"Başlangıç · {value(field,item[field])}")
        if st.button("Varsayımı sıfırla") or scenario_key not in st.session_state:
            st.session_state[scenario_key] = float(k*item[field])
        new=st.number_input("Varsayım"+(" (%)" if k==100 else " (kat)"),value=None,
                            step=0.01,format="%.4f",key=scenario_key)
        if new is None:
            st.info("Varsayım için sayısal bir değer girin.")
            st.stop()
        new /= k
        flt=clf["prep"].named_transformers_["num"]["filter"]
        if not np.isfinite(new):
            st.error("Sonlu bir sayı girin.")
            st.stop()
        if field in ["currentRatio","PE ratio"] and new<0 or field=="Revenue Growth" and new < -1:
            st.warning("Bu değer ekonomik olarak olağandışı olabilir. Payda ve işareti kontrol edin.")
        if field in flt.columns_ and not flt.low_[field]<=new<=flt.high_[field]:
            st.warning("Eğitim dağılımının merkezindeki %98'in dışındasınız. Model değeri sınırlar.")
        change=row.copy()
        change[field]=new
        _,new_score,_=predict(change)
        metrics([("İlk skor",f"{s[0]:.4f}"),("Senaryo",f"{new_score[0]:.4f}"),("Fark",f"{new_score[0]-s[0]:+.4f}")])
        st.caption("Diğer oranlar sabit tutuldu. Muhasebe eşitlikleri korunmayabilir. Bu deney nedensel bir stres testi değildir.")

elif page==pages[4]:
    period(year)
    names=st.multiselect("İki veya üç hisse seçin",sorted(current.ticker),default=[t for t in ["AAPL","MSFT"] if t in set(current.ticker)],max_selections=3)
    if len(names)<2:
        st.info("En az iki şirket seçin.")
        st.stop()
    rows=current.set_index("ticker").loc[names].reset_index()
    usable=rows.observed.gt(0)
    scores = pd.DataFrame({"Hisse":names,"Sektör":rows.Sector,"Gözlenen":rows.observed,
                           "Ham skor":np.nan,"Sınıf":"Veri yok"})
    if usable.any():
        pred,s,_=predict(rows.loc[usable])
        scores.loc[usable,"Ham skor"]=s
        scores.loc[usable,"Sınıf"]=np.where(pred==1,"Pozitif","Pozitif değil")
    table(scores)
    st.caption("Ham skorlar kalibre edilmedi. Kaynak ROA tanımı ve zarar döneminde sıfır P/E yorumu belirsiz.")
    selected=st.selectbox("Gösterge grubu",list(GROUPS))
    ratios={"Gösterge":GROUPS[selected]}
    for _,item in rows.iterrows():
        ratios[item.ticker]=[value(c,item[c]) for c in GROUPS[selected]]
        ratios[item.Sector+" · medyan"]=[value(c,current.loc[current.Sector==item.Sector,c].median()) for c in GROUPS[selected]]
        ratios[item.Sector+" · ort."]=[value(c,current.loc[current.Sector==item.Sector,c].mean()) for c in GROUPS[selected]]
    table(pd.DataFrame(ratios))
    field=st.selectbox("Grafik",GROUPS[selected])
    label=field+(" (%)" if field in PCT else " · ham")
    rows[label]=rows[field]*(100 if field in PCT else 1)
    chart(rows,"ticker",label)
    st.caption("Sektör ortalamaları gözlenen ham değerlerden hesaplanır ve uç değerlere duyarlıdır.")

elif page==pages[5]:
    cv,performance,extra,regr=st.tabs(["Doğrulama","Tarihsel karşılaştırma","Ek deneyler","Regresyon"])
    with cv:
        st.info("2015, 2016 ve 2017 finansal yıllarına ait dengeli doğrulukların ortalaması en yüksek olan aday seçildi. Her adımda önceki yılların tümü eğitimde.")
        scores=get("model_comparison").sort_values("mean",ascending=False)
        summary=scores.pivot(index="name",columns="mode",values="mean")
        st.bar_chart(summary,stack=False,y_label="Dengeli doğruluk")
        st.caption("Her yıl eşit ağırlıklı. Arama sütunu yalnız o ailedeki en iyi ayarı gösterir.")
        table(scores.assign(fark=scores.train-scores["mean"]).round(4))
        with st.expander("Aday ayarları ve eğitim farkı"):
            directory = OUT if RUN_ID else ROOT/"results/study_01"
            st.caption("Yeniden üretim · Tam parametreler ve dilim ortalamaları. Süreler bu çalıştırmaya özgüdür.")
            for target, title in [("classification","Sınıflandırma · BA"),("regression","Regresyon · MAE")]:
                path = directory/(target+"_candidates.json")
                if path.exists():
                    candidates = pd.DataFrame(json.loads(path.read_text(encoding="utf8")))
                    candidates["parameters"] = candidates.parameters.map(json.dumps)
                    st.write(title)
                    table(candidates.drop(columns="params").round(5))
        with st.expander("GridSearchCV ile seçilen ayarlar"):
            st.json(json.loads((OUT/"best_parameters.json").read_text(encoding="utf8")))
        if (OUT/"learning.csv").exists():
            st.caption("Lojistik regresyon · eğitim büyüklüğü ve yıllara göre doğrulama")
            table(get("learning"))
    with performance:
        st.subheader("Gerçek sınıf satırda, tahmin sütunda")
        st.dataframe(pd.DataFrame(m["matrix"],index=["Gerçek 0","Gerçek 1"],columns=["Tahmin 0","Tahmin 1"]))
        tbl={**meta["reference"],model["name"]:m}
        st.dataframe(pd.DataFrame(tbl).T.drop(columns=["matrix","report"]).astype(float).round(4))
        figure("curves")
        st.caption("Kesikli çizgiler ROC için rastgele sıralamayı, PR için pozitif payını ve kalibrasyon için kusursuz uyumu gösterir.")
        with st.expander("Sınıf raporu"):
            st.json(m["report"])
    with extra:
        study=ROOT/"results/study_01"
        if (study/"classification.csv").exists() and (study/"regression.csv").exists():
            st.subheader("Duyarlılık deneyleri · 2014–2017")
            st.caption("Sabit orman, yalnız geliştirme yılları. Her satır kendi referansıyla karşılaştırılır.")
            forest=pd.read_csv(study/"classification.csv")
            group=forest.groupby("experiment").ba.mean()
            pairs=[("Fiyat girdileri hariç","no_price","main"),("Kaynak ROA hariç","no_roa","main"),
                   ("Her ikisi hariç","neither","main"),("Bir yıl gecikme","lag","matched"),
                   ("Bir yıl boşluk","gap","gap_reference")]
            table(pd.DataFrame([{"Deney":label,"BA (%)":100*group[test],"Referans (%)":100*group[ref],
                                 "Fark (puan)":100*(group[test]-group[ref])} for label,test,ref in pairs]).round(2))
            with st.expander("Orman ayarları, kapsam ve dayanıklı regresyon"):
                table(forest.round(4))
                robust=pd.read_csv(study/"regression.csv")
                st.caption("MAE ve RMSE yüzde puan. Bütün değerlendirmeler özgün ölçekte.")
                st.dataframe(robust.groupby("experiment")[["mae","rmse","r2"]].mean().round(3),width="stretch")
            st.subheader("Lojistik regresyon deneyleri")
        if (OUT/"experiments.csv").exists():
            table(get("experiments"))
            st.caption("Lojistik regresyon · random yılları karıştırır, group hisse kodlarını ayırır. matched ve lag aynı şirket-yıl alt kümesini kullanır. PCA yalnız sayısal alanlara uygulandı.")
        else:
            st.info("Bu koşuda ek deney bulunamadı.")
        for name,caption in [("histograms","Aşırı kuyrukları saklamadan merkezi incelemek için görselde %1–99 aralığı kullanıldı."),("boxes","Kutu medyanı ve orta %50’yi gösterir. Uç noktalar sadece grafikte gizlendi."),("correlation","Spearman katsayısı benzer sıralama taşıyan değişkenleri gösterir.")]:
            figure(name)
            st.caption(caption)
    with regr:
        st.caption("Doğrulamada MAE en düşük model seçildi. Test sonuçları bu tercihi değiştirmedi.")
        table(get("regression_cv").round(3))
        st.dataframe(pd.DataFrame(meta["regression_reference"]).T.round(3))
        figure("residuals")
        st.caption("Simetrik log ölçeği kullanıldı. Sabit tahmin yüzünden artıklar tek dikey çizgi üzerindedir.")

elif page==pages[6]:
    st.subheader("Bir gösterge karıştırılınca model ne kaybediyor?")
    if (OUT/"importance.csv").exists():
        imp=get("importance")
        figure("importance")
        st.caption(f"{model['name']} · Dengeli doğruluk kaybı · 2018 girdilerinde beş karıştırma. Çubuk ortalama kaybı, çizgi standart sapmayı gösterir.")
        st.write("Sektör bilgisinin bozulması modelin performansını düşürüyor. Sektörel koşullar ve şirketlerin farklı bilanço yapıları birlikte etkili olabilir. Bu ilişki nedensellik göstermez.")
        table(imp.round(5))
    else:
        st.info("Bu koşuda önem tablosu bulunamadı.")
    st.caption("Earnings Yield kazancın fiyata oranını, Operating Cash Flow per Share hisse başına faaliyet nakdini gösterir. Benzer değişkenler birbirinin önemini gizleyebilir.")

else:
    pred=get("predictions")
    st.caption("2018 finansalları → 2019 fiyat değişimi · Test sonuçları işlem maliyeti ve temettü içermez.")
    metrics([("Kayıt",len(pred)),("Doğru",int((pred.Class==pred.prediction).sum())),
             ("Yanlış pozitif",m["matrix"][0][1]),("Kaçan pozitif",m["matrix"][1][0])])
    if (OUT/"subgroups.csv").exists():
        table(get("subgroups").round(4))
        st.caption("seen, hisse kodunun eğitim yıllarında bulunup bulunmadığını gösterir.")
    st.caption("Özgün sonuçlar eksik finansalları da içerir. Gözlenen sütunu dolu ana gösterge sayısıdır.")
    pred=pred.merge(data.loc[data.year==TEST,["ticker","observed"]],on="ticker",validate="1:1")
    if st.checkbox("Yalnız yanlış tahminler"):
        pred=pred[pred.Class!=pred.prediction]
        kind=st.radio("Hata türü",["Tümü","Yanlış pozitif","Kaçan pozitif"],horizontal=True)
        if kind!="Tümü":
            pred=pred[pred.prediction==int(kind=="Yanlış pozitif")]
    st.caption(f"{len(pred):,} kayıt")
    table(pred.round(4))
