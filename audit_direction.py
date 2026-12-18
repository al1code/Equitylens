import json
import joblib
import numpy as np
import pandas as pd

from direction import choose, features, learner, metrics
from src.bundle import digest, verify
from src.calibration import calibration_for, probability
from sklearn.metrics import brier_score_loss, log_loss
from src.data_processing import DEV, TEST, PANEL, ROOT, RUN_ID

STUDY = ROOT/"results/study_03"


def verify_archive(directory=STUDY):
    files = json.loads((directory/"checksums.json").read_text())
    for name in ("direction.joblib","choice.json","folds.csv","predictions.csv","history.json",
                 "summary.csv","stability.csv"):
        if digest(directory/name)!=files[name]:
            raise ValueError(f"Yön modeli dosyası değişti: {name}")
    choice = json.loads((directory/"choice.json").read_text())
    selected,_ = choose(pd.read_csv(directory/"folds.csv"))
    if selected!=(choice["name"],choice["threshold"]) or tuple(choice["years"])!=DEV:
        raise ValueError("Kayıtlı seçim doğrulama sonucuyla uyuşmuyor")
    audit = pd.read_csv(ROOT/"results/audit.csv").set_index("year")
    if choice["inputs"]!={str(y):audit.loc[y,"sha256"] for y in DEV}:
        raise ValueError("Eğitim verisi sürümü farklı")
    return choice


def check_predictions(test, scores, recorded, threshold):
    if not recorded.ticker.is_unique or set(test.ticker)!=set(recorded.ticker):
        raise ValueError("Tahmin havuzu farklı")
    rows = recorded.set_index("ticker").loc[test.ticker]
    if (not rows.year.eq(TEST).all() or not np.array_equal(rows.Class,test.Class)
            or not np.allclose(rows.next_year_return,test.next_year_return,rtol=0,atol=1e-9)
            or not np.allclose(rows.score,scores,rtol=0,atol=1e-10)
            or not np.array_equal(rows.prediction,scores>threshold)):
        raise ValueError("Model çıktısı, gerçekleşen değer veya eşik kararı farklı")


def replay():
    if RUN_ID:
        raise ValueError("Bu kontrol yalnız varsayılan 2019 arşivine aittir")
    choice = verify_archive()
    data = pd.read_csv(PANEL,keep_default_na=False,na_values=[""])
    test = data.loc[data.year==TEST]
    model = joblib.load(STUDY/"direction.joblib")
    x = features(data.drop(columns=["Class","next_year_return"]))
    scores = model.predict_proba(x.loc[test.index,model.feature_names_in_])[:,1]
    check_predictions(test,scores,pd.read_csv(STUDY/"predictions.csv",keep_default_na=False),choice["threshold"])
    history = json.loads((STUDY/"history.json").read_text())
    calculated = metrics(test.Class,scores,choice["threshold"])
    calculated.update(year=TEST,n=len(test),majority=test.Class.mean())
    if any(not np.isclose(history[k],v,rtol=0,atol=1e-10) for k,v in calculated.items()):
        raise ValueError("2019 ölçümleri tahminlerle uyuşmuyor")
    meta, measures = calibration_for(choice)
    prob = probability(scores,meta)
    observed = test.Class
    summary = measures.loc[measures.year==TEST+1]
    estimate = scores*meta["return_slope"]+meta["return_intercept"]
    errors = test.next_year_return-estimate
    checks = dict(n=len(test), brier=brier_score_loss(observed,prob),
                  raw_brier=brier_score_loss(observed,scores),
                  logloss=log_loss(observed,prob),mae=errors.abs().mean())
    if len(summary)!=1 or any(not np.isclose(summary[k].item(),v,rtol=0,atol=1e-9)
                              for k,v in checks.items()):
        raise ValueError("Kalibrasyon ve regresyon ölçümleri arşivle uyuşmuyor")
    if not np.array_equal(prob>probability(choice["threshold"],meta),scores>choice["threshold"]):
        raise ValueError("Kalibrasyon yön kararlarını değiştiriyor")
    print("Kalibrasyon ve Huber hata ölçümleri doğrulandı.")
    print(f"Extra Trees · {len(test)} skor, karar ve hedef doğrulandı.")
    return data,x,choice


def lagged_pairs(data):
    keys = ["ticker","Sector","year"]
    previous = data[keys].copy()
    previous["year"] += 1
    previous["prior_id"] = data.index
    current = data[keys].copy()
    current["current_id"] = data.index
    return current.merge(previous,on=keys,validate="one_to_one").set_index("current_id").prior_id


def stress(data,x,choice):
    pairs = lagged_pairs(data)
    aligned = data.loc[pairs.index]
    lagged = x.loc[pairs.to_numpy()].copy()
    lagged.index = pairs.index
    rows = []
    for year in (2016,2017,TEST):
        train = aligned[aligned.year<year]
        valid = aligned[aligned.year==year]
        for mode,fields in [("current",x),("lagged",lagged)]:
            _,score = learner(choice["name"],train,valid,fields,choice["seed"])
            rows.append(dict(mode=mode,price_year=year+1,n_train=len(train),n=len(valid),
                             **metrics(valid.Class,score,choice["threshold"])))
    return pd.DataFrame(rows)


if __name__=="__main__":
    verify()
    result = stress(*replay())
    print(result.round(5).to_string(index=False))
    from datetime import datetime
    output = ROOT/"runs"/datetime.now().strftime("direction_lag_%Y%m%d_%H%M%S.csv")
    output.parent.mkdir(exist_ok=True)
    result.to_csv(output,index=False,mode="x")
    print(output)
