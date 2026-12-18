import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from src.bundle import digest
from src.data_processing import ROOT, DEV, TEST, RAW, panel
from src.evaluation import folds
from src.features import pipeline
from src.research import enrich

ADDITIONAL = ["Gross Profit Growth","Free Cash Flow growth","Debt Growth","Dividend Yield",
              "Book Value per Share Growth","Operating Cash Flow growth","Net Income Growth",
              "Weighted Average Shares Growth","Income Quality","Working Capital"]
THRESHOLDS = (.48, .49, .50, .51, .52)
REFERENCE = "ExtraTrees-9"
CANDIDATES = (REFERENCE,"Growth-5","Growth-9","Growth-13","Forest-7")


def features(data):
    x = enrich(data)
    extra = data[ADDITIONAL].replace([np.inf,-np.inf],np.nan)
    ranks = extra.groupby(data.year).rank(pct=True).add_prefix("annual_")
    return x.join(ranks)


def learner(name, train, valid, x, seed=42):
    if name not in CANDIDATES or train.year.max() >= valid.year.min():
        raise ValueError("Geçersiz model veya eğitim ve doğrulama dönemleri çakışıyor")
    kind, depth = name.split("-")
    klass = RandomForestClassifier if kind=="Forest" else ExtraTreesClassifier
    model = klass(n_estimators=150, max_depth=int(depth), min_samples_leaf=15,
                  n_jobs=3, random_state=seed)
    weights = compute_sample_weight("balanced", train.year.to_numpy()*2 + train.Class.to_numpy())
    fields = x.drop(columns=["annual_"+c for c in ADDITIONAL]) if name==REFERENCE else x
    pipe = pipeline(model,fields,scale=False)
    pipe.fit(fields.loc[train.index],train.Class,model__sample_weight=weights)
    return pipe, pipe.predict_proba(fields.loc[valid.index])[:,1]


def metrics(y, scores, threshold):
    pred = scores>threshold
    return dict(accuracy=accuracy_score(y,pred), ba=balanced_accuracy_score(y,pred),
                auc=roc_auc_score(y,scores), macro_f1=f1_score(y,pred,average="macro"))


def choose(scores):
    expected = pd.MultiIndex.from_product([CANDIDATES,THRESHOLDS,DEV[1:]])
    actual = pd.MultiIndex.from_frame(scores[["name","threshold","year"]])
    if not actual.is_unique or len(expected.difference(actual)) or len(actual.difference(expected)):
        raise ValueError("Aday, eşik veya doğrulama yılı eksik, fazla veya yinelenmiş")
    if not scores[["accuracy","ba","auc","macro_f1"]].apply(lambda c:c.between(0,1)).all().all():
        raise ValueError("Doğrulama ölçümü geçersiz")
    if scores.groupby("year").n.nunique().ne(1).any() or not scores.n.gt(0).all():
        raise ValueError("Adaylar aynı büyüklükte doğrulama dilimleri kullanmalı")
    means = scores.groupby(["name","threshold"])[["accuracy","ba","auc","macro_f1"]].mean()
    ref = scores[(scores.name==REFERENCE) & (scores.threshold==.5)].set_index("year")
    if set(ref.index)!=set(DEV[1:]) or set(scores.year)!=set(DEV[1:]):
        raise ValueError("Yalnızca üç geliştirme dilimi kullanılabilir")
    by_year = scores.pivot(index=["name","threshold"],columns="year",values="accuracy")
    if by_year.isna().any().any():
        raise ValueError("Eksik dilim")
    means["wins"] = by_year.gt(ref.accuracy,axis=1).sum(axis=1)
    means["eligible"] = ((means.ba>=ref.ba.mean()-.005) & (means.wins>=2) &
                         (means.accuracy>ref.accuracy.mean()) & (means.macro_f1>=ref.macro_f1.mean()))
    allowed = means[means.eligible].sort_values(["accuracy","ba"],ascending=False)
    best = allowed.index[0] if len(allowed) else (REFERENCE,.5)
    return best,means.reset_index()


def stability(out):
    choice = json.loads((out/"choice.json").read_text())
    train, test = panel(DEV), panel([TEST])
    test.index += len(train)
    x = features(pd.concat([train,test]))
    original = pd.read_csv(out/"predictions.csv",keep_default_na=False)
    if original.ticker.tolist()!=test.ticker.tolist():
        raise ValueError("Hisse sırası değişti")
    rows = []
    for seed in (42,7,101,2026):
        _, score = learner(choice["name"],train,test,x,seed)
        if seed==42:
            np.testing.assert_allclose(original.score,score,atol=1e-10)
        agreement = np.mean((score>choice["threshold"])==original.prediction.to_numpy())
        rows.append(dict(seed=seed,agreement=agreement,**metrics(test.Class,score,choice["threshold"])))
    pd.DataFrame(rows).to_csv(out/"stability.csv",index=False)
    hashes = {p.name:digest(p) for p in out.iterdir() if p.name!="checksums.json"}
    (out/"checksums.json").write_text(json.dumps(hashes,indent=2))


def run():
    out = ROOT/"runs"/datetime.now().strftime("direction_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(out,flush=True)
    data = panel(DEV)
    rows = []
    for a,b in folds(data):
        train,valid = data.iloc[a],data.iloc[b]
        x = features(data.iloc[np.r_[a,b]])
        for name in CANDIDATES:
            _, scores = learner(name,train,valid,x)
            for threshold in THRESHOLDS:
                rows.append(dict(name=name,year=int(valid.year.iloc[0]),threshold=threshold,
                                 n=len(valid),**metrics(valid.Class,scores,threshold)))
        print(valid.year.iloc[0],flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out/"folds.csv",index=False)
    (name,threshold),summary = choose(table)
    summary.to_csv(out/"summary.csv",index=False)
    choice = dict(name=name,threshold=float(threshold),years=DEV,seed=42,
                  inputs={str(y):digest(RAW/f"{y}_Financial_Data.csv") for y in DEV})
    (out/"choice.json").write_text(json.dumps(choice,indent=2))
    print(name,threshold,flush=True)
    test = panel([TEST])
    test.index += len(data)
    x = features(pd.concat([data,test]))
    model,score = learner(name,data,test,x)
    joblib.dump(model,out/"direction.joblib",compress=3)
    restored = joblib.load(out/"direction.joblib")
    check = restored.predict_proba(x.loc[test.index,model.feature_names_in_])[:,1]
    np.testing.assert_allclose(check,score,atol=1e-10)
    historical = metrics(test.Class,score,threshold)
    historical.update(n=len(test),majority=float(test.Class.mean()),year=TEST)
    print(historical)
    (out/"history.json").write_text(json.dumps(historical,indent=2))
    test[["ticker","year","Class","next_year_return"]].assign(
        prediction=(score>threshold).astype(int),score=score).to_csv(out/"predictions.csv",index=False)
    stability(out)


if __name__=="__main__":
    run()
