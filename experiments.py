"""Seçimi değiştirmeyen, yalnız geliştirme yıllarını kullanan ek deneyler."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
from src.data_processing import panel, OUT
from src.evaluation import folds, families
from src.features import inputs, pipeline, BASE


def compare(df, splits, label, variant="main"):
    X = inputs(df,variant)
    values, overlaps, dimensions, explained = [], [], [], []
    for a,b in splits:
        model = pipeline(families()["Logistic"][0],X,True,variant)
        model.fit(X.iloc[a],df.Class.iloc[a])
        pred = model.predict(X.iloc[b])
        values.append(balanced_accuracy_score(df.Class.iloc[b],pred))
        overlaps.append(df.ticker.iloc[b].isin(df.ticker.iloc[a]).mean())
        num = model["prep"].named_transformers_["num"]
        dimensions.append(num.transform(X.drop(columns="Sector").iloc[:1]).shape[1])
        if variant=="pca":
            explained.append(num["reduce"].explained_variance_ratio_.sum())
    return dict(experiment=label,mean=np.mean(values),std=np.std(values),fold_scores=str(np.round(values,4)),
                ticker_overlap=np.mean(overlaps),numeric_dims=str(dimensions),
                explained=np.mean(explained) if explained else None,n=len(df))


def run():
    d = panel()
    rows = [compare(d,folds(d),v,v) for v in
            ["main","wide","correlation","kbest","pca","engineered","unclipped","robust","year"]]
    random = StratifiedKFold(3,shuffle=True,random_state=42).split(d,d.Class)
    groups = GroupKFold(3).split(d,d.Class,d.ticker)
    rows.extend([compare(d,random,"random"),compare(d,groups,"group"),compare(d,folds(d,1),"gap")])
    # t-1 bilançosu ile t+1 performansı. Takvim yılı atlayan ticker'ları eşleştirme.
    prior = d[["ticker","year","Sector"]+BASE].copy()
    prior.year += 1
    joined = d.merge(prior,on=["ticker","year","Sector"],suffixes=("","_lag"),validate="1:1")
    matched = joined[d.columns].copy()
    rows.append(compare(matched,folds(matched),"matched"))
    for c in BASE:
        matched[c] = joined[c+"_lag"]
    rows.append(compare(matched,folds(matched),"lag"))
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"experiments.csv",index=False)
    print(results.to_string(index=False))


if __name__=="__main__":
    from src.data_processing import RUN_ID
    if not RUN_ID:
        raise SystemExit("Temel koşu korunuyor. Tüm adımlar için python train.py çalıştırın.")
    with threadpool_limits(limits=1):
        run()
