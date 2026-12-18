from datetime import datetime
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from direction import metrics
from src.data_processing import ROOT, DEV, TEST, panel
from src.evaluation import folds, regress
from src.features import pipeline
from src.research import enrich, target, restore

TREES = {"current":(150,9,15),"shallow":(300,6,25),"deep":(300,12,10),"wide":(300,9,15)}
BASE = "current@0.48"


def experiment(train,valid):
    if train.year.max()>=valid.year.min():
        raise ValueError("Dönem çakışması")
    x = enrich(pd.concat([train,valid],ignore_index=True))
    weight = compute_sample_weight("balanced",train.year.to_numpy()*2+train.Class.to_numpy())
    def transform(scale):
        prep = pipeline(Ridge(),x,scale)["prep"]
        return prep.fit_transform(x.iloc[:len(train)]),prep.transform(x.iloc[len(train):])
    a,b = transform(False)
    predictions = {}
    for name,(n,d,leaf) in TREES.items():
        model = ExtraTreesClassifier(n_estimators=n,max_depth=d,min_samples_leaf=leaf,
                                     random_state=42,n_jobs=3)
        predictions[name] = model.fit(a,train.Class,sample_weight=weight).predict_proba(b)[:,1]
    predictions["blend"] = np.mean([predictions[k] for k in ["shallow","deep","wide"]],axis=0)
    for name,pred in predictions.items():
        for cut in [.46,.47,.48,.49,.50]:
            yield f"{name}@{cut:.2f}",metrics(valid.Class,pred,cut),pred
    a,b = transform(True)
    y,_ = target(train.next_year_return,train.year,"log")
    for alpha in [50,250,500,1000,2500,5000]:
        fit = Ridge(alpha=alpha).fit(a,y,sample_weight=weight)
        pred = restore(fit.predict(b),"log",0.)
        yield f"Ridge-{alpha}",regress(valid.next_year_return,pred),pred
    pred = np.full(len(valid),train.next_year_return.median())
    yield "Median",regress(valid.next_year_return,pred),pred


def choose(table):
    if set(table.year)!=set(DEV[1:]):
        raise ValueError("Yalnız geliştirme dilimleri")
    means = table.groupby("name")[["accuracy","ba","macro_f1","auc","mae"]].mean()
    acc = table.pivot(index="name",columns="year",values="accuracy")
    mae = table.pivot(index="name",columns="year",values="mae")
    ref = means.loc[BASE]
    ok = ((means.accuracy>=ref.accuracy+.005) & (means.ba>=ref.ba) &
          (means.macro_f1>=ref.macro_f1) & (acc.gt(acc.loc[BASE]).sum(axis=1)>=2) &
          (acc.min(axis=1)>=acc.loc[BASE].min()-.005))
    better = ((means.mae<=means.loc["Median","mae"]*.99) &
              (means.mae<means.loc["Ridge-500","mae"]) &
              (mae.lt(mae.loc["Median"]).sum(axis=1)>=2))
    names = dict(direction=means[ok].accuracy.idxmax() if ok.any() else BASE,
                 regression=means[better].mae.idxmin() if better.any() else "Median")
    return names,means


def main():
    out = ROOT/"runs"/datetime.now().strftime("refine_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(out,flush=True)
    data = panel(DEV)
    rows = []
    for a,b in folds(data):
        for name,values,_ in experiment(data.iloc[a],data.iloc[b]):
            rows.append(dict(name=name,year=int(data.year.iloc[b[0]]),**values))
    table = pd.DataFrame(rows)
    table.to_csv(out/"folds.csv",index=False)
    selection,means = choose(table)
    means.to_csv(out/"summary.csv")
    (out/"selection.json").write_text(json.dumps(selection,indent=2))
    print(selection,flush=True)
    test = panel([TEST])
    keep = {BASE,"Median","Ridge-500",*selection.values()}
    results = []
    for name,values,pred in experiment(data,test):
        if name in keep:
            results.append(dict(name=name,**values))
            if name==BASE:
                old = pd.read_csv(ROOT/"results/study_03/predictions.csv",keep_default_na=False)
                np.testing.assert_allclose(pred,old.set_index("ticker").loc[test.ticker,"score"],atol=1e-10)
    pd.DataFrame(results).to_csv(out/"history.csv",index=False)
    print(results)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
