"""Önceden tanımlanmış kontrollü deneyler. Yalnız 2014–2017 verileri."""
import json
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from src.bundle import digest
from src.data_processing import ROOT, DEV, RAW, panel
from src.evaluation import folds, regress, regressors, SEED
from src.features import inputs, pipeline, BASE, GROUPS

PRICE = GROUPS["Değerleme"] + ["Free Cash Flow Yield"]


def paired(d):
    prior = d[["year", "ticker", "Sector", *BASE]].copy()
    prior["year"] += 1
    joined = d.merge(prior, on=["ticker", "year", "Sector"], suffixes=("", "_lag"), validate="1:1")
    current = joined[d.columns].copy()
    lagged = current.copy()
    lagged[BASE] = joined[[c+"_lag" for c in BASE]].to_numpy()
    return current, lagged


def forest(depth=6, leaf=20):
    return RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_split=40,
                                  min_samples_leaf=leaf, max_features="sqrt", n_jobs=3,
                                  class_weight="balanced", random_state=SEED)


def classification(d, label, splits, *, drop=(), depth=6, leaf=20, minimum=0, restrict=False):
    X = inputs(d).drop(columns=list(drop))
    eligible = d[BASE].notna().sum(axis=1).to_numpy() >= minimum
    for a,b in splits:
        n = len(b)
        b = b[eligible[b]]
        if restrict:
            a = a[eligible[a]]
        start = perf_counter()
        pipe = pipeline(forest(depth,leaf), X, scale=False)
        pipe.fit(X.iloc[a], d.Class.iloc[a])
        train = balanced_accuracy_score(d.Class.iloc[a],pipe.predict(X.iloc[a]))
        ba = balanced_accuracy_score(d.Class.iloc[b],pipe.predict(X.iloc[b]))
        yield dict(experiment=label, year=int(d.year.iloc[b[0]]), n_train=len(a), n_valid=len(b),
                   coverage=len(b)/n, depth=depth, leaf=leaf, minimum=minimum, restricted=restrict,
                   excluded="|".join(drop), train=train, ba=ba, gap=train-ba, seconds=perf_counter()-start)


def sensitivity(d):
    cv = folds(d)
    for name, fields in [("main", []), ("no_price", PRICE), ("no_roa", ["returnOnAssets"]),
                         ("neither", PRICE+["returnOnAssets"])]:
        yield from classification(d,name,cv,drop=fields)
    for limit in [1,6,15]:
        for restrict in (False,True):
            label = f"min{limit}_" + ("restricted" if restrict else "reference")
            yield from classification(d,label,cv,minimum=limit,restrict=restrict)
    for depth in [4,6,9]:
        for leaf in [10,20,40]:
            if (depth,leaf) != (6,20):
                yield from classification(d,f"depth{depth}_leaf{leaf}",cv,depth=depth,leaf=leaf)
    current, lagged = paired(d)
    yield from classification(current,"matched",folds(current))
    yield from classification(lagged,"lag",folds(lagged))
    yield from classification(d,"gap_reference",cv[1:])
    yield from classification(d,"gap",folds(d,1))


def robust(d):
    X, y = inputs(d), d.next_year_return
    models = regressors()
    models["Huber"] = (GradientBoostingRegressor(loss="huber", max_depth=2,
                                                n_estimators=60, random_state=SEED), False)
    models["LogRidge"] = models["Ridge"]
    for name in ["Median", "Boost", "Huber", "LogRidge"]:
        model, scale = models[name]
        for a,b in folds(d):
            start = perf_counter()
            target = y.iloc[a]
            if name == "LogRidge":
                target = np.sign(target)*np.log1p(target.abs())
            pipe = pipeline(model,X,scale).fit(X.iloc[a], target)
            pred = pipe.predict(X.iloc[b])
            if name == "LogRidge":
                pred = np.sign(pred)*np.expm1(np.abs(pred))
            errors = (y.iloc[b]-pred).abs()
            yield dict(experiment=name, year=int(d.year.iloc[b[0]]), n_train=len(a), n_valid=len(b),
                       **regress(y.iloc[b],pred), extreme_share=errors[y.iloc[b]>1000].sum()/errors.sum(),
                       seconds=perf_counter()-start, parameters=json.dumps(model.get_params()))


def run():
    output = ROOT/"runs"/datetime.now().strftime("study_%Y%m%d_%H%M%S")
    output.mkdir(parents=True,exist_ok=False)
    print(output, flush=True)
    d = panel()
    sources = {str(y):digest(RAW/f"{y}_Financial_Data.csv") for y in DEV}
    (output/"protocol.json").write_text(json.dumps(dict(seed=SEED, sources=sources,
        plan=digest(ROOT/"docs/experiment_plan.md"), code=digest(ROOT/"study.py"),
        forest=forest().get_params(), features=BASE+["Sector"]),indent=2), encoding="utf8")
    for name, rows, metric in [("classification",sensitivity(d),"ba"),("regression",robust(d),"mae")]:
        frame = pd.DataFrame(rows)
        frame.to_csv(output/(name+".csv"),index=False)
        print(frame.groupby("experiment")[metric].agg(["mean","std","count"]),flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
