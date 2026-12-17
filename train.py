"""1. Karşılaştır. 2. Seçimi kaydet. 3. En son test et."""
import json
import os
import sys
import subprocess
from datetime import datetime

from time import perf_counter
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
# Kaynak modüller içe aktarılmadan önce ayrı bir çıktı klasörü seç.
if __name__ == "__main__":
    os.environ.setdefault("EQUITYLENS_RUN", datetime.now().strftime("train_%Y%m%d_%H%M%S"))

from src.data_processing import DEV, TEST, MODELS, OUT, panel, ROOT, RUN, RUN_ID, RAW
from src.bundle import digest, MODEL_FILES, write_manifest
from src.features import inputs, pipeline
from src.evaluation import families, regressors, folds, search, classify, regress


def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str), encoding="utf8")


def select(dev, regression=False):
    X = inputs(dev)
    target = "next_year_return" if regression else "Class"
    y = dev[target]
    cv = folds(dev)
    rows, candidates, params, history = [], {}, {}, []
    specs = families() if not regression else {k:(m,s,[]) for k,(m,s) in regressors().items()}
    for name,(model,scale,choices) in specs.items():
        for mode,grid in [("baseline",[]),("optimized",choices)]:
            if mode == "optimized" and not grid:
                continue
            start = perf_counter()
            result, best, details = search(model,scale,grid,X,y,cv,dev.year,regression)
            if mode == "baseline":
                base_mean = result["mean"]
            for detail in details:
                parameters = model.get_params()
                parameters.update({k.removeprefix("model__"):v for k,v in detail["params"].items()})
                history.append(dict(name=name, mode=mode, **detail, parameters=parameters,
                                    delta=detail["mean"]-base_mean, gap=detail["train"]-detail["mean"]))
            key = name+"_"+mode
            params[key] = best
            rows.append(dict(name=name,mode=mode,**result,seconds=perf_counter()-start))
            print(key, round(result["mean"],5), round(rows[-1]["seconds"],1), flush=True)
            candidates[key] = pipeline(model,X,scale).set_params(**best)
    table = pd.DataFrame(rows)
    key = "regression" if regression else "classification"
    table.to_csv(OUT/("regression_cv.csv" if regression else "model_comparison.csv"),index=False)
    save_json(OUT/(key+"_parameters.json" if regression else "best_parameters.json"),params)
    save_json(OUT/(key+"_candidates.json"), history)
    idx = table["mean"].idxmin() if regression else table["mean"].idxmax()
    row = rows[idx]
    winner = row["name"]+"_"+row["mode"]
    pipe = candidates[winner].fit(X,y)
    joblib.dump(pipe,MODELS/(key+"_model.joblib"),compress=3)
    return dict(name=winner,cv=row,target=target,parameters=pipe["model"].get_params(),
                input_types=X.dtypes.astype(str).to_dict())


def run():
    if not RUN_ID:
        raise ValueError("Temel koşuya yazılamaz.")
    RUN.mkdir(parents=True,exist_ok=False)
    MODELS.mkdir()
    OUT.mkdir()
    print("Koşu", RUN_ID, flush=True)
    dev = panel()
    meta = dict(run=RUN_ID, seed=42, historical_comparison=True,
                data_hashes={str(y):digest(RAW/f"{y}_Financial_Data.csv") for y in DEV},
                train=list(DEV),validation=list(DEV[1:]),test=TEST,price_year=2019,
                criterion="mean balanced accuracy / mean MAE",
                definition="Class = 1 iff next_year_return > 0, return in percent",
                limits="Historical only. Filing dates, revisions, delistings and ticker continuity unknown.",
                versions=dict(python=platform.python_version(),sklearn=sklearn.__version__,
                              pandas=pd.__version__,numpy=np.__version__,joblib=joblib.__version__))
    meta["classification"] = select(dev)
    meta["regression"] = select(dev,True)
    save_json(OUT/"selection.json",meta)
    # Ancak iki seçim de bittikten sonra test dosyasını yükle.
    all_data = panel((*DEV,TEST),save=True)
    test = all_data.loc[all_data.year == TEST].copy()
    X = inputs(test)
    clf = joblib.load(MODELS/"classification_model.joblib")
    reg = joblib.load(MODELS/"regression_model.joblib")
    metrics, pred, score = classify(clf,X,test.Class)
    meta["classification"]["test"] = metrics
    meta["classification"]["score_type"] = "raw_probability" if hasattr(clf,"predict_proba") else "decision"
    prediction = reg.predict(X)
    meta["regression"]["test"] = regress(test.next_year_return,prediction)
    meta["reference"] = {}
    for name,(model,scale,_) in families().items():
        baseline = pipeline(model,inputs(dev),scale).fit(inputs(dev),dev.Class)
        meta["reference"][name] = classify(baseline,X,test.Class)[0]
    meta["regression_reference"] = {}
    for name,(model,scale) in regressors().items():
        baseline = pipeline(model,inputs(dev),scale).fit(inputs(dev),dev.next_year_return)
        meta["regression_reference"][name] = regress(test.next_year_return,baseline.predict(X))
    out = test[["ticker","year","Sector","Class","next_year_return"]].copy()
    out["prediction"],out["score"],out["return_prediction"] = pred,score,prediction
    out.to_csv(OUT/"predictions.csv",index=False)
    save_json(MODELS/"model_metadata.json",meta)
    save_json(MODELS/"baseline_hashes.json", {name:digest(MODELS/name) for name in MODEL_FILES})
    for script in ("experiments.py", "analysis.py"):
        subprocess.run([sys.executable, str(ROOT/script)], check=True, cwd=ROOT)
    write_manifest()
    print(meta["classification"]["name"],metrics)
    print(meta["regression"]["name"],meta["regression"]["test"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
